"""One limit on the heavy work that runs on this computer's processor, shared by every job.

Several jobs run at once (the host lane's clean-up and export, each card's 3D build finishing on the processor), and
when all of them start Blender, the Unity import, CoACD or a texture pass together they slow each other to a crawl:
an export that takes under a minute alone took close to an hour under that load. So the heavy parts take one of
`heavy_work_slots` slots and wait for it. Only the processor part holds a slot: never wait on a graphics card or on a
card lease inside one, or the cards would sit idle while the job waits.

Use `heavy()` in a worker thread (code run through asyncio.to_thread), `aheavy()` in async code, and `to_thread()` for
"run this blocking function in a thread, holding a slot". A job that already holds a slot passes straight through when
it asks again, so a heavy step that calls another heavy step never waits on itself. The job is found through a context
variable (`bind`, called once per job by stages.execute); threads started by asyncio.to_thread inherit it.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import threading
from typing import Any, AsyncIterator, Callable, Iterator, TypeVar

T = TypeVar("T")

DEFAULT_SLOTS = 2
POLL_SECONDS = 0.25   # how often a waiting caller looks for a free slot, a Stop, and a changed number of running steps

_job: contextvars.ContextVar[Any] = contextvars.ContextVar("vgac_heavy_job", default=None)
_held: contextvars.ContextVar[bool] = contextvars.ContextVar("vgac_heavy_held", default=False)


def bind(ctx: Any) -> None:
    """Make `ctx` (the job's JobContext) the job this task and the threads it starts report to: its settings give the
    number of slots, its progress shows the waiting message, and a Stop ends the wait."""
    _job.set(ctx)


class _Limiter:
    """A counter of running heavy steps behind a condition, so threads wait on it directly and async code waits on it
    through a thread (the event loop is never blocked)."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._running = 0

    @property
    def running(self) -> int:
        with self._cond:
            return self._running

    def acquire(self, slots: int, ctx: Any = None, stop: threading.Event | None = None) -> None:
        """Take a slot, waiting for one. Raises (JobCancelled through ctx.check_cancelled, or CancelledError when `stop`
        is set) without taking a slot when the job is stopped meanwhile, so a stopped job never leaks one."""
        said = -1
        with self._cond:
            while self._running >= max(1, slots):
                if ctx is not None:
                    ctx.check_cancelled()
                if stop is not None and stop.is_set():
                    raise asyncio.CancelledError()
                if self._running != said:
                    said = self._running
                    self._say(ctx, said)
                self._cond.wait(POLL_SECONDS)
            if ctx is not None:
                ctx.check_cancelled()
            if stop is not None and stop.is_set():
                raise asyncio.CancelledError()
            self._running += 1

    @staticmethod
    def _say(ctx: Any, others: int) -> None:
        if ctx is None:
            return
        who = "1 other heavy step is" if others == 1 else f"{others} other heavy steps are"
        try:
            ctx.progress(None, f"Waiting for the computer: {who} running")
        except Exception:  # noqa: BLE001  (a message that cannot be shown must not fail the step)
            pass

    def release(self) -> None:
        with self._cond:
            self._running = max(0, self._running - 1)
            self._cond.notify()


_limiter = _Limiter()


def running() -> int:
    """How many heavy steps hold a slot now."""
    return _limiter.running


def _slots_of(ctx: Any) -> int:
    n = getattr(getattr(ctx, "settings", None), "heavy_work_slots", None)
    return int(n) if isinstance(n, int) and n >= 1 else DEFAULT_SLOTS


@contextlib.contextmanager
def heavy() -> Iterator[None]:
    """Hold a heavy-work slot for the block, from a worker thread (or any blocking code). Waits for a free slot and says
    so in the job's progress message. A no-op when this job already holds one."""
    if _held.get():
        yield
        return
    ctx = _job.get()
    _limiter.acquire(_slots_of(ctx), ctx)
    _held.set(True)
    try:
        yield
    finally:
        _held.set(False)
        _limiter.release()


@contextlib.asynccontextmanager
async def aheavy() -> AsyncIterator[None]:
    """heavy() for async code: the wait happens in a thread, so the app keeps answering. A Stop while waiting ends the
    wait and takes no slot; a slot that was taken just as the Stop came is given back."""
    if _held.get():
        yield
        return
    ctx = _job.get()
    stop = threading.Event()
    work = asyncio.ensure_future(asyncio.to_thread(_limiter.acquire, _slots_of(ctx), ctx, stop))
    try:
        await asyncio.shield(work)
    except BaseException:
        # Whatever ended the wait (a Stop, a cancelled job): let the waiting thread finish first, so it cannot take a
        # slot afterwards that nobody gives back.
        stop.set()
        while not work.done():
            try:
                await asyncio.wait([work])
            except asyncio.CancelledError:
                pass
        if not work.cancelled() and work.exception() is None:
            _limiter.release()
        raise
    _held.set(True)
    try:
        yield
    finally:
        _held.set(False)
        _limiter.release()


async def to_thread(fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """asyncio.to_thread(fn, ...) holding a heavy-work slot while fn runs. The slot is taken before the thread starts, so
    the function itself may call heavy() (that is then a no-op)."""
    async with aheavy():
        return await asyncio.to_thread(fn, *args, **kwargs)
