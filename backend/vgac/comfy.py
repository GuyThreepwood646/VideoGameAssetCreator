"""Async ComfyUI HTTP client.

Endpoints: POST /prompt, GET /history/{id}, GET /view, POST /upload/image, GET /system_stats,
POST /interrupt. A /prompt reply with node_errors is a failure,
and a history entry whose status is "error" raises ComfyError carrying the status payload so the
caller can inspect the exception type (SkinToken raises AssertionError for rigid meshes).
"""

from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import re
import shutil
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable

import httpx

from . import comfy_inputs
from .config import get_settings


# A busy engine can stop answering HTTP for minutes while it loads a large model (the 20 GB drawing model took 187 s
# to load cold on the 10 GB card in the realistic test of 2026-11-13, and two side-view jobs died with a ReadTimeout
# on a /history poll after 30 s). So a poll that times out while READING is not the engine going away: the connection
# was accepted, the process is there. wait() keeps polling until nothing has been read for ENGINE_STALL_SECONDS, then
# lets the timeout through (the job queue counts it as the engine lost). A connection that is refused or reset still
# raises at once, so a dead engine is noticed as fast as before.
ENGINE_STALL_SECONDS = 600.0
# How often wait() asks for the result. A job that finishes is noticed on average half a poll late, so a poll of one
# second cost about 0.5 s on each of the 30 or so card jobs of one asset. The first POLL_FAST_FOR seconds of a job are
# polled every POLL_FAST_SECONDS whatever the caller asked for (a local GET that costs the engine nothing: an unfinished
# job answers with an empty object); after that the caller's own interval applies, at most POLL_SLOW_MAX. The checks
# the poll feeds (progress, stop) run at the same rate, which also makes Stop answer sooner.
POLL_FAST_SECONDS = 0.25
POLL_FAST_FOR = 120.0
POLL_SLOW_MAX = 1.0
# The read timeout of POST /prompt. A submit is never repeated (a second try would draw the picture twice), so it
# waits as long as a poll may stall instead.
SUBMIT_READ_TIMEOUT = ENGINE_STALL_SECONDS
_LIST_TAIL = re.compile(r"\s+not in (?:\[|\().*$", re.S)
_LIST_ANYWHERE = re.compile(r"not in (?:\[|\().*?(?:\]|\))(?=[\"',}\s]|$)", re.S)


def scrub_node_errors(obj: Any) -> Any:
    """A copy of ComfyUI's validation errors without the lists of installed files. "Value not in list" carries the
    whole folder listing in `details` and in `extra_info.input_config`; only the input name and the value asked for
    are kept."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k == "input_config":
                continue
            if k == "details" and isinstance(v, str):
                out[k] = _LIST_TAIL.sub(" is not one of the installed files", v)
            else:
                out[k] = scrub_node_errors(v)
        return out
    if isinstance(obj, list):
        return [scrub_node_errors(x) for x in obj]
    return obj


def scrub_error_text(text: str) -> str:
    """The same for a reply that could not be read as JSON."""
    return _LIST_ANYWHERE.sub("not one of the installed files", text)


class ComfyError(RuntimeError):
    def __init__(self, message: str, status: dict[str, Any] | None = None, node_errors: dict[str, Any] | None = None):
        super().__init__(message)
        self.status = status or {}
        self.node_errors = node_errors or {}

    @property
    def exception_types(self) -> list[str]:
        """Exception type names reported in execution_error messages, if any."""
        out = []
        for msg in self.status.get("messages", []):
            if isinstance(msg, (list, tuple)) and len(msg) == 2 and isinstance(msg[1], dict):
                t = msg[1].get("exception_type")
                if t:
                    out.append(str(t))
        return out

    @property
    def exception_messages(self) -> list[str]:
        out = []
        for msg in self.status.get("messages", []):
            if isinstance(msg, (list, tuple)) and len(msg) == 2 and isinstance(msg[1], dict):
                m = msg[1].get("exception_message")
                if m:
                    out.append(str(m))
        return out

    def is_assertion(self) -> bool:
        return any(t.endswith("AssertionError") for t in self.exception_types)


log = logging.getLogger(__name__)


# A background cut-out (BiRefNet on one picture) takes under 2 s on the 10 GB card. On 2026-11-20 card B stopped on a
# cut-out request after many Qwen edit rounds (the log shows "Model BiRefNet prepared" and no result; /interrupt did
# not clear it). A cut-out with no result after this long is treated as hung, whatever the job time limit says.
CUTOUT_TIME_LIMIT_SECONDS = 300.0
CUTOUT_NODES = frozenset({"LoadBackgroundRemovalModel", "RemoveBackground"})


class ComfyStalled(ComfyError):
    """A prompt ran past its time limit with no result. The engine may be hung. Nothing here restarts ComfyUI."""


def time_limit_for(graph: dict[str, Any], default: float | None) -> float | None:
    """The time limit for one prompt: a cut-out graph gets at most CUTOUT_TIME_LIMIT_SECONDS, any other graph keeps
    the default (the job time limit)."""
    classes = {node.get("class_type") for node in graph.values() if isinstance(node, dict)}
    if classes & CUTOUT_NODES:
        return CUTOUT_TIME_LIMIT_SECONDS if default is None else min(default, CUTOUT_TIME_LIMIT_SECONDS)
    return default


# The prompts a running job has sent to the cards, as (client, prompt_id) pairs. The job queue sets this list when a job
# starts (jobs.JobQueue._execute) and ComfyClient.queue_prompt adds each prompt to it, so a stop withdraws the job's own
# prompts and no one else's. None outside a job.
JOB_PROMPTS: ContextVar[list[tuple["ComfyClient", str]] | None] = ContextVar("vgac_job_prompts", default=None)
# Interrupted prompt ids are remembered (bounded) so a second withdraw of the same prompt never sends a second
# interrupt: by then the prompt may have ended and another client's prompt may be the one running.
_INTERRUPTED_KEEP = 1000
# Prompt ids this app sent to any engine are remembered (bounded, one set for every client, because a client may send to
# another card's address) so a /queue reading can tell other senders' work from the app's own.
SENT_IDS_KEEP = 500
SENT_IDS: dict[str, None] = {}
FOREIGN_READ_SECONDS = 2.0


def _queued_ids(items: Any) -> list[str]:
    """The prompt ids in one list of a /queue answer (each item is [number, prompt_id, ...])."""
    return [item[1] for item in items or [] if isinstance(item, (list, tuple)) and len(item) > 1]


async def withdraw_job_prompts(prompts: list[tuple["ComfyClient", str]]) -> None:
    """ComfyClient.withdraw for each of a job's prompts, in the order they were sent."""
    for client, prompt_id in list(prompts):
        await client.withdraw(prompt_id)


class ComfyClient:
    """One long-lived httpx.AsyncClient per instance (created on first use, closed by aclose(), which JobQueue.stop
    calls), so the once-a-second /history polls reuse a connection. Each request passes its own timeout."""

    def __init__(self, base_url: str, name: str = "", timeout: float = 30.0, input_dir: Path | str | None = None,
                 output_dir: Path | str | None = None, data_dir: Path | str | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.name = name
        self.timeout = timeout
        self.input_dir = Path(input_dir) if input_dir else None
        # This backend's own data folder, where the record of the staged input files is kept (comfy_inputs). None
        # means the settings' library folder.
        self.data_dir = Path(data_dir) if data_dir else None
        self.output_dir = Path(output_dir) if output_dir else None
        self._http: httpx.AsyncClient | None = None
        self._http_loop: asyncio.AbstractEventLoop | None = None
        self._vram_cache: tuple[float, dict[str, Any]] | None = None
        self._vram_task: asyncio.Future[dict[str, Any]] | None = None  # the /system_stats read health_vram_summary waits on
        self._listings: dict[str, tuple[float, list[Any] | None]] = {}  # loader node -> (when asked, what it lists)
        # The address each prompt was sent to: wait() keeps asking there even if the client is pointed elsewhere
        # meanwhile (a prompt exists only on the engine that took it). Clients for addresses other than base_url.
        self._prompt_url: dict[str, str] = {}
        self.sent_ids = SENT_IDS  # shared by every client: prompt ids this app sent anywhere, oldest first (bounded)
        self._side: dict[str, tuple[httpx.AsyncClient, asyncio.AbstractEventLoop]] = {}
        self._interrupted: set[str] = set()  # prompt ids this client has interrupted (withdraw)
        # Prompts being waited on now (wait()): while above 0 the engine is working for us and its address is not
        # changed (instances.Supervisor.in_use).
        self.waiting = 0

    def _new_client(self, url: str) -> httpx.AsyncClient:
        # Loading the certificates takes 0.2 s or more on the event loop, and an http address needs none.
        return httpx.AsyncClient(base_url=url, timeout=self.timeout, verify=not url.startswith("http://"))

    def _client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        # A client's connections belong to the loop that opened them; a different loop (a test, a one-off asyncio.run)
        # gets its own client instead of reusing pooled connections from a dead loop.
        if self._http is None or self._http.is_closed or self._http_loop is not loop:
            self._http = self._new_client(self.base_url)
            self._http_loop = loop
        return self._http

    def _client_at(self, url: str) -> httpx.AsyncClient:
        """The client for `url`: the pooled one for base_url, else one kept for that address (a prompt sent there)."""
        url = url.rstrip("/")
        if url == self.base_url:
            return self._client()
        loop = asyncio.get_running_loop()
        got = self._side.get(url)
        if got is None or got[0].is_closed or got[1] is not loop:
            got = (self._new_client(url), loop)
            self._side[url] = got
        return got[0]

    def prompt_url(self, prompt_id: str) -> str:
        """The address `prompt_id` was sent to (base_url for one this client did not send)."""
        return self._prompt_url.get(prompt_id, self.base_url)

    def set_base_url(self, url: str) -> None:
        """Point the client at another address (the instance was found on another port, instances.Supervisor.locate).
        The pooled connections to the old address are dropped and the cached /system_stats answer forgotten."""
        url = url.rstrip("/")
        if url == self.base_url:
            return
        old = self._http
        self.base_url = url
        self._http, self._http_loop, self._vram_cache, self._listings = None, None, None, {}
        if old is not None and not old.is_closed:
            try:
                asyncio.get_running_loop().create_task(old.aclose())
            except RuntimeError:
                pass  # no loop: the old client is simply dropped

    async def object_info(self, node_class: str) -> dict[str, Any] | None:
        """GET /object_info/<node_class>: the node's description, or None when this ComfyUI has no such node. Raises on
        a connection error. Asks about one node only (never the full list)."""
        r = await self._client().get(f"/object_info/{node_class}", timeout=10.0)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        data = r.json()
        if not isinstance(data, dict):
            return None
        info = data.get(node_class)
        return info if isinstance(info, dict) else None

    async def aclose(self) -> None:
        side, self._side = list(self._side.values()), {}
        for c, _ in side:
            if not c.is_closed:
                try:
                    await c.aclose()
                except Exception:  # noqa: BLE001
                    pass
        http, self._http, self._http_loop = self._http, None, None
        if http is not None and not http.is_closed:
            try:
                await http.aclose()
            except Exception as e:  # noqa: BLE001  (a client from another, closed loop cannot be closed cleanly)
                log.debug("instance %s: closing the HTTP client failed: %s", self.name, e)

    async def system_stats(self) -> dict[str, Any]:
        """Raw /system_stats payload (devices with vram_total, vram_free, and so on)."""
        r = await self._client().get("/system_stats", timeout=3.0)
        r.raise_for_status()
        return r.json()

    def forget_cache(self) -> None:
        """Drop the cached /system_stats answer (the instance was just started or stopped)."""
        self._vram_cache = None

    async def cached_vram_summary(self, max_age: float = 5.0) -> dict[str, Any]:
        """vram_summary(), reused for `max_age` seconds: /api/health is polled every 2 s."""
        now = time.monotonic()
        if self._vram_cache is not None and now - self._vram_cache[0] < max_age:
            return self._vram_cache[1]
        summary = await self.vram_summary()
        self._vram_cache = (time.monotonic(), summary)
        return summary

    async def health_vram_summary(self, max_age: float = 5.0, wait: float = 1.0) -> dict[str, Any]:
        """cached_vram_summary() for /api/health, which answers within `wait` seconds even while this engine is busy.

        The /system_stats read runs as one background task that outlives the wait, so a slow engine is still read and its
        cache fills. Until a read finishes, the answer is the last one, marked `stale`; before any read has finished it
        says the engine has not answered yet."""
        if self._vram_cache is not None and time.monotonic() - self._vram_cache[0] < max_age:
            return self._vram_cache[1]
        task = self._vram_task
        if task is None or task.done() or task.get_loop() is not asyncio.get_running_loop():
            task = asyncio.ensure_future(self._refresh_vram())
            self._vram_task = task
        done, _ = await asyncio.wait({task}, timeout=wait)
        if task in done:
            return task.result()
        if self._vram_cache is not None:
            return {**self._vram_cache[1], "stale": True}
        return {"reachable": False, "stale": True, "error": "no answer yet", "devices": []}

    async def _refresh_vram(self) -> dict[str, Any]:
        summary = await self.vram_summary()
        self._vram_cache = (time.monotonic(), summary)
        return summary

    async def vram_summary(self) -> dict[str, Any]:
        """Reachability plus VRAM per device. Never raises."""
        try:
            stats = await self.system_stats()
        except Exception as e:  # connection refused, timeout, bad JSON
            return {"reachable": False, "error": str(e), "devices": []}
        devices = []
        for d in stats.get("devices", []):
            devices.append(
                {
                    "name": d.get("name"),
                    "type": d.get("type"),
                    "vram_total": d.get("vram_total"),
                    "vram_free": d.get("vram_free"),
                    "torch_vram_total": d.get("torch_vram_total"),
                    "torch_vram_free": d.get("torch_vram_free"),
                }
            )
        system = stats.get("system", {})
        self._argv = system.get("argv") if isinstance(system.get("argv"), list) else None
        return {
            "reachable": True,
            "comfyui_version": system.get("comfyui_version"),
            "python_version": system.get("python_version"),
            "devices": devices,
        }

    async def _listing(self, node_class: str, input_name: str) -> list[Any] | None:
        """What a loader node lists now (kept 30 s), or None when it cannot be asked."""
        from .preflight import combo_choices

        got = self._listings.get(node_class)
        if got is not None and time.monotonic() - got[0] < 30.0:
            return got[1]
        try:
            choices = combo_choices(await self.object_info(node_class), input_name)
        except Exception as e:  # noqa: BLE001  (the engine not answering is the submit's problem, not ours)
            log.debug("instance %s: could not list %s: %s", self.name, node_class, e)
            return None
        self._listings[node_class] = (time.monotonic(), choices)
        return choices

    async def _adapt_names(self, graph: dict[str, Any]) -> dict[str, Any]:
        """Name the files this engine really lists: another file the person pointed the app at, or an earlier copy, when the
        publisher's is not there (model_choices.apply_aliases), and Z-Image Turbo's all-in-one checkpoint when its split file is
        not there (zimage_fallback). Nothing is changed when the engine lists the publisher's file or cannot be asked."""
        from . import model_choices, models_setup, zimage_fallback

        try:
            table = models_setup.current_alias_table()
        except Exception as e:  # noqa: BLE001  (a broken choice file must never stop a draw)
            log.warning("instance %s: could not read the model choices: %s", self.name, e)
            table = {}
        wanted = model_choices.wanted_classes(graph, table) if table else set()
        if wanted:
            lists = {(c, i): await self._listing(c, i) for c, i in wanted}
            graph, notes = model_choices.apply_aliases(graph, table, lists)
            for n in notes:
                log.info("instance %s: %s", self.name, n)
        if zimage_fallback.wants(graph):
            new, note = zimage_fallback.adapt(graph, await self._listing("UNETLoader", "unet_name"),
                                              await self._listing("CheckpointLoaderSimple", "ckpt_name"))
            if note:
                log.info("instance %s: %s", self.name, note)
            graph = new
        return graph

    async def queue_prompt(self, graph: dict[str, Any], client_id: str | None = None) -> str:
        graph = await self._adapt_names(graph)
        body: dict[str, Any] = {"prompt": graph}
        if client_id:
            body["client_id"] = client_id
        url = self.base_url
        r = await self._client().post("/prompt", json=body,
                                      timeout=httpx.Timeout(self.timeout, read=SUBMIT_READ_TIMEOUT))
        if r.status_code >= 400:
            # Never pass the reply on verbatim: a "Value not in list" error lists every file in a model folder.
            try:
                data = scrub_node_errors(r.json())
                text = json.dumps(data)
            except Exception:
                data = {}
                text = scrub_error_text(r.text)
            if not isinstance(data, dict):
                data = {}
            raise ComfyError(f"/prompt returned {r.status_code}: {text[:2000]}", node_errors=data.get("node_errors") or {})
        data = r.json()
        if data.get("node_errors"):
            errors = scrub_node_errors(data["node_errors"])
            raise ComfyError("node_errors: " + str(errors)[:4000], node_errors=errors)
        prompt_id = data.get("prompt_id")
        if not prompt_id:
            raise ComfyError(f"/prompt did not return a prompt_id: {data}")
        self._prompt_url[prompt_id] = url
        self.sent_ids[prompt_id] = None
        while len(self.sent_ids) > SENT_IDS_KEEP:
            self.sent_ids.pop(next(iter(self.sent_ids)))
        sent = JOB_PROMPTS.get()
        if sent is not None:
            sent.append((self, prompt_id))
        return prompt_id

    async def history(self, prompt_id: str) -> dict[str, Any]:
        r = await self._client_at(self.prompt_url(prompt_id)).get(f"/history/{prompt_id}")
        r.raise_for_status()
        return r.json()

    async def foreign_count(self, timeout: float = FOREIGN_READ_SECONDS) -> int:
        """How many prompts this engine holds (running and pending) that this app did not send (a session's job).
        A read only (GET /queue). Raises on a refused connection, a bad answer or a read over `timeout` seconds."""
        async def read() -> dict[str, Any]:
            r = await self._client().get("/queue", timeout=timeout)
            r.raise_for_status()
            return r.json()
        state = await asyncio.wait_for(read(), timeout)
        ids = _queued_ids(state.get("queue_running")) + _queued_ids(state.get("queue_pending"))
        return sum(1 for i in ids if i not in self.sent_ids)

    async def queue_state(self) -> dict[str, Any]:
        r = await self._client().get("/queue", timeout=5.0)
        r.raise_for_status()
        return r.json()

    async def wait(self, prompt_id: str, poll_seconds: float = 1.0, timeout: float | None = None,
                   on_poll: Callable[[float], None] | None = None) -> dict[str, Any]:
        """Poll /history until the prompt completes. Returns the history entry.

        Raises ComfyError if the prompt ended in error or the timeout elapsed. A poll that times out while reading is
        tried again until nothing has been read for ENGINE_STALL_SECONDS (a busy engine loading a model); a refused
        or reset connection raises at once. Polls the address the prompt was sent to (prompt_url), whatever the
        client's address is now.
        """
        self.waiting += 1
        try:
            return await self._wait(prompt_id, poll_seconds, timeout, on_poll)
        finally:
            self.waiting -= 1
            self._prompt_url.pop(prompt_id, None)

    async def _wait(self, prompt_id: str, poll_seconds: float, timeout: float | None,
                    on_poll: Callable[[float], None] | None) -> dict[str, Any]:
        t0 = time.monotonic()
        last_answer = t0
        # The time limit counts from when the prompt leaves ComfyUI's pending queue, so a prompt waiting behind another
        # client's long job on a shared card is not taken for a hung one.
        started: float | None = None if timeout is not None else t0
        while True:
            try:
                hist = await self.history(prompt_id)
            except httpx.ReadTimeout:
                stalled = time.monotonic() - last_answer
                if stalled >= ENGINE_STALL_SECONDS:
                    raise
                log.info("instance %s: no answer to a poll for %.0f s; the engine is busy, waiting", self.name, stalled)
                hist = {}
            else:
                last_answer = time.monotonic()
            if prompt_id in hist:
                entry = hist[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise ComfyError(f"prompt {prompt_id} failed: {str(status)[:3000]}", status=status)
                if status.get("completed", True) or entry.get("outputs"):
                    entry["elapsed_seconds"] = round(time.monotonic() - t0, 1)
                    return entry
            elapsed = time.monotonic() - t0
            if on_poll:
                on_poll(elapsed)
            if started is None:
                started = await self._started_at(prompt_id)
            if timeout is not None and started is not None and time.monotonic() - started > timeout:
                raise ComfyStalled(f"prompt {prompt_id} timed out after {timeout}s")
            await asyncio.sleep(POLL_FAST_SECONDS if elapsed < POLL_FAST_FOR else min(poll_seconds, POLL_SLOW_MAX))

    async def _started_at(self, prompt_id: str) -> float | None:
        """None while the prompt still waits in ComfyUI's pending queue, else now. A failed queue read counts as
        started, so the limit still applies when the engine stops answering."""
        try:
            q = await self.queue_state()
            pending = q.get("queue_pending") or []
            if any(isinstance(item, (list, tuple)) and len(item) > 1 and item[1] == prompt_id for item in pending):
                return None
        except Exception:
            pass
        return time.monotonic()

    async def run(self, graph: dict[str, Any], poll_seconds: float = 1.0, timeout: float | None = None,
                  on_poll: Callable[[float], None] | None = None) -> dict[str, Any]:
        """Queue a graph and wait for it. Returns the history entry (with "outputs" and "elapsed_seconds")."""
        prompt_id = await self.queue_prompt(graph)
        entry = await self.wait(prompt_id, poll_seconds=poll_seconds, timeout=timeout, on_poll=on_poll)
        entry["prompt_id"] = prompt_id
        return entry

    @staticmethod
    def outputs_from_history(entry: dict[str, Any]) -> list[dict[str, Any]]:
        """Flatten every output file reference (images, gltf, mesh, files) from a history entry."""
        files: list[dict[str, Any]] = []
        for node_id, out in entry.get("outputs", {}).items():
            for key, items in out.items():
                if not isinstance(items, list):
                    continue
                for item in items:
                    if isinstance(item, dict) and "filename" in item:
                        files.append({"node": node_id, "output_key": key, **item})
        return files

    @staticmethod
    def images_of(entry: dict[str, Any], node: str | None = None) -> list[dict[str, Any]]:
        outs = entry.get("outputs", {})
        if node is not None:
            outs = {node: outs.get(node, {})}
        return [i for o in outs.values() for i in o.get("images", [])]

    @staticmethod
    def files_of(entry: dict[str, Any], key: str) -> list[Any]:
        """Collect output entries under an arbitrary key such as '3d', 'result' or 'text'."""
        return [i for o in entry.get("outputs", {}).values() for i in o.get(key, [])]

    @staticmethod
    def texts_of(entry: dict[str, Any], node: str) -> list[str]:
        out = entry.get("outputs", {}).get(node, {})
        return [str(t) for t in out.get("text", [])]

    async def download_output(self, item: dict[str, Any] | str, dest_path: Path | str) -> Path:
        if isinstance(item, str):
            item = {"filename": Path(item).name, "subfolder": Path(item).parent.as_posix() if Path(item).parent != Path(".") else "", "type": "output"}
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        params = {"filename": item["filename"], "subfolder": item.get("subfolder") or "", "type": item.get("type") or "output"}
        async with self._client().stream("GET", "/view", params=params, timeout=600.0) as r:
            if r.status_code >= 400:
                raise ComfyError(f"/view returned {r.status_code} for {item['filename']}")
            with open(dest, "wb") as f:
                async for chunk in r.aiter_bytes():
                    f.write(chunk)
        return dest

    async def upload_image(self, path: Path | str, subfolder: str = "", overwrite: bool = True) -> dict[str, Any]:
        """POST /upload/image. Returns {"name", "subfolder", "type"} as ComfyUI reports them."""
        p = Path(path)
        mime = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        data = {"overwrite": "true" if overwrite else "false"}
        if subfolder:
            data["subfolder"] = subfolder
        with open(p, "rb") as f:
            files = {"image": (p.name, f, mime)}
            r = await self._client().post("/upload/image", data=data, files=files, timeout=120.0)
        if r.status_code >= 400:
            raise ComfyError(f"/upload/image returned {r.status_code}: {r.text[:500]}")
        return r.json()

    async def stage_input(self, src: Path | str, name: str | None = None) -> str:
        """Make a local file available to LoadImage / VGACLoadTrimesh and return the name they expect.

        Copies into the shared input directory when configured (works for any file type), otherwise uploads through /upload/image (images only). Every copy is recorded in this backend's
        own record, so the clean-up (comfy_inputs.sweep) removes only what this backend staged.
        """
        src_p = Path(src)
        name = name or ("vgac_" + src_p.name)
        if self.input_dir is not None:
            self.input_dir.mkdir(parents=True, exist_ok=True)
            dest = self.input_dir / name
            await asyncio.to_thread(shutil.copy, src_p, dest)
            data_dir = self.data_dir if self.data_dir is not None else get_settings().library_path
            await asyncio.to_thread(comfy_inputs.remember, data_dir, name)
            return name
        info = await self.upload_image(src_p)
        sub = info.get("subfolder") or ""
        return (sub + "/" + info["name"]) if sub else info["name"]

    async def interrupt(self) -> None:
        """POST /interrupt: stops WHATEVER prompt runs on this card, of any client. Job code must not call it; stopping
        a job goes through withdraw()."""
        try:
            await self._client().post("/interrupt", timeout=5.0)
        except Exception as e:  # noqa: BLE001
            log.warning("instance %s: interrupt failed: %s", self.name, e)

    async def withdraw(self, prompt_id: str) -> str:
        """Take one prompt off this card, and no other prompt. POST /interrupt stops whatever runs on the card, so it is
        sent only when `prompt_id` is the prompt running. A prompt still waiting in ComfyUI's pending queue is deleted
        from that queue. When another prompt runs, or the prompt has ended, nothing is sent. A queue that cannot be read
        means nothing is sent either (never a blind interrupt). Never raises. Returns "interrupted", "deleted", "gone"
        or "failed"."""
        http = self._client_at(self.prompt_url(prompt_id))
        try:
            r = await http.get("/queue", timeout=5.0)
            r.raise_for_status()
            q = r.json()
            if prompt_id in _queued_ids(q.get("queue_running")):
                if prompt_id not in self._interrupted:
                    if len(self._interrupted) >= _INTERRUPTED_KEEP:
                        self._interrupted.clear()
                    self._interrupted.add(prompt_id)
                    await http.post("/interrupt", timeout=5.0)
                return "interrupted"
            if prompt_id in _queued_ids(q.get("queue_pending")):
                await http.post("/queue", json={"delete": [prompt_id]}, timeout=5.0)
                return "deleted"
            return "gone"
        except Exception as e:  # noqa: BLE001  (the card may be gone; nothing more to do)
            log.warning("instance %s: could not withdraw prompt %s: %s", self.name, prompt_id, e)
            return "failed"

    async def free(self) -> bool:
        """POST /free {"unload_models": true, "free_memory": true}: ComfyUI drops its loaded models and releases the
        card's memory (after the prompt it is running, if any). Used when a card is turned off in the app. Never
        raises (the instance may be down); returns whether ComfyUI accepted it."""
        try:
            r = await self._client().post("/free", json={"unload_models": True, "free_memory": True}, timeout=10.0)
            r.raise_for_status()
            self._vram_cache = None  # the next health read shows the freed memory
            return True
        except Exception as e:  # noqa: BLE001
            log.info("instance %s: /free failed (it may be down): %s", self.name, e)
            return False

    def last_argv(self) -> list[str] | None:
        """The command line the engine was started with, from its last /system_stats answer (None before one)."""
        return getattr(self, "_argv", None)

    def last_vram_summary(self) -> dict[str, Any] | None:
        """The last cached vram_summary(), however old, without a request (None before the first)."""
        return self._vram_cache[1] if self._vram_cache is not None else None
