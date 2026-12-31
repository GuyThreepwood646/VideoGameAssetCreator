"""Notices another program taking memory on a graphics card, so the app can let go of its models (JobQueue._watch_loop).

Windows counts each process's dedicated memory per card ("GPU Process Memory" performance counters); NVIDIA's own tools
do not on a desktop driver. A card's engine keeps its models until a process that is not part of the app grows by
GROWTH_BYTES or more on that card while the engine holds them.

Sampler reads the machine (counters, which process is whose); CardWatch is the rule, on plain numbers."""
from __future__ import annotations

import ctypes
import logging
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("vgac.gpuwatch")

MB = 1024**2
GROWTH_BYTES = 500 * MB
HOLDING_BYTES = int(1.5 * 1024 * MB)   # an engine under this has nothing worth giving back (cardmem.OWN_RECLAIMABLE_MIN_GB)
SAMPLE_SECONDS = 1.0
_SYSTEM = {"dwm.exe", "csrss.exe"}     # the desktop itself: it grows with windows, it does not ask for the card


@dataclass
class CardWatch:
    """One card. `see` takes each sample's memory by process and answers who has just asked for the card."""
    baseline: dict[int, int] = field(default_factory=dict)
    wanted: dict[int, int] = field(default_factory=dict)   # pid -> what it held before it asked
    held: bool = False
    engine: set[int] = field(default_factory=set)   # empty: nothing seen yet

    def see(self, usage: dict[int, int], engine: set[int], outsider: Callable[[int], str | None]) -> list[tuple[int, str, int]]:
        """[(pid, program, bytes grown)] for the programs that have just grown GROWTH_BYTES while the engine holds
        its models. Each is told once; it stays in `wanted` until it is back under that."""
        holding = sum(usage.get(p, 0) for p in engine) >= HOLDING_BYTES
        if engine != self.engine:   # the first look, or a restarted engine: what is there now asked for nothing
            self.engine, self.held, self.baseline, self.wanted = set(engine), holding, dict(usage), {}
            return []
        armed = holding or self.held   # Windows may page the engine out in the same sample the other program grows
        self.held = holding
        self.wanted = {p: b for p, b in self.wanted.items() if usage.get(p, 0) - b >= GROWTH_BYTES}
        asked = []
        if armed:
            for pid, now in usage.items():
                before = min(self.baseline.get(pid, 0), now)
                self.baseline[pid] = before
                if pid in engine or now - before < GROWTH_BYTES:
                    continue
                program = outsider(pid)
                self.baseline[pid] = now
                if program is not None:
                    self.wanted.setdefault(pid, before)
                    asked.append((pid, program, now - before))
            self.baseline = {p: b for p, b in self.baseline.items() if p in usage}
        if not holding:
            self.baseline = dict(usage)
        return asked


# --- this machine --------------------------------------------------------------------------------------------------

class _Value(ctypes.Structure):
    _fields_ = [("status", ctypes.c_uint32), ("value", ctypes.c_longlong)]


class _Item(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar_p), ("counter", _Value)]


_INSTANCE = re.compile(r"pid_(\d+)_luid_0x([0-9a-f]+)_0x([0-9a-f]+)", re.I)
_PDH_LARGE = 0x400


class Sampler:
    """The counters and process table of this PC. Raises OSError where they cannot be read. Blocking."""

    def __init__(self) -> None:
        self._pdh = ctypes.WinDLL("pdh")
        self._query, self._counter = ctypes.c_void_p(), ctypes.c_void_p()
        self._check(self._pdh.PdhOpenQueryW(None, None, ctypes.byref(self._query)))
        self._check(self._pdh.PdhAddEnglishCounterW(self._query, r"\GPU Process Memory(*)\Dedicated Usage", None,
                                                    ctypes.byref(self._counter)))
        self._luids = _card_luids()
        self._engines: dict[int, int] = {}   # port -> pid listening on it

    @staticmethod
    def _check(status: int) -> None:
        if status:
            raise OSError(f"performance counters: 0x{status & 0xffffffff:08x}")

    def memory(self) -> dict[int, dict[int, int]]:
        """{card's LUID: {pid: dedicated bytes}}."""
        self._check(self._pdh.PdhCollectQueryData(self._query))
        size, count = ctypes.c_uint32(0), ctypes.c_uint32(0)
        self._pdh.PdhGetFormattedCounterArrayW(self._counter, _PDH_LARGE, ctypes.byref(size), ctypes.byref(count), None)
        buffer = ctypes.create_string_buffer(size.value or 1)
        self._check(self._pdh.PdhGetFormattedCounterArrayW(self._counter, _PDH_LARGE, ctypes.byref(size),
                                                           ctypes.byref(count), buffer))
        items = ctypes.cast(buffer, ctypes.POINTER(_Item))
        out: dict[int, dict[int, int]] = {}
        for i in range(count.value):
            m = _INSTANCE.search(items[i].name or "")
            if m:
                pid, luid = int(m[1]), (int(m[2], 16) << 32) | int(m[3], 16)
                card = out.setdefault(luid, {})
                card[pid] = card.get(pid, 0) + items[i].counter.value
        return out

    def luid(self, bus_id: str) -> int | None:
        return self._luids.get(bus_key(bus_id))

    def engine_pids(self, port: int) -> set[int]:
        """The process listening on an engine's port (looked up again once it is gone)."""
        import psutil

        pid = self._engines.get(port)
        if pid is None or not psutil.pid_exists(pid):
            self._engines.pop(port, None)
            for c in psutil.net_connections("tcp"):
                if c.status == psutil.CONN_LISTEN and c.laddr.port == port and c.pid:
                    pid = self._engines[port] = c.pid
                    break
        return {pid} if port in self._engines else set()

    def outsider(self, pid: int) -> str | None:
        """The program's name when `pid` is not the app's own: not the backend or a child of it (engines, Blender),
        not an engine on one of its ports, not its window, not the desktop. None for those and for a gone process."""
        import psutil

        root = str(Path(__file__).resolve().parents[2]).lower()
        try:
            p = psutil.Process(pid)
            name = p.name()
            if name.lower() in _SYSTEM or pid == os.getpid() or pid in self._engines.values():
                return None
            if any(a.pid == os.getpid() or a.pid in self._engines.values() for a in p.parents()):
                return None
            if name.lower() in ("vgac.exe", "msedgewebview2.exe", "electron.exe"):
                told = " ".join(p.cmdline()).lower()
                # WebView2 names the program it draws for; its data folder may be anywhere
                if "--webview-exe-name=vgac.exe" in told or root in told + p.exe().lower():
                    return None
            return name
        except psutil.AccessDenied:
            return f"process {pid}"
        except psutil.Error:
            return None


def bus_key(bus_id: str) -> tuple[int, str]:
    """"00000000:01:00.0" (nvidia-smi) and "0000:01:00.0" (CUDA) name the same slot."""
    domain, _, rest = bus_id.strip().lower().partition(":")
    return int(domain or "0", 16), rest


def _card_luids() -> dict[tuple[int, str], int]:
    """{PCI slot: LUID} from the CUDA driver, the name the counters use for a card."""
    cuda = ctypes.WinDLL("nvcuda")
    if cuda.cuInit(0):
        raise OSError("the CUDA driver did not start")
    n = ctypes.c_int()
    cuda.cuDeviceGetCount(ctypes.byref(n))
    out = {}
    for i in range(n.value):
        device, mask = ctypes.c_int(), ctypes.c_uint()
        luid, bus = (ctypes.c_ubyte * 8)(), ctypes.create_string_buffer(32)
        if (cuda.cuDeviceGet(ctypes.byref(device), i) or cuda.cuDeviceGetPCIBusId(bus, 32, device)
                or cuda.cuDeviceGetLuid(luid, ctypes.byref(mask), device)):
            continue
        out[bus_key(bus.value.decode())] = int.from_bytes(bytes(luid), "little")
    return out


def _open() -> Any:
    if sys.platform != "win32":
        return None
    try:
        return Sampler()
    except (OSError, AttributeError) as e:
        log.warning("another program's use of the graphics cards cannot be watched here (%s); idle cards unload after "
                    "a minute as before", e)
        return None


# Replaced in tests (conftest: no test reads this machine's cards).
opener: Callable[[], Any] = _open
