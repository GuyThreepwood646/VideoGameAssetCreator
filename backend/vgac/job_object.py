"""Windows Job Object process-tree guard (ported from AssetFurnace `processes.py`).

Ported from AssetFurnace (image-to-3dlab), https://github.com/Bingeljell/image-to-3dlab, Apache-2.0;
changed for VGAC.
Source file: image_to_3dlab/processes.py.

Assigning the native worker processes VGAC starts itself (not ComfyUI or Blender) to a Windows Job Object with
`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK` guarantees that
if the VGAC backend exits or crashes, Windows immediately cleans up every child GPU
worker process tree so VRAM is never stranded by orphan processes.
"""

from __future__ import annotations

import ctypes
import sys
from typing import Any

_JOB_HANDLE: int | None = None

JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JOB_OBJECT_LIMIT_BREAKAWAY_OK = 0x00000800
PROCESS_SET_QUOTA = 0x0100
PROCESS_TERMINATE = 0x0001


def _ensure_job() -> int | None:
    global _JOB_HANDLE
    if sys.platform != "win32":
        return None
    if _JOB_HANDLE is not None:
        return _JOB_HANDLE

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_uint32),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", ctypes.c_uint32),
            ("SchedulingClass", ctypes.c_uint32),
        ]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    k32 = ctypes.windll.kernel32
    k32.CreateJobObjectW.restype = ctypes.c_void_p
    job = k32.CreateJobObjectW(None, None)
    if not job:
        return None
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK
    ok = k32.SetInformationJobObject(
        ctypes.c_void_p(job),
        JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
        ctypes.byref(info),
        ctypes.sizeof(info),
    )
    if not ok:
        k32.CloseHandle(ctypes.c_void_p(job))
        return None
    _JOB_HANDLE = int(job)
    return _JOB_HANDLE


def assign_process(proc_or_pid: Any) -> bool:
    """Attach a subprocess.Popen or integer PID to the KILL_ON_JOB_CLOSE job object.
    Returns True if assigned, False on non-Windows or if the OS declines."""
    if sys.platform != "win32":
        return False
    job = _ensure_job()
    if job is None:
        return False
    pid = int(getattr(proc_or_pid, "pid", proc_or_pid))
    k32 = ctypes.windll.kernel32
    k32.OpenProcess.restype = ctypes.c_void_p
    hproc = k32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, pid)
    if not hproc:
        return False
    try:
        return bool(k32.AssignProcessToJobObject(ctypes.c_void_p(job), ctypes.c_void_p(hproc)))
    finally:
        k32.CloseHandle(ctypes.c_void_p(hproc))
