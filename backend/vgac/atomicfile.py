"""Replacing a file in one step, so a reader sees the old file or the new one and never half of it (PL-290).
A leaf module (no imports from this package) because the picture and model code that needs it is itself imported by
the database module."""

from __future__ import annotations

import contextlib
import os
import shutil
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

REPLACE_TRIES = 10
REPLACE_WAIT = 0.2   # seconds between tries: about two seconds in all


class FileInUse(OSError):
    """A library file could not be replaced because something still has it open."""


def replace_file(tmp: Path, dest: Path) -> None:
    """os.replace with a short retry: on Windows it is refused while a reader (the viewer, a download) holds the
    destination open, and that is over in moments."""
    for attempt in range(REPLACE_TRIES):
        try:
            os.replace(tmp, dest)
            return
        except PermissionError as e:
            if attempt == REPLACE_TRIES - 1:
                raise FileInUse(f"{dest.name} is open in another program, so it could not be updated. Close it and try again.") from e
            time.sleep(REPLACE_WAIT)


@contextlib.contextmanager
def atomic_path(dest: Path | str) -> Iterator[Path]:
    """A temporary name beside `dest` to write the new file to; on a clean exit it replaces `dest` in one step, so a
    reader sees the old file or the new one and never half of it. The temporary name starts with a dot and ends in
    .partial, so a search for the real extension never picks it up. The caller writes it in the real format (a picture
    saver is given the format explicitly) and the temporary name is removed again when the write fails."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.partial")
    try:
        yield tmp
        replace_file(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def write_bytes_atomic(dest: Path | str, data: bytes) -> Path:
    with atomic_path(dest) as tmp:
        tmp.write_bytes(data)
    return Path(dest)


def write_text_atomic(dest: Path | str, text: str) -> Path:
    with atomic_path(dest) as tmp:
        tmp.write_text(text, encoding="utf-8")
    return Path(dest)


def copy_atomic(src: Path | str, dest: Path | str) -> Path:
    with atomic_path(dest) as tmp:
        shutil.copy2(src, tmp)
    return Path(dest)
