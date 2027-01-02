"""Files on this PC for the owner's phone (docs/PHONE.md): the phone's own file chooser only sees the phone, so the
upload boxes also offer "From the PC", which browses here and hands the chosen file to the same upload as a phone file.

Only the person's Desktop, Downloads, Documents and Pictures folders (and the folders inside them) can be listed, and
only files of the kinds the app takes can be read. Hidden files and folders are left out. The routes are behind the
same gate as every other route, so only the PC itself and the saved phone reach them.

Routes:
  GET /api/pc-files                       {roots: [{name, path}]}: the folders a person can start from.
  GET /api/pc-files?path=<dir>&kinds=...  {path, name, parent, folders: [{name, path}], files: [{name, path, bytes,
                                          modified}], more}: one folder, newest files first. `kinds` is a comma list
                                          of extensions (".png,.jpg"); without it every kind the app takes is listed.
                                          `parent` is null at a root. 404 outside the roots or for a missing folder.
  GET /api/pc-files/file?path=<file>      the file's bytes. 404 outside the roots, for a kind the app does not take,
                                          or for a missing file.
"""

from __future__ import annotations

import ctypes
import os
import stat
import sys
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

router = APIRouter(prefix="/api/pc-files", tags=["files"])

# Every kind of file an upload box in the app takes: pictures, 3D models, animations and pack zips.
KINDS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".glb", ".gltf", ".fbx", ".obj", ".bvh", ".zip"})
MEDIA = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
         ".glb": "model/gltf-binary", ".gltf": "model/gltf+json", ".zip": "application/zip"}
MAX_ENTRIES = 400  # per folder; `more` says some were left out

# Windows known folders (they may be moved, for example into OneDrive), with the usual place as the fallback.
_KNOWN = (
    ("Desktop", "B4BFCC3A-DB2C-424C-B029-7FE99A87C641"),
    ("Downloads", "374DE290-123F-4565-9164-39C4925E467B"),
    ("Documents", "FDD39AD0-238F-46AF-ADB4-6C85480369C7"),
    ("Pictures", "33E28130-4E1E-4676-835A-98395C3BC3BB"),
)

# Tests point this elsewhere: a list of (name, folder).
roots_override: list[tuple[str, Path]] | None = None


def _known_folder(guid: str) -> Path | None:
    if sys.platform != "win32":
        return None
    try:
        raw = uuid.UUID(guid).bytes_le
        out = ctypes.c_wchar_p()
        if ctypes.windll.shell32.SHGetKnownFolderPath(raw, 0, None, ctypes.byref(out)) != 0:
            return None
        try:
            return Path(out.value) if out.value else None
        finally:
            ctypes.windll.ole32.CoTaskMemFree(out)
    except (OSError, AttributeError, ValueError):
        return None


def roots() -> list[tuple[str, Path]]:
    if roots_override is not None:
        return roots_override
    found = []
    for name, guid in _KNOWN:
        folder = _known_folder(guid) or Path.home() / name
        if folder.is_dir():
            found.append((name, folder.resolve()))
    return found


def _inside(path: str) -> Path:
    """The real path, when it is one of the roots or inside one; 404 otherwise (the same answer as a missing file)."""
    try:
        target = Path(path).resolve()
    except (OSError, ValueError):
        raise HTTPException(404, "That file or folder is not there.") from None
    for _name, root in roots():
        root = root.resolve()
        if target == root or root in target.parents:
            return target
    raise HTTPException(404, "That file or folder is not there.")


def _hidden(entry: os.DirEntry) -> bool:
    if entry.name.startswith(".") or entry.name.lower() in ("desktop.ini", "thumbs.db"):
        return True
    attrs = getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0)
    return bool(attrs & (getattr(stat, "FILE_ATTRIBUTE_HIDDEN", 2) | getattr(stat, "FILE_ATTRIBUTE_SYSTEM", 4)))


def _kinds(text: str | None) -> frozenset[str]:
    if not text:
        return KINDS
    asked = {("." + k.strip().lower().lstrip(".")) for k in text.split(",") if k.strip()}
    return frozenset(asked & KINDS)


@router.get("")
def list_folder(path: str | None = None, kinds: str | None = None) -> dict[str, Any]:
    if not path:
        return {"roots": [{"name": n, "path": str(p)} for n, p in roots()]}
    folder = _inside(path)
    if not folder.is_dir():
        raise HTTPException(404, "That file or folder is not there.")
    wanted = _kinds(kinds)
    folders: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    try:
        entries = list(os.scandir(folder))
    except OSError:
        raise HTTPException(404, "That folder cannot be read.") from None
    for e in entries:
        try:
            if _hidden(e):
                continue
            if e.is_dir():
                folders.append({"name": e.name, "path": str(folder / e.name)})
            elif e.is_file() and Path(e.name).suffix.lower() in wanted:
                st = e.stat()
                files.append({"name": e.name, "path": str(folder / e.name), "bytes": st.st_size, "modified": int(st.st_mtime)})
        except OSError:
            continue
    folders.sort(key=lambda f: f["name"].lower())
    files.sort(key=lambda f: -f["modified"])
    more = len(folders) + len(files) > MAX_ENTRIES
    files = files[: max(0, MAX_ENTRIES - len(folders[:MAX_ENTRIES]))]
    root_paths = {p.resolve() for _n, p in roots()}
    name = next((n for n, p in roots() if p.resolve() == folder), folder.name)
    return {"path": str(folder), "name": name, "parent": None if folder in root_paths else str(folder.parent),
            "folders": folders[:MAX_ENTRIES], "files": files, "more": more}


@router.get("/file")
def read_file(path: str) -> FileResponse:
    target = _inside(path)
    suffix = target.suffix.lower()
    if suffix not in KINDS or not target.is_file():
        raise HTTPException(404, "That file or folder is not there.")
    return FileResponse(target, media_type=MEDIA.get(suffix, "application/octet-stream"), filename=target.name)
