"""Paths that come from a request or from a file someone else made.

On Windows `Path(root) / "//host/share/x"` is a network path, and resolving it already connects to that host and sends
the user's Windows sign-in. A containment check after resolve() therefore comes too late: these checks run on the
string first. Model files can name pictures on such paths too, which Blender would open on import.
"""
from __future__ import annotations

import json
import mmap
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote


class UnsafePath(ValueError):
    """A path that is not a plain relative name inside its folder."""


def plain_parts(rel: str) -> list[str]:
    """The '/'-separated parts of a plain relative path: no backslash, colon (drive or stream), NUL, leading slash, or
    empty, '.' or '..' part. Raises UnsafePath otherwise."""
    parts = rel.split("/")
    if not rel or "\\" in rel or ":" in rel or "\0" in rel or any(p in ("", ".", "..") for p in parts):
        raise UnsafePath("not a plain relative path")
    return parts


def inside(root: Path, rel: str) -> Path:
    """root/rel resolved, for a plain relative rel that stays inside root after links are followed."""
    parts = plain_parts(rel)
    base = root.resolve()
    p = base.joinpath(*parts).resolve()
    if base not in p.parents:
        raise UnsafePath("path outside its folder")
    return p


def is_share(name: str) -> bool:
    """A network path (\\\\host\\share, //host/share, \\\\?\\UNC\\...), written with either slash, escaped or not."""
    return name.strip().replace("\\", "/").startswith("//")


def uri_is_share(uri: str) -> bool:
    """A glTF uri that names a network path once %-decoded (as importers decode it), with or without a file: scheme.
    Relative and local absolute pictures are fine: an artist's own textures often live elsewhere on their disk."""
    if uri.startswith("data:"):
        return False
    name = unquote(uri)
    if name[:5].lower() == "file:":
        name = name[5:]
        if name.startswith("///"):  # file:///C:/x is a local file
            return False
    return is_share(name)


def _gltf_uris(path: Path) -> list[str]:
    """The buffer and image uris of a .gltf, or of a .glb's JSON chunk (read alone, not the binary chunk)."""
    with open(path, "rb") as f:
        if path.suffix.lower() == ".glb":
            head = f.read(20)
            if len(head) < 20 or head[16:20] != b"JSON":
                return []
            data = f.read(int.from_bytes(head[12:16], "little"))
        else:
            data = f.read()
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return []
    return [str(x["uri"]) for key in ("buffers", "images") for x in doc.get(key, [])
            if isinstance(x, dict) and x.get("uri") is not None]


# FBX: a texture's FileName and RelativeFilename, binary (a string property: "S" and a 4-byte length) or text.
_FBX_NAME = re.compile(rb'(?:Relative)?File[Nn]ame(?:S(.{4})|\s*:\s*"([^"\r\n]*)")', re.S)
# OBJ and MTL: the lines that name other files, and a token on them that starts like a network path.
_OBJ_LINE = re.compile(rb"(?m)^[ \t]*(?:map_\w+|bump|disp|decal|refl|norm|mtllib)\b[^\r\n]*")
_OBJ_SHARE = re.compile(rb"(?:^|\s)(?:\\\\|//)[^\s\\/]")


def _fbx_names(data: Any) -> list[str]:
    names = []
    for m in _FBX_NAME.finditer(data):
        if m.group(1) is not None:
            n = int.from_bytes(m.group(1), "little")
            names.append(bytes(data[m.end():m.end() + min(n, 4096)]).decode("latin-1"))
        else:
            names.append(m.group(2).decode("latin-1"))
    return names


def model_names_share(path: Path) -> bool:
    """A model file that names a picture or file on a network path, which Blender would open (connecting to that
    computer and sending the user's Windows sign-in). Local paths, relative or absolute, are kept. Only the places
    each format keeps file names are read, since binary data holds "//" by chance."""
    ext = path.suffix.lower()
    if ext in (".gltf", ".glb"):
        return any(uri_is_share(u) for u in _gltf_uris(path))
    if ext not in (".fbx", ".obj", ".mtl") or path.stat().st_size == 0:
        return False
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if ext == ".fbx":
            return any(is_share(n) for n in _fbx_names(data))
        return any(_OBJ_SHARE.search(m.group(0)) for m in _OBJ_LINE.finditer(data))
