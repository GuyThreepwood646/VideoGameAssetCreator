"""Paths from requests and from model files (vgac/safepath.py): refused on the string, before any file-system call,
because resolving a network path on Windows already connects to that computer."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from vgac import safepath

BAD = ["//host/share/x.png", "\\\\host\\share\\x.png", "C:/Windows/win.ini", "a/../b", "../x", "./a", "a//b", "/abs",
       "a\0b", "", "a/", "x.png:stream"]


@pytest.mark.parametrize("rel", BAD)
def test_unsafe_paths_are_refused_before_any_file_system_call(rel: str, tmp_path: Path, monkeypatch):
    def no_resolve(self, *a, **k):
        raise AssertionError(f"resolve() ran on {self}")

    monkeypatch.setattr(Path, "resolve", no_resolve)
    with pytest.raises(safepath.UnsafePath):
        safepath.inside(tmp_path, rel)


def test_a_plain_path_inside_its_folder_is_kept(tmp_path: Path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "b.png").write_bytes(b"x")
    assert safepath.inside(tmp_path, "a/b.png") == (tmp_path / "a" / "b.png").resolve()


def test_network_paths_are_recognised_in_every_spelling():
    for s in ("\\\\host\\share\\a.png", "//host/share/a.png", "\\\\?\\UNC\\host\\a", "\\\\\\\\host\\\\a.png", " //h/a"):
        assert safepath.is_share(s), s
    for s in ("C:\\tex\\a.png", "tex/a.png", "a.png", "C:\\\\tex\\\\a.png", ""):
        assert not safepath.is_share(s), s


def test_only_gltf_uris_on_a_network_path_are_refused():
    for u in ("//host/share/a.png", "%5C%5Chost%5Cshare%5Ca.png", "file://host/share/a.png", "FILE:%5C%5Chost%5Ca.png"):
        assert safepath.uri_is_share(u), u
    # embedded, relative and local absolute pictures keep working: an artist's textures often live elsewhere on disk
    for u in ("data:image/png;base64,AAAA", "textures/a%20b.png", "../a.png", "C:/Users/Artist/tex/a.png",
              "file:///C:/Users/Artist/a.png", "/a.png"):
        assert not safepath.uri_is_share(u), u


def _gltf(uri: str) -> bytes:
    return json.dumps({"asset": {"version": "2.0"}, "images": [{"uri": uri}]}).encode()


def _glb(doc: bytes, binary: bytes = b"") -> bytes:
    doc += b" " * (-len(doc) % 4)
    body = struct.pack("<I4s", len(doc), b"JSON") + doc
    if binary:
        binary += b"\0" * (-len(binary) % 4)
        body += struct.pack("<I4s", len(binary), b"BIN\0") + binary
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


def _fbx_binary(name: bytes) -> bytes:
    return (b"Kaydara FBX Binary  \x00\x1a\x00" + b"\x00" * 40 + b"\x10RelativeFilenameS" + struct.pack("<I", len(name))
            + name + b"\x00" * 20)


CASES = {
    "share.gltf": (_gltf("//host/share/a.png"), True),
    "encoded.gltf": (_gltf("%5C%5Chost%5Cshare%5Ca.png"), True),
    "plain.gltf": (_gltf("tex/a.png"), False),
    "local.gltf": (_gltf("D:/Art/textures/a.png"), False),
    "share.glb": (_glb(_gltf("//host/share/a.png")), True),
    # binary data holds "//host/" by chance; only the JSON chunk is read
    "noise.glb": (_glb(_gltf("data:image/png;base64,AAAA"), b"\x01//host/x/\x02" * 10), False),
    "share.fbx": (_fbx_binary(b"\\\\host\\share\\a.png"), True),
    "local.fbx": (_fbx_binary(b"C:\\Users\\Artist\\tex\\a.png"), False),
    "text.fbx": (b'; FBX 7.4.0 project file\nTexture: {\n  RelativeFilename: "\\\\host\\share\\a.png"\n}\n', True),
    "noise.fbx": (b"Kaydara FBX Binary  \x00\x1a\x00" + b"\x05//host/x/\x07" * 50, False),
    "share.mtl": (b"newmtl a\nmap_Kd //host/share/a.png\n", True),
    "backslash.mtl": (b"newmtl a\nmap_Kd -s 1 1 1 \\\\host\\share\\a.png\n", True),
    "plain.mtl": (b"newmtl a\nmap_Kd tex/a.png\n", False),
    "local.mtl": (b"newmtl a\nmap_Kd D:\\Art\\textures\\a.png\n", False),
    "share.obj": (b"mtllib \\\\host\\share\\m.mtl\nv 0 0 0\n", True),
    "comment.obj": (b"# made at //host/share/\nv 0 0 0\n", False),
    "empty.obj": (b"", False),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_model_files_naming_a_network_path_are_found(name: str, tmp_path: Path):
    data, expect = CASES[name]
    p = tmp_path / name
    p.write_bytes(data)
    assert safepath.model_names_share(p) is expect
