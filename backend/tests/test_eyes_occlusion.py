"""The eyes pass's painted ambient occlusion lands in the GLB, in both layouts a clean-up can carry: a separate
occlusion image, and occlusion in the red channel of the metallic-roughness image. Before the fix the eye squares kept
the old occlusion (near black in free texture space), so the eyes read black under ambient light."""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from vgac import imaging


def _png(size: int, rgb: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), rgb).save(buf, "PNG")
    return buf.getvalue()


def _write_glb(path: Path, shared: bool) -> Path:
    """A one-triangle GLB: base colour, metallic-roughness (green 128, red 40) and occlusion (red 40). Shared: the
    occlusion texture is the metallic-roughness image; separate: it is an image of its own."""
    position = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1]], np.float32).tobytes()
    images = [_png(8, (128, 128, 128)), _png(8, (40, 128, 0))]
    if not shared:
        images.append(_png(8, (40, 40, 40)))
    blobs = [position] + images
    offsets, bin_data = [], bytearray()
    for blob in blobs:
        while len(bin_data) % 4:
            bin_data.append(0)
        offsets.append(len(bin_data))
        bin_data += blob
    views = [{"buffer": 0, "byteOffset": offsets[0], "byteLength": len(position)}]
    views += [{"buffer": 0, "byteOffset": offsets[i + 1], "byteLength": len(images[i])} for i in range(len(images))]
    # texture 0: base colour (image 0); texture 1: metallic-roughness (image 1); texture 2: occlusion (image 2, if separate)
    gltf_images = [{"bufferView": 1 + i, "mimeType": "image/png"} for i in range(len(images))]
    textures = [{"source": 0}, {"source": 1}]
    occlusion_index = 1
    if not shared:
        textures.append({"source": 2})
        occlusion_index = 2
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0},
                                                "metallicRoughnessTexture": {"index": 1}},
                       "occlusionTexture": {"index": occlusion_index}}],
        "textures": textures,
        "images": gltf_images,
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                       "min": [0, 0, 0], "max": [1, 0, 1]}],
        "bufferViews": views,
        "buffers": [{"byteLength": len(bin_data)}],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    pad = bytes(bin_data) + b"\x00" * ((4 - len(bin_data) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(pad)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I", len(js)) + b"JSON" + js
                     + struct.pack("<I", len(pad)) + b"BIN\x00" + pad)
    return path


def _occlusion_red(path: Path) -> np.ndarray:
    """The red channel the material's occlusion reads, as an array."""
    data = path.read_bytes()
    jlen = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20:20 + jlen])
    bin_off = 20 + jlen
    bin_data = data[bin_off + 8:]
    mat = gltf["materials"][0]
    tex = gltf["textures"][mat["occlusionTexture"]["index"]]
    view = gltf["bufferViews"][gltf["images"][tex["source"]]["bufferView"]]
    raw = bin_data[view["byteOffset"]:view["byteOffset"] + view["byteLength"]]
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))[..., 0]


def _painted_ao(path: Path, value: int) -> Path:
    Image.new("RGB", (8, 8), (value, value, value)).save(path)
    return path


def test_painted_occlusion_replaces_a_separate_occlusion_image(tmp_path):
    glb = _write_glb(tmp_path / "head.glb", shared=False)
    ao = _painted_ao(tmp_path / "ao.png", 255)
    assert imaging.glb_replace_images(glb, occlusion=ao)
    assert (_occlusion_red(glb) == 255).all()


def test_painted_occlusion_writes_the_red_channel_of_a_shared_metallic_roughness_image(tmp_path):
    glb = _write_glb(tmp_path / "head.glb", shared=True)
    ao = _painted_ao(tmp_path / "ao.png", 255)
    assert imaging.glb_replace_images(glb, occlusion=ao)
    assert (_occlusion_red(glb) == 255).all()


def test_shared_occlusion_keeps_green_and_blue_when_only_occlusion_is_given(tmp_path):
    data_before = _write_glb(tmp_path / "head.glb", shared=True)
    ao = _painted_ao(tmp_path / "ao.png", 255)
    imaging.glb_replace_images(data_before, occlusion=ao)
    rgb = np.asarray(Image.open(io.BytesIO(_mr_bytes(data_before))).convert("RGB"))
    assert (rgb[..., 1] == 128).all() and (rgb[..., 2] == 0).all()


def test_without_occlusion_the_old_occlusion_stays(tmp_path):
    glb = _write_glb(tmp_path / "head.glb", shared=False)
    before = _occlusion_red(glb).copy()
    assert not imaging.glb_replace_images(glb)
    assert (_occlusion_red(glb) == before).all()


def _mr_bytes(path: Path) -> bytes:
    data = path.read_bytes()
    jlen = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20:20 + jlen])
    bin_data = data[20 + jlen + 8:]
    tex = gltf["textures"][gltf["materials"][0]["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"]]
    view = gltf["bufferViews"][gltf["images"][tex["source"]]["bufferView"]]
    return bin_data[view["byteOffset"]:view["byteOffset"] + view["byteLength"]]
