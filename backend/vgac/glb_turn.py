"""Turn a GLB half a turn about its vertical axis, and the cameras that saw it.

pixal3d.cpp writes its models facing -Z; VGAC's other builders and every later step treat +Z as the front. The turn goes
into the vertex data, not a node rotation, so readers of raw positions (the silhouette audit, the texture checks) see
the turned model. The cameras saved beside a run (`<run>.svviews/transforms.json`) turn with it so a picture projected
through them still lands on the front.

A turned GLB is stamped in `asset.extras` (FACING_KEY), so a second turn changes nothing.

Ported from AssetFurnace (image_to_3dlab/glb_turn.py, https://github.com/Bingeljell/image-to-3dlab), Apache-2.0,
changed for VGAC: the stamp names VGAC, and the GLB reading helpers (bounds, base colour picture) live here too.
"""

from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np

# asset.extras key and value marking a GLB whose front is +Z.
FACING_KEY = "vgac_facing"
FRONT = "+Z"
# transforms.json key marking cameras turned to match.
CAMERA_KEY = "vgac_turned"

GLB_MAGIC, JSON_CHUNK, BIN_CHUNK = 0x46546C67, 0x4E4F534A, 0x004E4942
FLOAT = 5126
# Half a turn about +Y negates X and Z. Positions, normals and tangents' xyz all turn; a tangent's w (handedness)
# does not, because a rotation keeps handedness.
TURNED_ATTRIBUTES = ("POSITION", "NORMAL", "TANGENT")
NODE_TRANSFORMS = ("matrix", "rotation", "translation", "scale")


def parse_glb(data: bytes) -> tuple[dict[str, Any], bytes]:
    magic, _version, _length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        raise ValueError("not a GLB file")
    offset, document, binary = 12, None, b""
    while offset < len(data):
        length, kind = struct.unpack_from("<II", data, offset)
        chunk = data[offset + 8:offset + 8 + length]
        if kind == JSON_CHUNK:
            document = json.loads(chunk)
        elif kind == BIN_CHUNK:
            binary = chunk
        offset += 8 + length
    if document is None:
        raise ValueError("GLB has no JSON chunk")
    return document, binary


def build_glb(document: dict[str, Any], binary: bytes) -> bytes:
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    binary += b"\0" * (-len(binary) % 4)
    chunks = struct.pack("<II", len(text), JSON_CHUNK) + text
    if binary:
        chunks += struct.pack("<II", len(binary), BIN_CHUNK) + binary
    return struct.pack("<III", GLB_MAGIC, 2, 12 + len(chunks)) + chunks


def faces_front(document: dict[str, Any]) -> bool:
    """Has this GLB been turned to face +Z?"""
    return (document.get("asset", {}).get("extras") or {}).get(FACING_KEY) == FRONT


def turn_glb(data: bytes) -> bytes:
    """The GLB turned half a turn about Y and stamped as facing front; one already turned is returned unchanged.
    Refuses what it cannot turn correctly (node transforms, sparse or non-float vertex data) rather than half-turning it."""
    document, binary = parse_glb(data)
    if faces_front(document):
        return data
    for node in document.get("nodes", []):
        if any(key in node for key in NODE_TRANSFORMS):
            raise ValueError("GLB has node transforms; only raw vertex data is turned")
    accessors = document.get("accessors", [])
    turned: set[int] = set()
    for mesh in document.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            for source in [primitive.get("attributes", {}), *primitive.get("targets", [])]:
                for name in TURNED_ATTRIBUTES:
                    if name in source:
                        turned.add(source[name])
    out = bytearray(binary)
    views = document.get("bufferViews", [])
    for index in sorted(turned):
        accessor = accessors[index]
        if accessor.get("componentType") != FLOAT or "sparse" in accessor:
            raise ValueError(f"accessor {index} is not plain float data; cannot turn it")
        width = {"VEC3": 3, "VEC4": 4}[accessor["type"]]
        view = views[accessor["bufferView"]]
        stride = view.get("byteStride", width * 4)
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        rows = np.ndarray((accessor["count"], width), dtype="<f4", buffer=out, offset=start, strides=(stride, 4))
        rows[:, 0] *= -1
        rows[:, 2] *= -1
        if "min" in accessor and "max" in accessor:
            low, high = list(accessor["min"]), list(accessor["max"])
            for axis in (0, 2):
                low[axis], high[axis] = -accessor["max"][axis], -accessor["min"][axis]
            accessor["min"], accessor["max"] = low, high
    document.setdefault("asset", {"version": "2.0"}).setdefault("extras", {})[FACING_KEY] = FRONT
    return build_glb(document, bytes(out))


# The same half turn seen from pixal3d.cpp's camera frame: GLB (x, y, z) is view (-x, z, y), so negating GLB x and z
# negates view x and y, which is half a turn about view Z.
VIEW_TURN = np.diag([-1.0, -1.0, 1.0, 1.0])


def turn_cameras(transforms: dict[str, Any]) -> dict[str, Any]:
    """transforms.json with every camera turned to match a turned GLB. Turning twice changes nothing."""
    if transforms.get(CAMERA_KEY):
        return transforms
    turned = dict(transforms)
    turned["frames"] = [{**frame, "transform_matrix": (VIEW_TURN @ np.asarray(frame["transform_matrix"], dtype=float)).tolist()}
                        for frame in transforms.get("frames", [])]
    turned[CAMERA_KEY] = True
    return turned


def glb_bounds(data: bytes) -> np.ndarray:
    """[[min x, y, z], [max x, y, z]] over every primitive's POSITION accessor."""
    document, _ = parse_glb(data)
    lows, highs = [], []
    for mesh in document.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            accessor = document["accessors"][primitive["attributes"]["POSITION"]]
            lows.append(accessor["min"])
            highs.append(accessor["max"])
    return np.array([np.min(lows, axis=0), np.max(highs, axis=0)])


def triangle_count(data: bytes) -> int:
    """Triangles over every indexed primitive (index count / 3); a primitive without indices counts its vertices / 3."""
    document, _ = parse_glb(data)
    total = 0
    for mesh in document.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            idx = primitive.get("indices")
            ref = idx if idx is not None else primitive["attributes"]["POSITION"]
            total += int(document["accessors"][ref]["count"]) // 3
    return total


def base_colour_image(data: bytes) -> tuple[bytes, str] | None:
    """(picture bytes, mime type) of the first material's base colour texture when it is stored in the GLB, else None."""
    document, binary = parse_glb(data)
    try:
        material = document["materials"][0]
        tex = document["textures"][material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
        image = document["images"][tex["source"]]
        view = document["bufferViews"][image["bufferView"]]
    except (KeyError, IndexError, TypeError):
        return None
    start = view.get("byteOffset", 0)
    return binary[start:start + view["byteLength"]], str(image.get("mimeType", "image/png"))
