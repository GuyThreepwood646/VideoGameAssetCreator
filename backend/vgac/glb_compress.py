"""Re-encode a GLB's embedded textures without touching its geometry, skins, or morph targets.

Ported from AssetFurnace (image-to-3dlab), https://github.com/Bingeljell/image-to-3dlab, Apache-2.0;
changed for VGAC.
Source file: scripts/compress_glb_textures.py.

Supports:
* JPEG (default, core glTF — universal engine compatibility)
* WebP (`EXT_texture_webp` for web/three.js delivery)
* PNG (lossless fallback, automatically used when visible alpha is present)
* Separate resolution caps for colour (`max_size`), normal (`normal_size`), and data maps (`map_size`)
* `drop_surface_maps`: strip normal, metallic-roughness, and occlusion maps for ultra-light flat/matte budgets

Rewrites the GLB chunk-by-chunk so accessors, skins, morph targets, and extras keep their exact indices.
"""

from __future__ import annotations

import argparse
import io
import json
import struct
from pathlib import Path
from typing import Any

JSON_CHUNK = 0x4E4F534A
BIN_CHUNK = 0x004E4942

DATA_SLOTS = ("metallicRoughnessTexture", "normalTexture", "occlusionTexture")
SURFACE_SLOTS = ("normalTexture", "occlusionTexture")

WEBP_EXTENSION = "EXT_texture_webp"
MIME = {"webp": "image/webp", "jpeg": "image/jpeg", "png": "image/png"}
OPAQUE_ALPHA = 254
DEFAULT_MAX_SIZE = 2048
DEFAULT_NORMAL_SIZE = 2048
MAX_TEXTURE_SIZE = 4096


class _DefaultSize:
    """Sentinel distinguishing omitted size caps from explicit None (uncapped)."""

    def __repr__(self) -> str:
        return str(DEFAULT_MAX_SIZE)


_DEFAULT_SIZE = _DefaultSize()


def resolve_size_cap(size: int | None | _DefaultSize, target_size: int | None = None,
                     default: int = DEFAULT_MAX_SIZE) -> int | None:
    """Resolve colour/normal cap: explicit value (including None) wins; else target_size clamped to [default, 4096], fallback default."""
    if size is not _DEFAULT_SIZE:
        return size
    if target_size is None:
        return default
    return min(max(int(target_size), default), MAX_TEXTURE_SIZE)


def parse_glb(data: bytes) -> tuple[dict, bytes]:
    """Split a GLB into its JSON and binary chunks."""
    if data[:4] != b"glTF":
        raise ValueError("not a GLB (missing glTF magic)")
    offset = 12
    document: dict | None = None
    binary = b""
    while offset < len(data):
        length, kind = struct.unpack_from("<II", data, offset)
        chunk = data[offset + 8 : offset + 8 + length]
        if kind == JSON_CHUNK:
            document = json.loads(chunk)
        elif kind == BIN_CHUNK:
            binary = chunk
        offset += 8 + length + (-length % 4)
    if document is None:
        raise ValueError("GLB has no JSON chunk")
    return document, binary


def build_glb(document: dict, binary: bytes) -> bytes:
    """Reassemble a GLB, padding both chunks as the spec requires."""
    json_chunk = json.dumps(document, separators=(",", ":")).encode()
    json_chunk += b" " * (-len(json_chunk) % 4)
    binary = binary + b"\x00" * (-len(binary) % 4)

    parts = [struct.pack("<II", len(json_chunk), JSON_CHUNK), json_chunk]
    if binary:
        parts += [struct.pack("<II", len(binary), BIN_CHUNK), binary]
    body = b"".join(parts)
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


def normal_texture_images(document: dict) -> set[int]:
    """Image indices feeding a material's normal map."""
    return _slot_images(document, normal_only=True)


def data_texture_images(document: dict) -> set[int]:
    """Image indices feeding a slot the shader reads as numbers rather than colour."""
    return _slot_images(document, normal_only=False)


def _slot_images(document: dict, normal_only: bool) -> set[int]:
    textures = document.get("textures", [])
    found: set[int] = set()

    def note(slot: dict | None) -> None:
        if not slot or "index" not in slot:
            return
        texture = textures[slot["index"]]
        source = texture.get("source")
        if source is None:
            source = texture.get("extensions", {}).get(WEBP_EXTENSION, {}).get("source")
        if source is not None:
            found.add(source)

    for material in document.get("materials", []):
        if normal_only:
            note(material.get("normalTexture"))
            continue
        pbr = material.get("pbrMetallicRoughness", {})
        note(pbr.get("metallicRoughnessTexture"))
        for slot in DATA_SLOTS:
            note(material.get(slot))
    return found


def material_texture_indices(node: object) -> set[int]:
    """Every texture index a material mentions, at any depth (extensions included)."""
    found: set[int] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if key.endswith("Texture") and isinstance(value, dict) and "index" in value:
                found.add(value["index"])
            else:
                found |= material_texture_indices(value)
    elif isinstance(node, list):
        for item in node:
            found |= material_texture_indices(item)
    return found


def strip_surface_maps(document: dict, roughness: float = 0.65) -> None:
    """Make every material flat: no normal or metallic-roughness map, plain factors."""
    for material in document.get("materials", []):
        pbr = material.setdefault("pbrMetallicRoughness", {})
        pbr.pop("metallicRoughnessTexture", None)
        pbr["metallicFactor"] = 0.0
        pbr["roughnessFactor"] = roughness
        for slot in SURFACE_SLOTS:
            material.pop(slot, None)


def drop_views(document: dict, candidates: set[int]) -> set[int]:
    """Remove bufferViews from `candidates` and shift every remaining reference."""
    views = document.get("bufferViews", [])
    used = {accessor["bufferView"] for accessor in document.get("accessors", [])
            if "bufferView" in accessor}
    for accessor in document.get("accessors", []):
        sparse = accessor.get("sparse") or {}
        for part in ("indices", "values"):
            ref = sparse.get(part)
            if isinstance(ref, dict) and "bufferView" in ref:
                used.add(ref["bufferView"])
    used |= {image["bufferView"] for image in document.get("images", [])
             if "bufferView" in image}
    dropped = {index for index in candidates if index not in used}
    if not dropped:
        return set()
    after = {old: new for new, old in enumerate(i for i in range(len(views)) if i not in dropped)}
    document["bufferViews"] = [views[i] for i in range(len(views)) if i not in dropped]
    for accessor in document.get("accessors", []):
        if "bufferView" in accessor:
            accessor["bufferView"] = after[accessor["bufferView"]]
        sparse = accessor.get("sparse") or {}
        for part in ("indices", "values"):
            ref = sparse.get(part)
            if isinstance(ref, dict) and "bufferView" in ref:
                ref["bufferView"] = after[ref["bufferView"]]
    for image in document.get("images", []):
        if "bufferView" in image:
            image["bufferView"] = after[image["bufferView"]]
    return dropped


def prune_unused(document: dict) -> int:
    """Drop textures, images, samplers, and image bufferViews no material references."""
    materials = document.get("materials", [])
    used_textures = set().union(*(material_texture_indices(m) for m in materials)) if materials else set()
    textures = document.get("textures", [])
    kept = sorted(index for index in used_textures if 0 <= index < len(textures))
    if len(kept) != len(textures):
        after = {old: new for new, old in enumerate(kept)}
        document["textures"] = textures = [textures[i] for i in kept]

        def remap(node: object) -> None:
            if isinstance(node, dict):
                for key, value in node.items():
                    if key.endswith("Texture") and isinstance(value, dict) and value.get("index") in after:
                        value["index"] = after[value["index"]]
                    else:
                        remap(value)
            elif isinstance(node, list):
                for item in node:
                    remap(item)

        for material in materials:
            remap(material)

    images = document.get("images", [])
    used_images = set()
    for texture in textures:
        source = texture.get("source")
        if isinstance(source, int):
            used_images.add(source)
        for extension in texture.get("extensions", {}).values():
            if isinstance(extension, dict) and isinstance(extension.get("source"), int):
                used_images.add(extension["source"])
    kept_images = sorted(index for index in used_images if 0 <= index < len(images))
    dropped_count = len(images) - len(kept_images)
    if dropped_count:
        after_image = {old: new for new, old in enumerate(kept_images)}
        orphans = {images[i]["bufferView"] for i in range(len(images))
                   if i not in kept_images and "bufferView" in images[i]}
        document["images"] = images = [images[i] for i in kept_images]
        for texture in textures:
            if isinstance(texture.get("source"), int):
                texture["source"] = after_image[texture["source"]]
            for extension in texture.get("extensions", {}).values():
                if isinstance(extension, dict) and isinstance(extension.get("source"), int):
                    extension["source"] = after_image[extension["source"]]
        drop_views(document, orphans)

    samplers = document.get("samplers", [])
    used_samplers = sorted({texture["sampler"] for texture in textures
                            if isinstance(texture.get("sampler"), int)})
    if len(used_samplers) != len(samplers):
        after_sampler = {old: new for new, old in enumerate(used_samplers)}
        document["samplers"] = [samplers[i] for i in used_samplers]
        for texture in textures:
            if isinstance(texture.get("sampler"), int):
                texture["sampler"] = after_sampler[texture["sampler"]]
    return dropped_count


def has_visible_alpha(image) -> bool:
    """Whether any pixel is actually see-through, not just whether the image has an alpha channel."""
    if image.mode not in ("RGBA", "LA") and "transparency" not in image.info:
        return False
    return image.convert("RGBA").getchannel("A").getextrema()[0] < OPAQUE_ALPHA


def encode(image, fmt: str, quality: int, max_size: int | None) -> tuple[bytes, str]:
    """Re-encode one image, optionally capping its longest side."""
    from PIL import Image

    if max_size and max(image.size) > max_size:
        scale = max_size / max(image.size)
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(size, Image.LANCZOS)

    has_alpha = has_visible_alpha(image)
    if fmt == "jpeg" and has_alpha:
        fmt = "png"
    image = image.convert("RGBA" if (has_alpha and fmt != "jpeg") else "RGB")

    buffer = io.BytesIO()
    if fmt == "webp":
        image.save(buffer, "WEBP", quality=quality, method=6)
    elif fmt == "jpeg":
        image.save(buffer, "JPEG", quality=quality, subsampling=0)
    else:
        image.save(buffer, "PNG", optimize=True)
    return buffer.getvalue(), fmt


def declare_webp(document: dict, texture_index: int, image_index: int) -> None:
    """Point a texture at a WebP image via EXT_texture_webp in extensionsUsed."""
    used = document.setdefault("extensionsUsed", [])
    if WEBP_EXTENSION not in used:
        used.append(WEBP_EXTENSION)
    texture = document["textures"][texture_index]
    texture.setdefault("extensions", {})[WEBP_EXTENSION] = {"source": image_index}


def forget_webp(document: dict) -> None:
    """Point textures back to core `source` once no WebP images remain."""
    images = document.get("images", [])
    for texture in document.get("textures", []):
        extension = texture.get("extensions", {}).get(WEBP_EXTENSION)
        if extension is None or images[extension["source"]].get("mimeType") == MIME["webp"]:
            continue
        texture["source"] = extension["source"]
        del texture["extensions"][WEBP_EXTENSION]
        if not texture["extensions"]:
            del texture["extensions"]
    if any(WEBP_EXTENSION in t.get("extensions", {}) for t in document.get("textures", [])):
        return
    for key in ("extensionsUsed", "extensionsRequired"):
        if key in document:
            document[key] = [name for name in document[key] if name != WEBP_EXTENSION]
            if not document[key]:
                del document[key]


def compress(
    data: bytes,
    fmt: str = "jpeg",
    quality: int = 90,
    map_quality: int = 90,
    max_size: int | None | _DefaultSize = _DEFAULT_SIZE,
    map_size: int | None = 1024,
    normal_size: int | None | _DefaultSize = _DEFAULT_SIZE,
    drop_surface_maps: bool = False,
    roughness: float = 0.65,
    webp_only: bool = False,
    target_size: int | None = None,
) -> tuple[bytes, list[dict]]:
    """Re-encode every embedded image. Returns ``(glb_bytes, per_image_report)``."""
    from PIL import Image

    if fmt not in MIME:
        raise ValueError(f"unsupported format {fmt!r} (expected one of {sorted(MIME)})")

    resolved_max = resolve_size_cap(max_size, target_size, DEFAULT_MAX_SIZE)
    resolved_normal = resolve_size_cap(normal_size, target_size, DEFAULT_NORMAL_SIZE)

    document, binary = parse_glb(data)
    if not document.get("images") or not document.get("bufferViews"):
        return data, []

    dropped = 0
    if drop_surface_maps:
        strip_surface_maps(document, roughness)
        dropped = prune_unused(document)

    images = document.get("images", [])
    views = document.get("bufferViews", [])

    data_images = data_texture_images(document)
    normal_images = normal_texture_images(document)

    replacements: dict[int, bytes] = {}
    report: list[dict] = []
    for index, image in enumerate(images):
        view_index = image.get("bufferView")
        if view_index is None:
            continue
        if webp_only and image.get("mimeType") != MIME["webp"]:
            continue
        view = views[view_index]
        start = view.get("byteOffset", 0)
        blob = binary[start : start + view["byteLength"]]
        is_data = index in data_images
        with Image.open(io.BytesIO(blob)) as opened:
            opened.load()
            before_size = opened.size
            encoded, used = encode(
                opened,
                fmt,
                map_quality if is_data else quality,
                resolved_normal if index in normal_images else map_size if is_data else resolved_max,
            )
        leaves_webp = fmt != "webp" and image.get("mimeType") == MIME["webp"]
        if len(encoded) >= len(blob) and not leaves_webp:
            report.append({
                "image": index, "kind": "data" if is_data else "colour",
                "before": len(blob), "after": len(blob), "skipped": True,
            })
            continue
        replacements[view_index] = encoded
        image["mimeType"] = MIME[used]
        report.append({
            "image": index, "kind": "data" if is_data else "colour",
            "resolution": list(before_size), "before": len(blob), "after": len(encoded),
            "skipped": False,
        })

    if not replacements and not dropped:
        if fmt != "webp":
            before = json.dumps(document, sort_keys=True)
            forget_webp(document)
            if json.dumps(document, sort_keys=True) != before:
                return build_glb(document, binary), report
        return data, report

    rebuilt = bytearray()
    for view_index, view in enumerate(views):
        payload = replacements.get(view_index)
        if payload is None:
            start = view.get("byteOffset", 0)
            payload = binary[start : start + view["byteLength"]]
        rebuilt += b"\x00" * (-len(rebuilt) % 4)
        view["byteOffset"] = len(rebuilt)
        view["byteLength"] = len(payload)
        rebuilt += payload

    document["buffers"] = [{"byteLength": len(rebuilt)}]

    if fmt == "webp":
        for texture_index, texture in enumerate(document.get("textures", [])):
            source = texture.get("source")
            if source is not None and images[source].get("mimeType") == MIME["webp"]:
                declare_webp(document, texture_index, source)
    else:
        forget_webp(document)

    return build_glb(document, bytes(rebuilt)), report


def compress_glb(
    src: Path | str,
    out: Path | str,
    *,
    fmt: str = "jpeg",
    quality: int = 90,
    map_quality: int = 90,
    max_size: int | None | _DefaultSize = _DEFAULT_SIZE,
    map_size: int | None = 1024,
    normal_size: int | None | _DefaultSize = _DEFAULT_SIZE,
    drop_surface_maps: bool = False,
    roughness: float = 0.65,
    webp_only: bool = False,
    target_size: int | None = None,
) -> dict[str, Any]:
    """Compress embedded textures of ``src`` and write ``out`` atomically."""
    src_path = Path(src)
    out_path = Path(out)
    data = src_path.read_bytes()
    compressed, report = compress(
        data,
        fmt=fmt,
        quality=quality,
        map_quality=map_quality,
        max_size=max_size,
        map_size=map_size,
        normal_size=normal_size,
        drop_surface_maps=drop_surface_maps,
        roughness=roughness,
        webp_only=webp_only,
        target_size=target_size,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_bytes(compressed)
    tmp.replace(out_path)
    return {
        "source": str(src_path),
        "output": str(out_path),
        "format": fmt,
        "before_bytes": len(data),
        "after_bytes": len(compressed),
        "ratio": round(len(compressed) / max(len(data), 1), 4),
        "images": report,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("asset", type=Path, help="GLB to read")
    parser.add_argument("output", type=Path, help="GLB to write")
    parser.add_argument("--format", choices=sorted(MIME), default="jpeg")
    parser.add_argument("--quality", type=int, default=90)
    parser.add_argument("--map-quality", type=int, default=90)
    parser.add_argument("--max-size", type=int, default=None)
    parser.add_argument("--map-size", type=int, default=1024)
    parser.add_argument("--normal-size", type=int, default=None)
    parser.add_argument("--target-size", type=int, default=None)
    parser.add_argument("--drop-surface-maps", action="store_true")
    parser.add_argument("--roughness", type=float, default=0.65)
    parser.add_argument("--webp-only", action="store_true")
    args = parser.parse_args()

    res = compress_glb(
        args.asset,
        args.output,
        fmt=args.format,
        quality=args.quality,
        map_quality=args.map_quality,
        max_size=_DEFAULT_SIZE if args.max_size is None else (args.max_size or None),
        map_size=args.map_size or None,
        normal_size=_DEFAULT_SIZE if args.normal_size is None else (args.normal_size or None),
        drop_surface_maps=args.drop_surface_maps,
        roughness=args.roughness,
        webp_only=args.webp_only,
        target_size=args.target_size,
    )
    print(
        f"{args.asset.name}: {res['before_bytes'] / 1048576:.1f} MB -> "
        f"{res['after_bytes'] / 1048576:.1f} MB ({100 * res['ratio']:.0f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
