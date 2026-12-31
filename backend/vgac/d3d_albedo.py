"""Direct3D-V3 base colour: the clean-up's optional albedo pass (prep param `d3d_albedo`, off by default).

What it does: Direct3D-V3 1.1's albedo model (MIT; INT8 weights from visualbruno/Direct3D-V3-1.1-int8), conditioned on the
front cut-out through Meta's DINOv3 ViT-H/16+ encoder, colours the finished game mesh's surface and bakes the result into
a new base colour picture on the mesh's own UV layout, so the metallic, roughness, normal and AO maps still fit. It runs in
VGAC's own ComfyUI node (comfy-nodes/vgac-nodes/d3d_albedo_node.py, vendored from visualbruno/ComfyUI-Direct3D-V3 and
changed to need no nvdiffrast, flash-attn or compiled extension) on a card the job queue holds for it.

When: after the clean-up's colour passes and the light evening, before the late shrink, the eye fold and the glow map.
The colour it replaces is kept as base_color_before_albedo. Trials (2026-12-31): better than the clean-up's own colour on
a knight and a vehicle, worse on a furry creature's back, so it is offered for humanoids and vehicles only.

Weights: VGAC's own git-ignored folder local/models/d3d-albedo (WEIGHTS_REL), an extra download (extras.d3d_albedo_row).
The encoder is the one Ultra Detail uses (ultra_detail.weights_dir() / DINO_DIR), gated on Hugging Face under the DINOv3
License (commercial use allowed, military uses not): the person accepts it there and places the files themselves.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any

from . import downloader, ultra_detail
from .graphs.d3d_albedo import NODE_CLASS, REPORT_NODE, d3d_albedo_graph
from .guidance import d3d_albedo_skipped

log = logging.getLogger("vgac.d3d_albedo")

WEIGHTS_REL = Path("local") / "models" / "d3d-albedo"
WEIGHTS_ENV = "VGAC_D3D_ALBEDO_WEIGHTS"
SEED = 2026
CARD_KIND = "mesh.d3d_albedo"
LABEL = "Direct3D-V3 base colour"
SIZES = (1024, 2048, 4096)  # the node's texture sizes; the picture is made at the largest not above the current one
MODEL_IDS = ("d3d_albedo", "ultra_detail_dino")  # models.yaml

REPO = "visualbruno/Direct3D-V3-1.1-int8"
REVISION = "c0a2b66f8e7427480542ecc03d4248e32fd5755a"  # read from the Hugging Face API 2026-12-30
PAGE = "https://huggingface.co/" + REPO
LICENCE = "MIT (Direct3D-V3 1.1 albedo model; INT8 weights by visualbruno)"
# Every file with its pinned size and SHA-256 (the model's hash equals the LFS hash Hugging Face publishes at REVISION).
FILES: dict[str, tuple[int, str]] = {
    "LICENSE": (1081, "8b825e286e604a8629157e2fdf05b40c304cba6dc3b69d3f95fbf104ee4c6df1"),
    "texture_transformers_1024/config.json": (512, "8464bf30da27829bc1ac8d19537957fbb2fbf8416522219e98ffb11d47c64634"),
    "texture_transformers_1024/model.safetensors": (1771764932, "4fd805ea2515739baf5a28731e1faaf8c3159fd03e9863dbdf11dae45b509854"),
}


def weights_dir() -> Path:
    env = os.environ.get(WEIGHTS_ENV)
    return Path(env) if env else downloader.project_dir() / WEIGHTS_REL


def url(rel: str) -> str:
    return f"https://huggingface.co/{REPO}/resolve/{REVISION}/{rel}"


def missing(root: Path | None = None) -> list[str]:
    root = root or weights_dir()
    out = []
    for rel, (size, _sha) in FILES.items():
        p = root / rel
        try:
            ok = p.is_file() and p.stat().st_size == size
        except OSError:
            ok = False
        if not ok:
            out.append(rel)
    return out


def encoder_dir() -> Path:
    return ultra_detail.weights_dir() / ultra_detail.DINO_DIR


def available() -> bool:
    """The albedo model and the DINOv3 encoder are in place (sizes checked; hashes were checked when fetched)."""
    return not missing() and ultra_detail.dino_variant() is not None


def texture_size_for(current: int) -> int:
    fits = [s for s in SIZES if s <= int(current or 0)]
    return max(fits) if fits else SIZES[0]


def skip(sc: Any, reason: str, **more: Any) -> None:
    sc.set_metrics(d3d_albedo={"ran": False, "reason": reason, "message": d3d_albedo_skipped(reason), **more})


def checks(metrics: dict[str, Any] | None) -> list[dict[str, Any]]:
    """d3d_albedo: a note (quality.NOTE_CHECKS) when the pass was asked for and did not run; nothing otherwise."""
    from . import quality

    row = (metrics or {}).get("d3d_albedo") or {}
    if row.get("ran") is not False:
        return []
    return [quality.check("d3d_albedo", False, row.get("reason") or "skipped", None,
                          vars={"why": row.get("message") or d3d_albedo_skipped("other")})]


def report_of(entry: dict[str, Any]) -> dict[str, Any]:
    out = ((entry or {}).get("outputs") or {}).get(REPORT_NODE) or {}
    texts = out.get("report") or []
    try:
        return json.loads(texts[0]) if texts else {}
    except (TypeError, ValueError):
        return {}


async def bake_for_prep(sc: Any, glb: Path, base_color: Path | None, *, flat_look: bool) -> Path | None:
    """The new base colour PNG for the finished model, or None (skipped, with metrics.d3d_albedo saying why). Never fails
    the clean-up: a failed run is recorded and the clean-up goes on with the colour it had."""
    from .jobs import JobCancelled

    if base_color is None:
        skip(sc, "no_base_colour")
        return None
    if flat_look:
        skip(sc, "flat_look")
        return None
    if not available():
        skip(sc, "not_installed")
        return None
    picture = ultra_detail.front_picture(sc)
    if picture is None or not ultra_detail.has_alpha(picture):
        skip(sc, "no_picture")
        return None
    from PIL import Image

    try:
        with Image.open(base_color) as im:
            size = texture_size_for(max(im.size))
    except OSError as e:
        skip(sc, "failed", error=str(e)[:300])
        return None
    card, lease, why = await ultra_detail.hold_card(sc, kind=CARD_KIND, label=LABEL)
    if card is None:
        skip(sc, "no_card", detail=why)
        return None
    out = Path(sc.dir) / "d3d_albedo" / "base_color.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        client = sc.client(card)
        if not await ultra_detail.node_on(client, NODE_CLASS):
            skip(sc, "no_node", card=card, node=NODE_CLASS)
            return None
        for mid in MODEL_IDS:
            sc.use_model(mid)
        graph = d3d_albedo_graph(glb, picture, weights_dir(), encoder_dir(), out, texture_size=size, seed=SEED)
        entry = await sc.comfy(graph, instance=card, message=LABEL, base=0.9, span=0.04)
    except (JobCancelled, asyncio.CancelledError):
        if lease is not None:
            await lease.end(interrupt=True)
            lease = None
        raise
    except Exception as e:  # noqa: BLE001  (an optional pass never fails the clean-up)
        log.warning("Direct3D-V3 base colour failed on %s: %s", card, e)
        skip(sc, "failed", card=card, error=str(e)[:300])
        return None
    finally:
        if lease is not None:
            await lease.end()
    if not out.is_file():
        skip(sc, "no_output", card=card)
        return None
    rep = report_of(entry)
    sc.set_metrics(d3d_albedo={"ran": True, "card": card, "seed": SEED, "picture": picture.name, "texture_size": size,
                               **{k: rep[k] for k in ("seconds", "peak_vram_gb", "faces", "voxels", "overlap_texels", "steps")
                                  if k in rep}})
    return out


HAIR_EDGE = 2  # texels past the hair's own, so the seam between the two colours does not show a sliver


def keep_hair(glb: Path, before: Path, new: Path, layout: Path) -> int:
    """Put the colour `before` back on the hair's texels of `new` (in place), when the hair has its own material: the
    hand-off moves the hair to that material with hair_base_color, made from the colour before this pass, so the body's
    copy must agree with it. -> texels put back (0 when no hair triangle is found in the model)."""
    import numpy as np
    from PIL import Image, ImageFilter

    from . import face, hair, hairmat

    mesh = face.load_mesh(glb)
    if mesh is None:
        return 0
    rows = hairmat._layout_index(mesh, np.arange(len(mesh["faces"])), hairmat.read_layout(layout))
    hair_tris = rows >= 0
    if not hair_tris.any():
        return 0
    with Image.open(new) as im:
        out = np.asarray(im.convert("RGB")).copy()
    T = out.shape[0]
    with Image.open(before) as im:
        old = np.asarray(im.convert("RGB").resize((out.shape[1], T), Image.LANCZOS))
    mask = hair.tri_mask(mesh, hair_tris, T)
    if HAIR_EDGE:
        grown = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * HAIR_EDGE + 1))
        mask = np.asarray(grown) > 0
    out[mask] = old[mask]
    tmp = new.with_name(new.stem + ".part.png")
    Image.fromarray(out, "RGB").save(tmp)
    os.replace(tmp, new)
    return int(mask.sum())
