"""Ultra Detail: the clean-up's optional dense-sculpt pass (prep param `ultra_detail`, off by default).

What it does: the refine stage of Direct3D-V3 1.1 (MIT), conditioned on the front picture through Meta's DINOv3
ViT-H/16+ encoder, turns the mesh step's model into a dense sculpt. The work runs in VGAC's own ComfyUI node
(comfy-nodes/vgac-nodes/ultra_detail_node.py, VGACUltraDetailRefine; ported from AssetFurnace, Apache-2.0) as an
ordinary prompt on a card the job queue holds for it (jobs.JobQueue.wait_for_card), so it never runs beside a 3D build.

How the result is used: the sculpt has no texture layout, so it never replaces the game mesh. Prep keeps building the
game mesh from the mesh step's model as before, and the sculpt is only the source of the normal-map bake
(blender/prep.py --detail-source, blender/rebake.py normal_source): the colours, metallic, roughness and AO still come
from the mesh step's own maps, and the normal map is baked from the sculpt onto the final low-poly mesh, the same
high-to-low bake AssetFurnace's highdetail_bake does. A look whose recipe ships no normal map gains nothing, so the pass
is skipped there with a note, as it is when the weights or the node are missing or no card frees up.

Weights: VGAC's own git-ignored folder local/models/ultra-detail (WEIGHTS_REL), offered as an extra download
(extras.ultra_detail_row). The refine weights (mlx-1024, mlx-512) are the safetensors of dgrauet/direct3d-v3-1.1-mlx,
a conversion of wushuang98/Direct3D-V3-1.1 (MIT). The encoder is facebook/dinov3-vith16plus-pretrain-lvd1689m, gated
on Hugging Face under the DINOv3 License: the person accepts it there and places the files themselves.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any

from . import cardmem, downloader
from .guidance import ultra_detail_skipped
from .graphs.ultra_detail import NODE_CLASS, REPORT_NODE, ultra_detail_graph

log = logging.getLogger("vgac.ultra_detail")

WEIGHTS_REL = Path("local") / "models" / "ultra-detail"
WEIGHTS_ENV = "VGAC_ULTRA_DETAIL_WEIGHTS"  # another folder holding the same files (tests, a second drive)
MODE = "best"  # AssetFurnace's default: the 1024 grid, 15 steps, guidance 4.0, window 32 (the node uses its own table)
SEED = 2026  # AssetFurnace's default seed: a redo of the same model gives the same sculpt
# A 1024 sculpt can run to several million faces; the bake source is thinned to this many so the Blender bake and the
# GLB stay manageable. The normal detail survives far below it (AssetFurnace bakes a 2K map onto a 40k mesh).
TARGET_FACES = 2_000_000
CARD_KIND = "mesh.ultra_detail"  # the queue lends only cards allowed to build 3D models (the mesh capability)
# The memory a card must have to run the sculpt, in GB (the engine reports bytes; cardmem divides by 1024**3). Measured peaks
# on the 10 GB card (RTX 3080, reads as 9.9995 in this unit): 5.7 GB (knight), 5.8 GB (drone), 9.0 GB (a furry quadruped).
# The line keeps both the 12 GB and the 10 GB card; the node frees ComfyUI's own models before it loads.
MIN_CARD_GB = 9.5
MODEL_IDS = ("ultra_detail_d3d", "ultra_detail_dino")  # models.yaml

D3D_REPO = "dgrauet/direct3d-v3-1.1-mlx"
D3D_REVISION = "ebc2e6e4f0b3418ebfa12529dc81f7bcc4f97145"  # read from the Hugging Face API 2026-12-26
D3D_PAGE = "https://huggingface.co/wushuang98/Direct3D-V3-1.1"
D3D_LICENCE = "MIT (wushuang98/Direct3D-V3-1.1; MLX-layout weights by dgrauet/direct3d-v3-1.1-mlx)"
DINO_REPO = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
DINO_PAGE = "https://huggingface.co/" + DINO_REPO
DINO_LICENCE = "DINOv3 License (Meta). Gated on Hugging Face: accept it there first."
DINO_LICENCE_PAGE = DINO_PAGE + "/blob/main/LICENSE.md"

# Every file, with its pinned size and SHA-256 (measured on the copy in local/models/ultra-detail, 2026-12-26). The
# Direct3D-V3 pins equal the LFS hashes Hugging Face publishes for D3D_REPO at D3D_REVISION. `need`: the mode that reads
# it ("both" for the encoder).
D3D_FILES: dict[str, tuple[int, str, str]] = {
    "mlx-1024/LICENSE": (1081, "8b825e286e604a8629157e2fdf05b40c304cba6dc3b69d3f95fbf104ee4c6df1", "best"),
    "mlx-1024/README.md": (1354, "e22559d0320a52bf40694e71e30572152ef4154a2211b84fb65974c215de60fc", "best"),
    "mlx-1024/config.json": (2556, "4cf4b6ea3c6c5d6be83e38bbfb73a7e3c1e5e8ac62786efb416e59205feedc4f", "best"),
    "mlx-1024/model_index.json": (308, "975dd6093a854b269ba3e74edb4040a864a9aceb92b94a4e8d66c3d71967bfe1", "best"),
    "mlx-1024/shape_transformers_1024.safetensors": (3041912200, "e1b035b2207bf5cd11ab9d172f34c06d0ba568650dc08271146c384ba16653f6", "best"),
    "mlx-1024/shape_transformers_1024_config.json": (562, "613d7eb22086b8e9bfbb62b514deb823c4e586595265c87d5fd498583cb05f66", "best"),
    "mlx-1024/split_model.json": (1110, "5386b2393d9f21de452abe2ba4dbcd84864fcd13ed07f2a4fb1fc4d6cade3218", "best"),
    "mlx-512/LICENSE": (1081, "8b825e286e604a8629157e2fdf05b40c304cba6dc3b69d3f95fbf104ee4c6df1", "fast"),
    "mlx-512/README.md": (1354, "e22559d0320a52bf40694e71e30572152ef4154a2211b84fb65974c215de60fc", "fast"),
    "mlx-512/config.json": (2556, "4cf4b6ea3c6c5d6be83e38bbfb73a7e3c1e5e8ac62786efb416e59205feedc4f", "fast"),
    "mlx-512/model_index.json": (308, "975dd6093a854b269ba3e74edb4040a864a9aceb92b94a4e8d66c3d71967bfe1", "fast"),
    "mlx-512/shape_transformers_512.safetensors": (3041911504, "e465b5c5c3db4d55782610c2033f14bb6a0bde61cae9791ca4ed2407c65cab05", "fast"),
    "mlx-512/shape_transformers_512_config.json": (560, "9f74e2d624c1e00c5ca7f34fdc2679aaabaedf8d13a7769f9ff728d8e34f00f0", "fast"),
    "mlx-512/split_model.json": (1110, "5386b2393d9f21de452abe2ba4dbcd84864fcd13ed07f2a4fb1fc4d6cade3218", "fast"),
}
# The encoder. Two copies are accepted, file for file:
# - "bf16": the copy AssetFurnace's install left (bfloat16 weights, 1.68 GB), pinned by size and SHA-256 as measured;
# - "official": the files of DINO_REPO as Hugging Face lists them (FP32, 3.36 GB). The repo is gated, so Hugging Face
#   shows their sizes but not their hashes to a visitor who has not accepted the licence: pinned by size only.
DINO_DIR = "dinov3-vith16plus"
DINO_VARIANTS: dict[str, dict[str, tuple[int, str]]] = {
    "bf16": {
        "LICENSE.md": (7503, "25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e"),
        "config.json": (646, "16f250bc0144c73b5cb9004080628524bd2a12cd51991e1581ba084e5ee9d1b5"),
        "model.safetensors": (1681247696, "a29ef35101a16966972a0d50732a6f3a608ff7cfffb2afa9bbe9007cb842cc53"),
        "preprocessor_config.json": (349, "f9e6c96ab127e59b29f858e9ee61ea00f0f78e7fcc4cc778f2386ba51e535e00"),
    },
    "official": {
        "LICENSE.md": (7503, ""),
        "config.json": (744, ""),
        "model.safetensors": (3362432800, ""),
        "preprocessor_config.json": (585, ""),
    },
}


def weights_dir() -> Path:
    env = os.environ.get(WEIGHTS_ENV)
    return Path(env) if env else downloader.project_dir() / WEIGHTS_REL


def d3d_url(rel: str) -> str:
    return f"https://huggingface.co/{D3D_REPO}/resolve/{D3D_REVISION}/{rel.split('/', 1)[1]}"


def _sized(path: Path, size: int) -> bool:
    try:
        return path.is_file() and path.stat().st_size == size
    except OSError:
        return False


def missing_d3d(mode: str = MODE, root: Path | None = None) -> list[str]:
    """The refine files `mode` reads that are absent or the wrong size (relative paths)."""
    root = root or weights_dir()
    return [rel for rel, (size, _sha, need) in D3D_FILES.items() if need == mode and not _sized(root / rel, size)]


def dino_variant(root: Path | None = None) -> str | None:
    """Which encoder copy is in place ("bf16" or "official"), or None when neither is there whole."""
    folder = (root or weights_dir()) / DINO_DIR
    for name, files in DINO_VARIANTS.items():
        if all(_sized(folder / f, size) for f, (size, _sha) in files.items()):
            return name
    return None


def available(mode: str = MODE) -> bool:
    """The weights `mode` needs are in place (sizes checked; the hashes were checked when the files were fetched or
    copied). The node's presence on a card is asked when the pass runs (node_on), since the engines may be off."""
    return not missing_d3d(mode) and dino_variant() is not None


async def node_on(client: Any, node: str = NODE_CLASS) -> bool:
    """Whether the card's ComfyUI has loaded `node` (VGACUltraDetailRefine by default; False when it does not answer)."""
    try:
        return bool(await client.object_info(node))
    except Exception:  # noqa: BLE001  (an engine that cannot be asked is treated as lacking the node)
        return False


def mesh_cards(sc: Any) -> list[str]:
    """The cards that can build 3D models, the mesh step's own card first."""
    from .jobs import capabilities

    settings = sc.settings
    first = (getattr(settings, "stage_instances", None) or {}).get("mesh")
    names = [n for n in (getattr(settings, "instances", None) or {}) if "mesh" in capabilities(n, settings)]
    if first in names:
        names = [first] + [n for n in names if n != first]
    return names


async def _big_enough(sc: Any, card: str) -> bool:
    """The card answers and its recorded memory (the engine's own VRAM total) is at least MIN_CARD_GB."""
    try:
        summary = await sc.client(card).vram_summary()
    except Exception:  # noqa: BLE001  (no client for the card, or no answer)
        return False
    total = cardmem.engine_total_gb(summary)
    return bool((summary or {}).get("reachable")) and total is not None and total >= MIN_CARD_GB


async def hold_card(sc: Any, kind: str = CARD_KIND, label: str = "Ultra Detail") -> tuple[str | None, Any, str]:
    """(the card to run on, the queue's lease on it, "") or (None, None, why not). Only a card with at least MIN_CARD_GB
    of memory is used (an 8 GB card is never offered the pass). The clean-up runs on the host, so it waits for one of
    those cards to be free and holds it for the whole pass (jobs.JobQueue.wait_for_card): nothing else starts there
    meanwhile, so the sculpt never meets a 3D build on the card. A wait that runs out skips the pass rather than running
    beside other work. A step without a queue (tests) runs on the first card that qualifies."""
    cards = [c for c in mesh_cards(sc) if await _big_enough(sc, c)]
    if not cards:
        return None, None, f"no graphics card with {MIN_CARD_GB:g} GB or more that builds 3D models answers"
    wait = getattr(getattr(sc, "ctx", None), "wait_card", None)
    if wait is None:
        return cards[0], None, ""

    def tick(seconds: float) -> None:
        sc.ctx.progress(None, f"{label}: waiting for a free graphics card, {int(seconds)} s")
        sc.ctx.check_cancelled()

    lease, why = await wait(kind=kind, cards=cards, step=label.lower(), on_tick=tick)
    if lease is None:
        return None, None, why or "every card it may use stayed busy"
    return lease.instance, lease, ""


def front_picture(sc: Any) -> Path | None:
    """The cut-out (RGBA) of the picture the mesh was built from, else the concept's cut-out. The mesh step's `input` is
    often the picture on black; its cut-out `input_image.png` sits beside it. An opaque picture is the last resort."""
    picture = sc.lineage_file("input", ("mesh",))
    cutout = sc.lineage_file("cutout", ("concept",))
    if picture is not None:
        if has_alpha(picture):
            return picture
        beside = picture.with_name("input_image.png")
        if beside.is_file() and has_alpha(beside):
            return beside
    return cutout or picture


def has_alpha(path: Path) -> bool:
    from PIL import Image

    try:
        with Image.open(path) as im:
            return "A" in im.getbands() and im.getchannel("A").getextrema()[0] < 255
    except OSError:
        return False


def report_of(entry: dict[str, Any]) -> dict[str, Any]:
    """The node's report from a finished prompt's history entry ({} when it has none)."""
    out = ((entry or {}).get("outputs") or {}).get(REPORT_NODE) or {}
    texts = out.get("report") or []
    try:
        return json.loads(texts[0]) if texts else {}
    except (TypeError, ValueError):
        return {}


def checks(metrics: dict[str, Any] | None) -> list[dict[str, Any]]:
    """ultra_detail: a note (quality.NOTE_CHECKS) when the pass was asked for and did not run, with the plain sentence the
    person reads; nothing otherwise, so a run or a look that never asked for it adds no check."""
    from . import quality

    row = (metrics or {}).get("ultra_detail") or {}
    if row.get("ran") is not False:
        return []
    return [quality.check("ultra_detail", False, row.get("reason") or "skipped", None,
                          vars={"why": row.get("message") or ultra_detail_skipped("other")})]


def skip(sc: Any, reason: str, **more: Any) -> None:
    """Record that the pass did not run: `reason` is the code, `message` the plain sentence the person reads."""
    sc.set_metrics(ultra_detail={"ran": False, "reason": reason, "message": ultra_detail_skipped(reason), **more})


async def refine_for_prep(sc: Any, src: Path, *, ships_normal: bool, has_maps: bool) -> Path | None:
    """Run the pass for the clean-up: the sculpt GLB to bake the normal map from, or None (skipped, with
    metrics.ultra_detail saying why). Never fails the clean-up: a failed run is recorded and the clean-up goes on."""
    from .jobs import JobCancelled

    if not ships_normal:
        skip(sc, "no_normal_map")
        return None
    if not has_maps:
        skip(sc, "no_maps")
        return None
    if not available():
        skip(sc, "not_installed")
        return None
    picture = front_picture(sc)
    if picture is None:
        skip(sc, "no_picture")
        return None
    card, lease, why = await hold_card(sc)
    if card is None:
        skip(sc, "no_card", detail=why)
        return None
    out = Path(sc.dir) / "ultra_detail.glb"
    try:
        client = sc.client(card)
        if not await node_on(client):
            skip(sc, "no_node", card=card, node=NODE_CLASS)
            return None
        for mid in MODEL_IDS:
            sc.use_model(mid)
        graph = ultra_detail_graph(src, picture, weights_dir(), out, mode=MODE, seed=SEED, target_faces=TARGET_FACES)
        entry = await sc.comfy(graph, instance=card, message="Ultra Detail sculpt", base=0.02, span=0.06)
    except (JobCancelled, asyncio.CancelledError):
        if lease is not None:
            await lease.end(interrupt=True)
            lease = None
        raise
    except Exception as e:  # noqa: BLE001  (an optional pass never fails the clean-up)
        log.warning("Ultra Detail failed on %s: %s", card, e)
        skip(sc, "failed", card=card, error=str(e)[:300])
        return None
    finally:
        if lease is not None:
            await lease.end()
    if not out.is_file():
        skip(sc, "no_output", card=card)
        return None
    rep = report_of(entry)
    sc.set_metrics(ultra_detail={"ran": True, "card": card, "mode": MODE, "seed": SEED, "picture": picture.name,
                                 "encoder": dino_variant(), **{k: rep[k] for k in ("faces", "vertices", "seconds", "peak_vram_gb",
                                                                                  "steps", "cfg", "resolution") if k in rep}})
    return out
