"""Describe a change to a marked area of the 3D model (Touch up).

The person marks an area on the model and types a change. The job:

1. draws the model from the direction they were looking, framed round the mark (srcproject.Raster, orthographic). A mark
   seen at a slant, such as a seat looked at from low down, has the camera tipped toward it first;
2. has the picture editor (Qwen-Image-Edit, the model Refine uses) make the change, and keeps it only inside the mark
   (imaging.apply_mask);
3. projects the edited picture back onto the marked texels the camera sees well (srcproject.project_view: depth test,
   angle cut-off, depth edges);
4. saves through the Touch up paint save (paintsave.paint), so glow, shine and metal behave as after painting.

Raised detail is optional and off unless asked: the fine light and dark of the edited picture is read as a height and
added to the normal map of the marked texels only.

The mark is a picture the size of the colour picture, in glTF row order, white where marked.
"""

from __future__ import annotations

import asyncio
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import face, glbparts, imaging, library, paintsave, srcproject
from .graphs.qwen_edit import edit_graph

MASK_INPUT = "describe_mask_input.png"
REQUEST_INPUT = "describe_request.json"
MAX_INSTRUCTION = 500

PICTURE_SIZE = 1024  # the side of the picture the editor gets
RENDER_SIZE = 2048  # the side the model is drawn and projected at
FRAME_PAD = 1.5  # the frame round the marked area, as a share of its size
FRAME_MIN = 0.12  # the smallest frame, as a share of the model's size: the editor needs something to recognise
MASK_GROW_PX = 6  # how far past the mark (editor picture pixels) the edit is kept before the soft edge
MASK_SOFT_PX = 3.0
EDGE_SOFT_TEXELS = 2.0  # the soft border inside the marked texels
# project_view's weight (angle to the surface, depth, depth edges) turned into how much of the edit a texel takes:
# nothing under SEEN_LO, all of it from SEEN_HI (about 45 degrees off square).
SEEN_LO, SEEN_HI = 0.03, 0.30
TONE_MAX = 0.15  # the largest overall colour shift of the edited picture that is taken out
TILT_MAX = 85.0  # a camera straight above or below has no right-hand direction
FACE_MAX_DEG = 35.0  # a mark seen further off square than this has the camera tipped toward it
RELIEF_SLOPE = 0.45  # the slope the strongest detail gets (about 24 degrees)
RELIEF_BLUR_PX = 5.0  # detail finer than this (render pixels) is read as height
KEEP_WORDS = ("Keep the same shape, outline, size, position and camera view, and keep everything else in the picture "
              "unchanged.")

NOT_SEEN = ("None of the marked area is seen well from this view. Turn the model so the area faces you, then mark it "
            "again.")
NOTHING_MARKED = "Nothing is marked. Mark the part of the model to change."


def check_request(instruction: str, view: list[float]) -> tuple[str, list[float]]:
    """The cleaned instruction and the unit view direction. Raises ValueError with a plain reason."""
    text = (instruction or "").strip()
    if not text:
        raise ValueError("Type the change you want.")
    if len(text) > MAX_INSTRUCTION:
        raise ValueError("The change is too long. Keep it to a few sentences.")
    if len(view) != 3 or not all(math.isfinite(x) for x in view):
        raise ValueError("The view direction was not received.")
    length = math.sqrt(sum(x * x for x in view))
    if length < 1e-6:
        raise ValueError("The view direction was not received.")
    return text, [x / length for x in view]


def read_mask(raw: bytes, size: tuple[int, int]) -> np.ndarray:
    """The marked texels (bool, rows as the picture), checked against the colour picture's size."""
    with Image.open(io.BytesIO(raw)) as im:
        if im.size != size:
            raise ValueError("The marked area does not match the model's picture.")
        mask = np.asarray(im.convert("L")) > 127
    if not mask.any():
        raise ValueError(NOTHING_MARKED)
    return mask


def write_inputs(folder: Path, mask_png: bytes, instruction: str, view: list[float], relief: bool,
                 seed: int | None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / MASK_INPUT).write_bytes(mask_png)
    (folder / REQUEST_INPUT).write_text(json.dumps({"instruction": instruction, "view": view, "relief": bool(relief),
                                                    "seed": seed}), encoding="utf-8")


def square_on(normals: np.ndarray, back: np.ndarray) -> np.ndarray:
    """`back` (unit, from the surface to the eye), turned toward the marked surface's average facing until it is at most
    FACE_MAX_DEG off it. Unchanged when the surface is already seen that squarely, or has no one facing."""
    mean = normals.mean(axis=0)
    length = float(np.linalg.norm(mean))
    if length < 0.5:  # a mark that wraps round something
        return back
    mean = mean / length
    angle = math.acos(float(np.clip(back @ mean, -1.0, 1.0)))
    limit = math.radians(FACE_MAX_DEG)
    if angle <= limit:
        return back
    across = back - mean * float(back @ mean)
    across /= max(float(np.linalg.norm(across)), 1e-9)
    return mean * math.cos(limit) + across * math.sin(limit)


def camera_for(mesh: dict[str, np.ndarray], atlas: srcproject.Atlas, marked: np.ndarray,
               view: list[float]) -> face.Camera:
    """An orthographic camera framed round the marked texels that face the person. It looks along `view` (from the eye
    into the scene), tipped toward the marked surface when that was seen at a slant. `marked` indexes atlas.idx."""
    back = -np.asarray(view, dtype=np.float64)
    seen = marked & (atlas.nrm @ back > 0.2)
    if not seen.any():
        raise ValueError(NOT_SEEN)
    back = square_on(atlas.nrm[seen], back)
    tilt = float(np.clip(math.degrees(math.asin(float(np.clip(back[1], -1.0, 1.0)))), -TILT_MAX, TILT_MAX))
    yaw = math.degrees(math.atan2(back[0], back[2]))
    centre, model_size = srcproject.model_frame(mesh)
    probe = face.Camera(target=centre, yaw_deg=yaw, scale=model_size, size=RENDER_SIZE, tilt_deg=tilt)
    right, up, fwd = probe.basis
    facing = marked & (-(atlas.nrm @ fwd) > 0.2)
    if not facing.any():
        raise ValueError(NOT_SEEN)
    d = atlas.pos[facing] - centre
    across = np.stack([d @ right, d @ up, d @ fwd], axis=1)
    lo, hi = np.percentile(across, 0.5, axis=0), np.percentile(across, 99.5, axis=0)
    mid = (lo + hi) / 2
    target = centre + right * mid[0] + up * mid[1] + fwd * mid[2]
    extent = float(max(hi[0] - lo[0], hi[1] - lo[1]))
    scale = float(np.clip(extent * FRAME_PAD, FRAME_MIN * model_size, 1.05 * model_size))
    return face.Camera(target=target, yaw_deg=yaw, scale=scale, size=RENDER_SIZE, tilt_deg=tilt)


def screen_mask(ras: srcproject.Raster, mask: np.ndarray) -> np.ndarray:
    """The pixels of the drawing that show a marked texel."""
    h, w = mask.shape
    x = np.clip((ras.uv[..., 0] * w).astype(int), 0, w - 1)
    y = np.clip((ras.uv[..., 1] * h).astype(int), 0, h - 1)
    return ras.mask & mask[y, x]


def keep_mask_picture(screen: np.ndarray) -> Image.Image:
    """The mask apply_mask takes: white where the edit is kept, grown a little past the mark with a soft edge."""
    small = face.resize(screen.astype(np.float64), PICTURE_SIZE, Image.BOX) > 0.25
    grown = face.dilate_mask(small, MASK_GROW_PX).astype(np.float64)
    soft = np.clip(face.blur(grown, MASK_SOFT_PX), 0.0, 1.0)
    return Image.fromarray(np.rint(soft * 255).astype(np.uint8), "L")


def project(atlas: srcproject.Atlas, cam: face.Camera, ras: srcproject.Raster, mask: np.ndarray) -> dict[str, np.ndarray]:
    """The marked texels the camera sees well: `texel` (flat index into the picture), `sp` (position in the drawing)
    and `alpha` (how much of the edit each takes)."""
    view = srcproject.View("describe", 1.0)
    view.cam, view.raster = cam, ras
    px_m = cam.scale / cam.size
    inside = face.erode(ras.mask, 2) & ~face.dilate_mask(srcproject.depth_discontinuities(ras.z, px_m), srcproject.DISC_PX)
    view.feather0 = ras.mask.astype(np.float64)
    view.feather = inside.astype(np.float64)
    view.gate_ag = view.gate_fs = np.ones((cam.size, cam.size), dtype=np.float32)
    # The stretch gate keeps a coarse photo off a fine layout. Here the person asked for the change on this surface, so
    # only the angle and depth tests decide.
    view.pic_px_m = 0.0
    found = srcproject.project_view(atlas, view)
    texel = atlas.idx[found["sel"]]
    soft = np.clip(face.blur(mask.astype(np.float64), EDGE_SOFT_TEXELS), 0.0, 1.0).ravel()
    alpha = face.smoothstep(SEEN_LO, SEEN_HI, found["w"]) * soft[texel] * mask.ravel()[texel]
    keep = alpha > 0.004
    return {"texel": texel[keep], "sp": found["sp"][keep], "alpha": alpha[keep]}


def match_tone(render: np.ndarray, edited: np.ndarray, screen: np.ndarray, model: np.ndarray) -> np.ndarray:
    """The edited picture with its overall colour shift taken out, measured on the model outside the mark."""
    around = face.erode(model & ~face.dilate_mask(screen, 2 * MASK_GROW_PX), 3)
    if around.sum() < 0.01 * model.sum():
        return edited
    shift = np.clip(np.median(render[around] - edited[around], axis=0), -TONE_MAX, TONE_MAX)
    return np.clip(edited + shift, 0.0, 1.0)


def paint_texels(base: np.ndarray, picture: np.ndarray, found: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The colour picture (H, W, 4 uint8) with the edit laid on the texels of `found`, and the changed-texel mask."""
    out = base.copy()
    flat = out.reshape(-1, out.shape[2])
    colour = np.clip(srcproject.catmull(picture, found["sp"][:, 0], found["sp"][:, 1]), 0.0, 1.0)
    alpha = found["alpha"][:, None]
    texel = found["texel"]
    old = flat[texel, :3].astype(np.float64) / 255.0
    flat[texel, :3] = np.clip(np.rint((old + (colour - old) * alpha) * 255.0), 0, 255).astype(np.uint8)
    edit = (out != base).any(axis=-1)
    return out, edit


def relief_normal(normal: np.ndarray, picture: np.ndarray, found: dict[str, np.ndarray], size: int) -> np.ndarray:
    """The normal map (H, W, 3 uint8, +Y up as glTF has it) with the edited picture's fine light and dark added as
    height, on the texels of `found` only. `size` is the colour picture's side, which `found` indexes."""
    lum = face.luminance(picture)
    detail = lum - face.blur(lum, RELIEF_BLUR_PX)
    sp = found["sp"]
    height = np.zeros(size * size)
    height[found["texel"]] = srcproject._sample(detail[..., None], sp[:, 0], sp[:, 1])[:, 0]
    valid = np.zeros(size * size, dtype=bool)
    valid[found["texel"]] = True
    weight = np.zeros(size * size)
    weight[found["texel"]] = found["alpha"]
    height, valid, weight = (a.reshape(size, size) for a in (height, valid, weight))

    def slope(axis: int) -> np.ndarray:
        ahead, behind = np.roll(height, -1, axis), np.roll(height, 1, axis)
        both = valid & np.roll(valid, -1, axis) & np.roll(valid, 1, axis)
        return np.where(both, (ahead - behind) / 2, 0.0)

    gx, gy = slope(1), slope(0)
    steep = np.hypot(gx, gy)[valid]
    if not steep.size or steep.max() <= 0:
        return normal
    k = RELIEF_SLOPE / max(float(np.percentile(steep, 98)), 1e-4)
    # The map's +X is along a texture row and its +Y up the picture (against the row number).
    dx = np.clip(-k * gx, -RELIEF_SLOPE, RELIEF_SLOPE) * weight
    dy = np.clip(k * gy, -RELIEF_SLOPE, RELIEF_SLOPE) * weight
    h, w = normal.shape[:2]
    if (h, w) != (size, size):
        dx, dy = (np.asarray(Image.fromarray(a.astype(np.float32), "F").resize((w, h), Image.BILINEAR), np.float64)
                  for a in (dx, dy))
    n = normal[..., :3].astype(np.float64) / 255.0 * 2.0 - 1.0
    n[..., 0] += dx
    n[..., 1] += dy
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    out = normal[..., :3].copy()
    changed = (dx != 0) | (dy != 0)
    out[changed] = np.clip(np.rint((n[changed] + 1.0) / 2.0 * 255.0), 0, 255).astype(np.uint8)
    return out


async def _instance(sc: Any) -> str:
    """The card the job was queued on; when it runs on the host (its card was turned off), a card that draws pictures."""
    if sc.ctx.instance in sc.ctx.clients:
        return sc.ctx.instance
    from .stages.face_detail import live_image_instance  # late: the stage module loads the whole clean-up

    found = await live_image_instance(sc)
    if found is None:
        raise ValueError("No graphics card that draws pictures is on. Turn one on, then try again.")
    return found


async def run(sc: Any, params: dict[str, Any]) -> None:
    """The job (stage prep, op describe): a new clean-up version with the described change on the marked area."""
    from .stages.base import random_seed

    parent = sc.parent
    if parent is None or parent.stage != "prep":
        raise ValueError("only a clean-up version can be changed this way")
    glb = library.version_file(parent, "glb", sc.settings)
    base_file = library.version_file(parent, "base_color", sc.settings)
    if glb is None or base_file is None:
        raise ValueError("the clean-up has no model or picture to change")
    request = json.loads((sc.dir / REQUEST_INPUT).read_text(encoding="utf-8"))
    instruction = str(request["instruction"])
    seed = int(request.get("seed") or random_seed())
    sc.progress(0.05, "drawing the marked area")

    def draw() -> dict[str, Any]:
        base_img = Image.open(base_file)
        base_mode = base_img.mode
        base = np.asarray(base_img.convert("RGBA"))
        size = base.shape[0]
        mask = read_mask((sc.dir / MASK_INPUT).read_bytes(), base_img.size)
        mesh = face.load_mesh(glb)
        if mesh is None:
            raise ValueError("the model has no picture layout to paint on")
        atlas = srcproject.Atlas(mesh, size, gutter=0)
        marked = mask.ravel()[atlas.idx]
        if not marked.any():
            raise ValueError(NOTHING_MARKED)
        cam = camera_for(mesh, atlas, marked, request["view"])
        ras = srcproject.Raster(mesh, cam)
        found = project(atlas, cam, ras, mask)
        if not found["texel"].size:
            raise ValueError(NOT_SEEN)
        # the picture shows the eyes too; the texels painted back are the body's alone (ras)
        shown_mesh, shown = glbparts.whole_model(glb, mesh, base[..., :3].astype(np.float64) / 255.0,
                                                 library.version_file(parent, "eye_base_color", sc.settings))
        render = srcproject.render_colour(ras if shown_mesh is mesh else srcproject.Raster(shown_mesh, cam), shown, bg=1.0)
        render_file = sc.dir / "describe_render.png"
        Image.fromarray(face.to_uint8(render)).resize((PICTURE_SIZE, PICTURE_SIZE), Image.LANCZOS).save(render_file)
        screen = screen_mask(ras, mask)
        keep_file = sc.dir / "describe_keep.png"
        keep_mask_picture(screen).save(keep_file)
        return {"base": base, "mode": base_mode, "size": size, "marked": int(marked.sum()), "cam": cam, "ras": ras,
                "found": found, "render": render, "render_file": render_file, "screen": screen, "keep_file": keep_file}

    d = await asyncio.to_thread(draw)
    sc.register("describe_render", d["render_file"])

    sc.use_model("qwen_edit")
    sc.use_model("qwen_lightning_lora")
    instance = await _instance(sc)
    name = await sc.stage_input(d["render_file"], f"vgac_{sc.version.id[:8]}_describe_src.png", instance)
    prompt = f"{instruction.rstrip('.')}. {KEEP_WORDS}"
    entry = await sc.comfy(edit_graph(name, prompt, seed, sc.prefix("describe"), PICTURE_SIZE, PICTURE_SIZE),
                           instance=instance, message="redrawing the marked area", base=0.2, span=0.6)
    raw = await sc.download_image(entry, "save", sc.dir / "describe_edit_raw.png", instance)
    sc.register("describe_edit_raw", raw)
    sc.progress(0.85, "painting the change onto the model")

    def paint() -> dict[str, Any]:
        edited_file = imaging.apply_mask(d["render_file"], raw, d["keep_file"], sc.dir / "describe_edit.png")
        with Image.open(edited_file) as im:
            edited = np.asarray(im.convert("RGB").resize((RENDER_SIZE, RENDER_SIZE), Image.BICUBIC), np.float64) / 255.0
        picture = match_tone(d["render"], edited, d["screen"], d["ras"].mask)
        painted, edit = paint_texels(d["base"], picture, d["found"])
        if not edit.any():
            raise ValueError("The change came out the same as before. Say it another way and try again.")
        mode = "RGBA" if d["mode"] == "RGBA" else "RGB"
        Image.fromarray(painted if mode == "RGBA" else painted[..., :3], mode).save(sc.dir / paintsave.PAINT_INPUT)
        Image.fromarray((edit * 255).astype(np.uint8), "L").save(sc.dir / paintsave.PAINT_MASK_INPUT)
        (sc.dir / paintsave.PAINT_STROKES_INPUT).write_text("[]", encoding="utf-8")
        return {"edited_file": edited_file, "picture": picture}

    done = await asyncio.to_thread(paint)
    sc.register("describe_edit", done["edited_file"])
    await paintsave.paint(sc, {}, keep=False)

    relief = {"asked": bool(request.get("relief")), "made": False}
    if relief["asked"]:
        normal_file = library.version_file(parent, "normal", sc.settings)
        if normal_file is None:
            relief["reason"] = "This model has no bump picture, so the raised detail is colour only."
        else:
            def bumps() -> Path | None:
                with Image.open(normal_file) as im:
                    normal = np.asarray(im.convert("RGB"))
                out = sc.dir / "normal.png"
                Image.fromarray(relief_normal(normal, done["picture"], d["found"], d["size"]), "RGB").save(out)
                new_glb = sc.file("glb")
                return out if new_glb is not None and imaging.glb_replace_images(new_glb, normal=out) else None

            made = await asyncio.to_thread(bumps)
            if made is None:
                relief["reason"] = "The model could not take a new bump picture, so the raised detail is colour only."
            else:
                sc.register("normal", made)
                relief["made"] = True

    sc.set_metrics(described={"instruction": instruction, "seed": seed, "marked_texels": d["marked"],
                              "painted_texels": int(d["found"]["texel"].size), "relief": relief})
    sc.record_cards()
    for leftover in (MASK_INPUT, REQUEST_INPUT, "describe_keep.png"):
        (sc.dir / leftover).unlink(missing_ok=True)
    # The new version is not kept here: the person keeps it with "Yes, keep it", as with every step. The paint save
    # above is called with keep=False for the same reason.


def submit(db: Any, asset: Any, v: Any) -> Any:
    """Queue the job on the card a Refine of a picture would go to, as a clean-up job ("prep.describe")."""
    from . import firstrun, pipeline
    from .jobs import job_kind

    q = pipeline.queue()
    instance, message = q.place("concept", asset.category)
    found = firstrun.blockers(q.settings, "concept", asset.category, instance, q.supervisor, disabled=q.disabled)
    if found:
        text = firstrun.sentence(found)
        v.status, v.error = "error", text
        db.commit()
        raise pipeline.Conflict(text)
    job = q.submit(instance, job_kind("prep", "describe", asset.category), asset.id, v.id,
                   {"version_id": v.id, "op": "describe"}, message=message)
    db.refresh(v)
    return job
