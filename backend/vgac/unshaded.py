"""Unshaded colour for the picture paint (a category with `unshaded_paint`).

The 3D model is built, and every picture is fitted to it, from the pictures as drawn. Only the colour the paint lays on the
model comes from a copy of each picture with the drawn light taken down (srcproject.paint, `colours`). A copy is the
original pixels under a smooth gain, never a redraw:

1. the picture's own gain, read from a Marigold albedo copy of it (evenlight's recipe, one picture to a sheet);
2. a person's face gets a gain of its own, read from a copy of the head alone, in brightness only;
3. a pixel is never lifted past the lit tone the step 1 picture has for its colour;
4. lifted face skin gives up the colour strength it has beyond the lit side of the face (a lifted warm shadow reads as an
   orange patch otherwise);
5. an edge pixel is part background, so it takes the gain of the nearest pixel well inside.

When a copy cannot be made (no card, no model, a sheet that does not line up) the pictures are painted as drawn and the
record says why."""
from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from . import evenfinish, evenlight as R, lipmarks

log = logging.getLogger("vgac.unshaded")

KEY = "unshaded_paint"            # the category's key and the metric's name
SKIN_NEAR = 12.0                  # a/b distance from the face's own skin that still counts as skin
LIT_PERCENTILE = 75               # the lit tone of a colour in the step 1 picture, as a percentile of its lightness
COLOURS = 12                      # colour groups of the step 1 picture the limit is read from
HEAD_CROP = 1.9                   # the head crop's side over the face's longer side
LEASE_STEP = "even out the pictures"
PROGRESS = "Evening out the light in the pictures to paint from"
WHY = {
    "no_model": "the model that evens it out (Marigold) is not installed (get it under Setup, Models)",
    "card": "the graphics card could not draw the even copies",
    "match": "the even copies did not line up with the pictures",
    "error": "something went wrong while the light was taken out",
}


def note(why: str) -> str:
    return f"The pictures were painted as drawn, with their light, because {WHY[why]}."


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def square(im: Image.Image) -> Image.Image:
    """The picture as an RGBA square, padded with nothing (as evenlight lays a cut-out on its sheet)."""
    im = im.convert("RGBA")
    if im.width == im.height:
        return im
    s = max(im.size)
    out = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    out.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return out


def landmarks(rgb: np.ndarray, box: tuple[int, int, int, int]) -> tuple[dict[str, Any], Any] | None:
    """Face points in the square `box` of a picture, and the map from them back to the picture's pixels."""
    x0, y0, x1, y1 = box
    crop = np.asarray(Image.fromarray(rgb).crop(box).resize((768, 768), Image.LANCZOS))
    lp = lipmarks.find(crop)
    if lp is None:
        return None
    k = (x1 - x0) / 768.0
    return lp, lambda p: np.array([x0 + p[0] * k, y0 + p[1] * k])


def head_window(alpha: np.ndarray) -> tuple[int, int, int] | None:
    """(top of the figure, its height, the middle of its head) for a standing person; None for an empty picture."""
    ys, xs = np.nonzero(alpha > 0.5)
    if len(ys) < 100:
        return None
    top, height = int(ys.min()), int(ys.max() - ys.min())
    return top, height, int(np.median(xs[ys <= top + 0.07 * height]))


def skin_of(rgba: Image.Image) -> np.ndarray | None:
    """The face's own skin colour (Lab), read from its cheeks; None when no face is found."""
    a = np.asarray(square(rgba))
    got = head_window(a[..., 3] / 255.0)
    if got is None:
        return None
    top, height, cx = got
    half = max(8, int(0.11 * height))
    found = landmarks(a[..., :3], (cx - half, top, cx + half, top + 2 * half))
    if found is None:
        return None
    lp, back = found
    mask = np.zeros(a.shape[:2], np.uint8)
    for ring in lp["cheeks"][:2]:
        cv2.fillPoly(mask, [np.round([back(p) for p in ring]).astype(np.int32)], 1)
    pixels = _lab(a[..., :3])[(mask > 0) & (a[..., 3] > 200)]
    return np.median(pixels, 0) if len(pixels) > 20 else None


def face_of(rgba: np.ndarray, skin: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """(the face's skin as a 0/1 blob with eyes, brows and lips filled in, its box), found in the head's window at the top
    of the figure; None when no face shows there."""
    got = head_window(rgba[..., 3] / 255.0)
    if got is None:
        return None
    top, height, cx = got
    window = np.zeros(rgba.shape[:2], bool)
    window[top + int(0.025 * height): top + int(0.165 * height),
           max(0, cx - int(0.085 * height)): cx + int(0.085 * height)] = True
    lab = _lab(rgba[..., :3])
    near = (np.hypot(lab[..., 1] - skin[1], lab[..., 2] - skin[2]) < SKIN_NEAR) & (lab[..., 0] > 25) & (rgba[..., 3] > 127) & window
    near = cv2.morphologyEx(near.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, parts, stats, _ = cv2.connectedComponentsWithStats(near)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, 4]))
    if stats[k, 4] < 0.0006 * height * height:
        return None
    blob = cv2.copyMakeBorder((parts == k).astype(np.uint8), 12, 12, 12, 12, cv2.BORDER_CONSTANT)
    blob = cv2.morphologyEx(blob, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))[12:-12, 12:-12]
    outlines, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(blob, outlines, -1, 1, -1)
    x, y, w, h = (int(v) for v in stats[k, :4])
    return blob, (x, y, x + w, y + h)


def head_square(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    side = int(round(HEAD_CROP * max(x1 - x0, y1 - y0)))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    return cx - side // 2, cy - side // 2, cx - side // 2 + side, cy - side // 2 + side


def head_picture(rgba: np.ndarray, box: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    crop = Image.fromarray(rgba, "RGBA").crop(head_square(box)).resize((R.ONE_CELL, R.ONE_CELL), Image.LANCZOS)
    return R.over_grey(crop)


def lit_tones(reference: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """The colour groups (a/b) of a picture and the lit lightness of each."""
    a = np.asarray(reference.convert("RGBA"))
    lab = _lab(a[..., :3])[a[..., 3] > 200]
    cv2.setRNGSeed(7)
    n = min(COLOURS, max(1, len(lab)))
    _, labels, centres = cv2.kmeans(lab[:, 1:].astype(np.float32), n, None,
                                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2), 4, cv2.KMEANS_PP_CENTERS)
    tops = np.array([np.percentile(lab[labels.ravel() == k, 0], LIT_PERCENTILE) if (labels == k).any() else 100.0
                     for k in range(n)])
    return centres, tops


def _lips(base: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    mask = np.zeros(base.shape[:2], np.float32)
    found = landmarks(base, head_square(box))
    if found is None:
        return mask
    lp, back = found
    left, right, upper, lower = (back(lp[k]) for k in ("left", "right", "upper", "lower"))
    centre = (left + right + upper + lower) / 4
    axes = (max(1, int(round(np.linalg.norm(right - left) / 2))), max(1, int(round(np.linalg.norm(lower - upper) / 2 * 1.1))))
    angle = float(np.degrees(np.arctan2(*(right - left)[::-1])))
    cv2.ellipse(mask, (int(round(centre[0])), int(round(centre[1]))), axes, angle, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(mask, (0, 0), 1.0)


def calm_skin(base: np.ndarray, out: np.ndarray, blob: np.ndarray, box: tuple[int, int, int, int], inner: np.ndarray,
              lips: np.ndarray) -> np.ndarray:
    """Lifted skin of the face and neck gives up, in proportion to the lift, the colour strength and hue it has beyond the
    lit side of the same face. The lips keep half of their own."""
    lb, lf = _lab(base), _lab(out)
    lift = lf[..., 0] - lb[..., 0]
    skin = (blob > 0) & inner
    if skin.sum() < 50:
        return out
    lit = skin & (lift <= np.percentile(lift[skin], 35)) & (lb[..., 0] > 30)
    if lit.sum() < 20:
        return out
    chroma = np.hypot(lf[..., 1], lf[..., 2])
    hue = np.arctan2(lf[..., 2], lf[..., 1])
    lit_chroma = float(np.median(np.hypot(lb[..., 1], lb[..., 2])[lit]))
    lit_hue = float(np.median(np.arctan2(lb[..., 2], lb[..., 1])[lit]))
    k = int(0.3 * (box[2] - box[0])) | 1
    reach = cv2.dilate(blob, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    reach[: box[1]] = 0
    skinish = (np.abs(hue - lit_hue) < 0.6) & (lf[..., 0] > 25)
    t = cv2.GaussianBlur((reach > 0).astype(np.float32) * skinish, (0, 0), 2.0) * np.clip(lift / 8.0, 0, 1)
    t = t * (1 - 0.5 * lips)
    chroma = chroma - t * np.maximum(chroma - 1.08 * lit_chroma, 0)
    hue = hue + t * (lit_hue - hue)
    lab = np.stack([lf[..., 0], chroma * np.cos(hue), chroma * np.sin(hue)], -1).astype(np.float32)
    rgb = np.round(np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1) * 255).astype(np.uint8)
    return np.where(t[..., None] > 0.01, rgb, out)


def gain_of(pic: np.ndarray, mask: np.ndarray, albedo: Image.Image) -> np.ndarray:
    """The linear gain, per channel, that the albedo copy asks of a picture (squares over grey)."""
    placed = R.place([pic], [mask], albedo)
    new = R.light_pass([pic], [mask], placed)[0]
    return (R.to_linear(new) + 0.002) / (R.to_linear(pic) + 0.002)


def compose(rgba: np.ndarray, gain: np.ndarray, tones: tuple[np.ndarray, np.ndarray], face: tuple | None = None,
            opaque: bool = False) -> np.ndarray:
    """The copy's colour (H, H, 3) for a square picture: `gain` over the whole picture, `face` = (blob, box, the head
    crop's gain). Alpha is read, never changed. opaque: the picture has its background (only the subject's share of an
    edge pixel moves)."""
    base, alpha = rgba[..., :3], rgba[..., 3].astype(np.float32) / 255
    full = gain.astype(np.float32).copy()
    weight = np.zeros(alpha.shape, np.float32)
    if face is not None:
        blob, box, head_gain = face
        bright = np.repeat(np.exp(np.log(head_gain).mean(2, keepdims=True)), 3, 2)   # brightness only, no tint
        x0, y0, x1, y1 = head_square(box)
        bright = cv2.resize(bright.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        weight = cv2.GaussianBlur(blob.astype(np.float32), (0, 0), max(3.0, 0.07 * (box[2] - box[0])))
        cx0, cy0 = max(x0, 0), max(y0, 0)
        cx1, cy1 = min(x1, full.shape[1]), min(y1, full.shape[0])
        w = weight[cy0:cy1, cx0:cx1, None]
        part = bright[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        full[cy0:cy1, cx0:cx1] = np.exp((1 - w) * np.log(full[cy0:cy1, cx0:cx1]) + w * np.log(part))
    inner = cv2.erode((alpha >= 0.98).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if not inner.any():
        return base.copy()
    _, nearest = cv2.distanceTransformWithLabels((~inner).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    table = np.ones((nearest.max() + 1, 3), np.float32)
    table[nearest[inner]] = full[inner]
    full = np.where(inner[..., None], full, table[nearest])
    linear = R.to_linear(base)
    new = linear * full
    lifted = _lab(np.asarray(R.to_srgb(new)).astype(np.uint8))[..., 0]
    centres, tops = tones
    ab = _lab(base)[..., 1:]
    group = np.argmin(((ab[:, :, None, :] - centres[None, None]) ** 2).sum(-1), axis=2)
    cap = np.maximum(_lab(base)[..., 0], tops[group])
    y_of = lambda L: np.where(L > 8, ((L + 16) / 116) ** 3, L / 903.3)
    scale = np.where(lifted > cap, y_of(cap) / np.maximum(y_of(lifted), 1e-4), 1.0).astype(np.float32)
    scale = 1 - (1 - cv2.GaussianBlur(scale, (0, 0), 2.0)) * (1 - weight)
    new = new * scale[..., None]
    if opaque:
        new = linear + alpha[..., None] * (new - linear)
    out = np.asarray(R.to_srgb(np.clip(new, 0, 1))).astype(np.uint8)
    if face is not None:
        out = calm_skin(base, out, face[0], face[1], inner, _lips(base, face[1]))
    return np.where(alpha[..., None] > 0.004, out, base)


# --- the paint's call ---------------------------------------------------------------------------------------------

class _Failed(Exception):
    def __init__(self, why: str) -> None:
        super().__init__(why)
        self.why = why


async def copies(sc, files: dict[str, Path | None], reference: Path, work: Path) -> tuple[dict[str, Path] | None, dict]:
    """A copy of every picture in `files` (the paint's pictures by name), written to `work`; `reference` is the step 1
    cut-out. -> (name -> copy, record), or (None, record with why) when the set cannot be made. A stop passes through."""
    from .jobs import JobCancelled
    from .stages import face_detail

    t0 = time.monotonic()
    clock = [0.0]
    record: dict[str, Any] = dict(used=False, pictures=0, faces=0, why=None, note=None, seconds=None)
    lease = None
    try:
        work.mkdir(parents=True, exist_ok=True)
        sc.progress(None, PROGRESS)
        inst = await face_detail.live_image_instance(sc)
        if inst is None:
            raise _Failed("card")
        lease = await face_detail.claim_card(sc, inst, step=LEASE_STEP)

        async def albedo(pic: np.ndarray, cutout: Image.Image, tag: str) -> Image.Image:
            sc.ctx.check_cancelled()
            if lease is not None and lease.revoked:
                raise _Failed("card")
            try:
                got = await R._card(sc, R.albedo_graph, R.contact_sheet([pic], R.ONE_CELL), f"unshaded_{tag}", 0.0, clock,
                                    inst=inst, message=PROGRESS, folder=work, span=0.0)
            except (JobCancelled, asyncio.CancelledError):
                raise
            except Exception:  # noqa: BLE001
                sc.ctx.check_cancelled()
                raise _Failed("no_model" if await R._missing_model(sc, inst) else "card")
            ok, _, _ = await asyncio.to_thread(evenfinish.fits, [cutout], got)
            if not ok:
                raise _Failed("match")
            return got

        with Image.open(reference) as im:
            ref = square(im)
        tones = await asyncio.to_thread(lit_tones, ref)
        skin = await asyncio.to_thread(skin_of, ref)
        out: dict[str, Path] = {}
        done: dict[str, Path] = {}
        for name, path in files.items():
            if path is None or not Path(path).is_file():
                continue
            if str(path) in done:
                out[name] = done[str(path)]
                continue
            with Image.open(path) as im:
                size = im.size
                opaque = "A" not in im.getbands() or im.getchannel("A").getextrema()[0] > 250
                picture = im.convert("RGBA")
            if opaque:
                try:
                    cut = await sc.cutout(Path(path), f"unshaded_{name}_cut", instance=inst)
                except (JobCancelled, asyncio.CancelledError):
                    raise
                except Exception:  # noqa: BLE001
                    sc.ctx.check_cancelled()
                    raise _Failed("card")
                with Image.open(cut["cutout"]) as im:
                    picture.putalpha(im.convert("RGBA").getchannel("A").resize(size, Image.BILINEAR))
            sq = square(picture)
            rgba = np.asarray(sq)
            pic, mask = R.over_grey(sq)
            got = await albedo(pic, sq, name)
            gain = await asyncio.to_thread(gain_of, pic, mask, got)
            face = None
            found = await asyncio.to_thread(face_of, rgba, skin) if skin is not None and name != "back" else None
            if found is not None:
                head, head_mask = await asyncio.to_thread(head_picture, rgba, found[1])
                head_cut = Image.fromarray(np.dstack([head, (head_mask * 255).astype(np.uint8)]), "RGBA")
                head_got = await albedo(head, head_cut, f"{name}_head")
                face = (found[0], found[1], await asyncio.to_thread(gain_of, head, head_mask, head_got))
                record["faces"] += 1
            rgb = await asyncio.to_thread(compose, rgba, gain, tones, face, opaque)
            full = np.dstack([rgb, rgba[..., 3]])
            x0, y0 = (sq.width - size[0]) // 2, (sq.height - size[1]) // 2
            full = full[y0:y0 + size[1], x0:x0 + size[0]]
            dest = work / f"{name}.png"
            with Image.open(path) as im:
                if opaque:
                    keep = np.asarray(im.convert("RGB"))
                    solid = full[..., 3] > 1
                    Image.fromarray(np.where(solid[..., None], full[..., :3], keep).astype(np.uint8), "RGB").save(dest)
                else:
                    Image.fromarray(full.astype(np.uint8), "RGBA").save(dest)
            out[name] = done[str(path)] = dest
        record.update(used=True, pictures=len(out))
        sc.use_model("qwen_edit")
        sc.use_model("marigold_albedo")
        return out, record
    except (JobCancelled, asyncio.CancelledError):
        raise
    except _Failed as e:
        record.update(why=e.why, note=note(e.why))
        return None, record
    except Exception:  # noqa: BLE001  (the paint goes on from the pictures as drawn)
        sc.ctx.check_cancelled()
        log.warning("the unshaded copies could not be made", exc_info=True)
        record.update(why="error", note=note("error"))
        return None, record
    finally:
        if lease is not None:
            await lease.end()
        record["seconds"] = dict(card=round(clock[0], 1), all=round(time.monotonic() - t0, 1))
