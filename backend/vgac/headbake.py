"""The whole head of a humanoid baked from seven close-up redraws of the built model, after the picture paint (clean-up
option head_bake, on by default).

The painter lays separate pictures over the head, which can leave a doubled face and patches of unpainted or differently
coloured hair. Here the head is redrawn from renders of the model itself and laid straight back on:

    1. The head's frame from the eyes of the painter's front head picture (headframe.py).
    2. A clean guide: hair is painted only with hair and face only with face. When hair hangs in front of the face the
       bake is skipped, because the redraws cannot hold the eyes and mouth in place.
    3. Seven close-ups in order (front, two three-quarters, left, right, behind, above), each drawn from a model that
       already shows the earlier ones.
    4. The front and three-quarters are checked on eyes and mouth (against the placed head picture or the render they
       were drawn from, after lining a reframed redraw up to its render; a three-quarter where neither shows a face on
       its eyes against the head frame's; a front whose whole face was drawn a few millimetres off has its eyes, nose and mouth
       moved back into place), the others on their outline and on following
       the render's light and dark over the head (a side view can turn the head round with the shoulders in place); a
       second seed follows a fail and a view that fails twice is left out. A front that fails twice skips the bake; a three-quarter
       that fails twice is drawn again at 30 degrees, and failing that leaves its share of the face's skin to the front,
       as far as the front sees it.
    5. Hair moves to the colour the head already has where views overlap, the views are baked over the head, and texels
       no view sees take the nearest painted colour of their own kind. Outside the face a view paints only skin on the
       builder's skin and hair on its hair: the edit model draws its own collar up the neck, hair down over it and the
       background beside the ears.
    6. The neck, found by its shape, is painted afresh with the skin of the jaw, leaving clothing round it alone.

Every skip leaves the painter's head as it was and is recorded in the metrics (head_bake).
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from . import face, facemarks, headframe, imaging, lipmarks, modelviews as mv, srcproject as sp

EYE_MM, MOUTH_MM = 4.0, 5.0         # how far a redraw's eyes and mouth may sit from where they belong
FRAME_EYE_MM = 12.0                 # and its eyes from the head frame's, when no picture shows a face to hold it to (the
                                    # frame's far eye sits up to 6 mm off a three-quarter's painted one; good redraws read
                                    # 5.8 to 8.3 mm, redraws that turned the face 15 mm and more)
LINE_UP_SCALES, LINE_UP_ASPECT = (0.88, 1.12), 0.02     # how much larger or smaller a redraw may be framed, evenly
LINE_UP_MIN = 0.3                   # the line-up's correlation; under it the redraw was drawn differently, not reframed
FACE_SHIFT_MAX = 0.1                # a front redraw whose whole face sits up to this far off (eye spacings; 6 mm on a 1.7 m
                                    # figure), eyes and mouth moved alike, has its face moved back into place. The edit model
                                    # draws the knight's face 3 to 6 mm off on one seed; the stored cases either side of the
                                    # line are one each (5.8 mm moved, 7.0 mm refused); faces drawn differently were 10 mm off
FACE_SHIFT_LEFT = 0.5               # what each mark may still miss after the move, as a share of its limit
FACE_SHIFT_HOLD, FACE_SHIFT_FADE = 0.2, 0.45    # eye spacings from the eyes-and-mouth triangle: moved fully within, not
                                    # at all beyond (the chin, jaw and brow line stay where the redraw has them)
FACE_SHIFT_OUTLINE = 0.002          # how much the moved redraw's outline may match the render less than before the move
HAIR_OVER_FACE_MAX = 0.07           # share of the face's front that hair may cover
CHIN = 1.9                          # eye spacings below eye height: hair is read above this only
NECK_END = (1.9, 2.15)              # eye spacings below eye height: the bake fades out over this band
SKIN_FROM = 1.0                     # below this (eye spacings) only what the builder coloured as skin or hair is baked
LIPS_DOWN, LIPS_SIDE = 1.45, 0.7    # the lips are neither colour, and belong to the bake
SKIN_AB, SKIN_LAB = 14.0, 30.0      # how near (Lab a-b, and Lab) a builder texel is to the face's colour to be skin
HAIR_LAB = 16.0                     # and how near the crown's colour a hair texel must be down there
POWER, FULL_AT = 6.0, 0.05          # Laydown's weight power and full-cover weight for the head
FILL_REACH_M, FACE_FILL_M = 0.03, 0.04  # unseen texels and face texels no picture may paint, on a 1.7 m figure
QUARTER_MIN_TURN = 30.0             # a placed head picture turned less than this does not stand in for a 45-degree view
RETRY_TURN = 30.0                   # a three-quarter that fails twice is drawn again turned this far from the front
GAP_CLAIM, GAP_POWER = 4.0, 3.0      # the front's weight over a failed three-quarter's share of the head
BLEND_CELLS = 6                     # a bare head's unseen skin is blended from seen skin averaged in cells this many to FILL_REACH_M
BLEND_END = 3.0                     # ... and fades to nothing at this many reaches from any seen skin (whole up to one less)
FADE_REACH_M, FADE_K = 0.002, 16    # and it fades out over this much of the head where the front stops seeing, or hair starts
                                    # (wider fades left a faint line on a long-haired temple)
HAIR_L_DARK = 42.0                  # a picture's pixel this dark is hair
HAIR_NEAR = 20.0                    # or this close (Lab) to the pictures' hair colour
BARE_SEP, BARE_NEAR = 25.0, 10.0   # the crown is bare skin when its colour is this near (Lab) the cheeks', and this share
BARE_SHARE = 0.2                    # of its texels this near: a shaved scalp reads 14 and 0.37, blond hair 15 and 0.05
FEATURE_L, EYE_REACH = 22.0, 0.5    # builder texels this dark within this many eye spacings of an eye are the eye, not hair
HEAD_MATCH_MIN = 0.4                # a side, back or above redraw's head must follow its render's light and dark this well
                                    # (side redraws that turned the head round, face where the back of the hair is, read
                                    # -0.14 to 0.01; redraws that keep the head read 0.73 and over)
HEAD_MATCH_EVEN = 5.0               # a head whose render varies less than this (blurred lightness, 0..100) is too even to
                                    # judge (stored guides vary 11 to 20): a bald head or a helmet is not refused on noise
HEAD_MATCH_SIZE, HEAD_MATCH_BLUR = 256, 4.0     # the head is compared at this size, blurred this much (pixels)
FACE_CORE = (0.55, 1.05, 1.5)       # eye spacings: ahead of the skull's centre line, either side of it, below eye height. Inside
                                    # is the face, which every redraw paints as drawn; outside (neck, ears, the sides and back
                                    # of the head) a redraw paints only skin on the model's skin and hair on its hair
NECK_FROM = 1.0                     # eye spacings below eye height: outside the face, the neck from here down to where the
                                    # head region ends (headframe.BELOW_IN to BELOW_OUT, which a new layout keeps,
                                    # blend_head) is painted afresh. The builder, the painter and the redraws
                                    # all leave it in bands (a high collar and the shadow under the chin in the pictures,
                                    # the redraws' own collar, ragged hair at the nape)
NECK_R, NECK_HAIR_R = 1.3, 1.15     # eye spacings from the skull's centre line: the neck's surface lies inside this, and hair
                                    # painted on it this near the line is the nape's, not hanging hair
NECK_OUT = -0.2                     # and does not face in towards the line (a collar's inside does; the ledge where a head built
                                    # on its own joins the body faces up or down, and is neck)
NECK_CLOTH_B = -4.0                 # a texel the pictures painted this blue (Lab b) is clothing round the neck (a high collar
                                    # the builder coloured as skin): skin has b well above zero
NECK_CLOTH_C, NECK_CLOTH_L = 8.0, 45.0  # and one painted this grey (Lab chroma under) and this light (L over) is a metal rim;
                                    # a dark grey one is the neck in shadow
NECK_HUE, NECK_CHROMA = 12.0, 0.4   # the builder coloured a neck texel near the face's skin hue (degrees) with at least this
                                    # share of the cheeks' colour (chroma; deep brown skin has little): a mark of darker skin
                                    # passes, a scarf or collar of another colour, black or grey does not
NECK_AB, NECK_LAB = 19.0, 29.5      # and near the cheeks' colour (Lab a-b, and Lab): a shaded neck reads 14 and 20, darker
                                    # marks on it 17 and 27.5; a tan leather band (31 Lab, nearly all lightness) or a beige
                                    # cloth one (21 a-b, the case NECK_AB is for) is clothing. A band of the skin's own colour
                                    # cannot be told from skin and is painted; a mark darker than NECK_LAB keeps its colour
NECK_TOOTH_M = 0.006                # the builder's skin on the neck is read as the share of skin over this much of the surface:
                                    # its torn edge against a collar (grey teeth a few millimetres long) becomes smooth
NECK_TOOTH_KEEP = 0.3               # (skin with less than this share of skin round it is a speck, not neck)
NECK_DOWN_M = 0.01                  # and the neck paint reaches this far below it over the strip the teeth leave ...
NECK_DOWN_C = 15.0                  # ... where the builder's colour is greyish (Lab chroma under this) or the pictures' is
                                    # greyish or the skin's (NECK_LAB): a scarf or leather collar of its own colour is left alone
NECK_FOLD_OUT = 0.5                 # and not where the neck turns in under the collar (facing out from the centre line less
                                    # than this), which the pictures paint dark
NECK_LOW = (1.7, 1.9)               # eye spacings below eye height: from here down the paint ends crisply, over NECK_EDGE_M
NECK_EDGE_M = 0.0025
CROWN_HAIR_SHARE = 0.5              # the hair map must find this much of the crown hair for hair's colour to be read there
NECK_VOTE_M = 0.015                 # the neck is read over this much of the surface round each texel
NECK_SHARE = (0.35, 0.65)           # and the share of neck round a texel over which the fresh paint fades in
NECK_FILL_CELL_M, NECK_FILL_K = 0.003, 64   # the fresh paint is the mean of the face's skin (cheeks to jaw) at the 64
                                    # nearest points of a 3 mm grid, about 1.3 cm round the nearest
FLAT_FADE = (0.9, 1.5)              # eye spacings below eye height: inside the face the normal map goes flat gradually from the
                                    # nose tip to below the mouth (the chin and jaw fully) ...
FLAT_SIDE_FADE = (0.3, 0.7)         # ... and beside it from the ear lobes down, so the ears keep theirs. The 3D builder's own
                                    # normal map carries its colour patches on the jaw and neck as steep steps, which light
                                    # shows as a seam along the jaw and torn bands down the neck; the chin's and jaw's shape is
                                    # the mesh's (the head keeps more triangles)
KIND_MIN_PX = 2000                  # face pixels a redraw needs to read its own skin colour from (at SIZE); fewer, and the
                                    # colour read from the views before it is used
SIDE_OUTLINE_MM = 120.0             # a side redraw's outline is judged this near the head's pixels (about two eye spacings):
                                    # the raised hands at the picture's edge are left out, which the edit model often drops
NO_EYES, NO_FRAME = "no eyes in the front head picture", "no front head picture was painted"
HAIR_OVER_FACE = "hair over the face"
FRONT_FAILED = "the front close-up did not hold the eyes and mouth"


class Skip(Exception):
    """The bake does not apply to this asset; the painter's head stays."""


@dataclass
class HeadPicture:
    """One placed head picture of the painter: its camera, the picture and the pixels that belong to the figure."""
    camera: face.Camera
    picture: np.ndarray
    subject: np.ndarray


@dataclass
class ViewSpec:
    name: str
    camera: face.Camera
    kind: str                       # "face", "side" or "back" (modelviews.head_prompt)
    where: str = ""
    placed: HeadPicture | None = None
    front: bool = False
    eyes: np.ndarray | None = None  # (2, 3) the head frame's eyes, for a face view that no picture gives a face to hold to


Draw = Callable[[str, mv.Render, str, int], Awaitable[np.ndarray]]     # (view name, render, prompt, seed) -> redraw


def real_scale(mesh: dict[str, np.ndarray]) -> float:
    """Metres of a 1.7 m figure per model unit."""
    return mv.FIGURE_HEIGHT_M / float(np.ptp(mesh["verts"][:, 1]))


def placed_pictures(mesh: dict[str, np.ndarray], views: list[Any],
                    size: int = mv.SIZE) -> tuple[headframe.HeadFrame, dict[str, HeadPicture]]:
    """The painter's head views (srcproject keep["views"]) as cameras of the redraws' size, and the head's frame from the
    front one's eyes. Raises Skip without them."""
    by_name = {v.name: v for v in views if v.name.startswith(sp.HEAD_VIEW)}
    head = by_name.get(sp.HEAD_VIEW)
    if head is None:
        raise Skip(NO_FRAME)
    frame = headframe.head_frame(sp.eyes_on_mesh(mesh, head), head.cam.yaw_deg)
    if frame is None:
        raise Skip(NO_EYES)
    out = {}
    for name, v in by_name.items():
        c = v.cam
        camera = face.Camera(target=c.target, yaw_deg=c.yaw_deg, scale=c.scale, size=size, tilt_deg=c.tilt_deg, lens_mm=c.lens_mm)
        out[name] = HeadPicture(camera, face.resize(np.clip(v.pic_aligned, 0, 1), size, Image.LANCZOS),
                                face.resize(np.asarray(v.alpha_img, dtype=np.float64), size, Image.BILINEAR) > 0.5)
    return frame, out


# --- the clean guide -------------------------------------------------------------------------------------------------


def _from_lab(lab: np.ndarray) -> np.ndarray:
    import cv2  # noqa: PLC0415

    rgb = cv2.cvtColor(lab.astype(np.float32).reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(lab.shape)
    return np.clip(rgb, 0, 1).astype(np.float64)


def _lab(rgb: np.ndarray) -> np.ndarray:
    return mv._lab(rgb.reshape(-1, 1, 3)).reshape(rgb.shape)


def _in_frame(frame: headframe.HeadFrame, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per point: distance from the centre line, how far ahead along the face's direction, how far to the side."""
    a = np.radians(frame.yaw_deg)
    dx, dz = pos[:, 0] - frame.centre[0], pos[:, 2] - frame.centre[1]
    return np.hypot(dx, dz), dx * np.sin(a) + dz * np.cos(a), np.abs(dx * np.cos(a) - dz * np.sin(a))


def hair_texels(atlas: Any, builder: np.ndarray, frame: headframe.HeadFrame, on_head: np.ndarray, real: float) -> np.ndarray:
    """Per texel: hair, by the builder's own colour. A head texel is hair when its colour is nearer the builder's hair (read
    at the crown) than its face (read under the eyes), then tidied by a vote of its neighbours. A bare crown gives no hair's
    colour to read: nearer it than the face would then only pick out shading (chin, eye sockets, lips), so no texel is
    hair."""
    s, eye_y = frame.spacing, frame.eye_y
    pos = atlas.pos
    lab = _lab(builder.reshape(-1, 3)[atlas.idx])
    r, ahead, side = _in_frame(frame, pos)
    crown = (pos[:, 1] > eye_y + 0.9 * s) & (r < 2.4 * s)
    cheeks = _cheeks(frame, pos)
    if not crown.any() or not cheeks.any():
        raise Skip("the head's colours could not be read")
    hair_c, skin_c = np.median(lab[crown], 0), np.median(lab[cheeks], 0)
    if (np.linalg.norm(hair_c - skin_c) < BARE_SEP
            and (np.linalg.norm(lab[crown] - skin_c, axis=1) < BARE_NEAR).mean() > BARE_SHARE):
        return np.zeros(len(lab), bool)
    eyes = frame_eyes(frame)
    near_eye = np.minimum(np.linalg.norm(pos - eyes[0], axis=1), np.linalg.norm(pos - eyes[1], axis=1)) < EYE_REACH * s
    raw = ((on_head > 0.3) & (np.linalg.norm(lab - hair_c, axis=1) < np.linalg.norm(lab - skin_c, axis=1))
           & ~(near_eye & (lab[:, 0] < FEATURE_L)) & (pos[:, 1] > eye_y - CHIN * s))
    head = np.nonzero(on_head > 0.3)[0]
    sub = head[:: max(1, len(head) // 400000)]
    _, j = cKDTree(pos[sub]).query(pos[head], k=9, distance_upper_bound=0.006 / real)
    ok = j < len(sub)
    vote = np.where(ok, raw[sub[np.minimum(j, len(sub) - 1)]], False).sum(1) / np.maximum(ok.sum(1), 1)
    hair = np.zeros(len(lab), bool)
    hair[head] = vote > 0.5
    return hair


def frame_eyes(frame: headframe.HeadFrame) -> np.ndarray:
    """(2, 3) where the head frame puts the eyes."""
    a, s = np.radians(frame.yaw_deg), frame.spacing
    ahead_v, side_v = np.array([np.sin(a), 0.0, np.cos(a)]), np.array([np.cos(a), 0.0, -np.sin(a)])
    mid = np.array([frame.centre[0], frame.eye_y, frame.centre[1]]) + ahead_v * headframe.BACK * s
    return np.array([mid - side_v * s / 2, mid + side_v * s / 2])


def _cheeks(frame: headframe.HeadFrame, pos: np.ndarray) -> np.ndarray:
    """The texels under the eyes, where the face's own colour is read."""
    s, eye_y = frame.spacing, frame.eye_y
    _, ahead, side = _in_frame(frame, pos)
    return (ahead > 1.0 * s) & (side < 1.2 * s) & (pos[:, 1] < eye_y - 0.35 * s) & (pos[:, 1] > eye_y - 1.5 * s)


def builder_skin(lab: np.ndarray, frame: headframe.HeadFrame, pos: np.ndarray) -> np.ndarray:
    """Per texel: the builder coloured it as the face's skin (lab: the builder's colour per texel)."""
    skin_c = np.median(lab[_cheeks(frame, pos)], 0)
    return (np.linalg.norm(lab[:, 1:] - skin_c[1:], axis=1) < SKIN_AB) & (np.linalg.norm(lab - skin_c, axis=1) < SKIN_LAB)


def _lips(frame: headframe.HeadFrame, pos: np.ndarray) -> np.ndarray:
    _, ahead, side = _in_frame(frame, pos)
    return (ahead > 1.0 * frame.spacing) & (side < LIPS_SIDE * frame.spacing) & ((frame.eye_y - pos[:, 1]) / frame.spacing < LIPS_DOWN)


def neck_cloth(rgb: np.ndarray) -> np.ndarray:
    """Per colour (n, 3): clothing by the pictures' paint, blue or grey (NECK_CLOTH_B, NECK_CLOTH_C)."""
    lab = _lab(rgb)
    return (lab[:, 2] < NECK_CLOTH_B) | ((np.hypot(lab[:, 1], lab[:, 2]) < NECK_CLOTH_C) & (lab[:, 0] > NECK_CLOTH_L))


def neck_weight(atlas: Any, painted: np.ndarray, builder: np.ndarray, frame: headframe.HeadFrame, hair: np.ndarray,
                real: float) -> np.ndarray:
    """Per texel 0..1: how much of the neck's fresh skin paint it takes. The neck is found by its shape: below NECK_FROM,
    outside the face, within NECK_R of the skull's centre line and not facing in towards it, not hair by the hair map
    unless it lies on the neck itself, and not of the crown's hair colour (when the crown has hair). Its colour also rules out clothing: the builder's must be of the skin's hue (it paints dark marks
    onto the neck, which pass; a scarf does not), and the pictures' must not be blue or light grey (a high collar or a
    metal rim the builder coloured as skin). The builder's skin is read over NECK_TOOTH_M, so its torn edge becomes a smooth
    one, and on the lower neck it reaches NECK_DOWN_M further down (neck_down). Read as the share of neck round each
    texel, so the paint fades out towards the face, the hair and the clothing; on the lower neck (NECK_LOW) over
    NECK_EDGE_M only, so the colours under a wide fade (the same torn edge) do not show through it."""
    s, pos = frame.spacing, atlas.pos
    below = (frame.eye_y - pos[:, 1]) / s
    r, _, _ = _in_frame(frame, pos)
    near = np.flatnonzero((below > NECK_FROM - 0.3) & (below < headframe.BELOW_OUT) & (r < (NECK_R + 0.5) * s))
    out = np.zeros(len(pos))
    if not len(near):
        return out
    built = _lab(builder.reshape(-1, 3)[atlas.idx])
    skin_c = np.median(built[_cheeks(frame, pos)], 0)
    # long hair hanging beside the neck: the hair map reads hair down to the chin only, and red or brown hair has the
    # skin's hue; hair's own colour (read on the crown's hair) rules it out, unless the hair map finds the crown bare. A
    # dark mark on the neck as near the hair's colour stays as it was: better than skin painted over hair
    crown = (pos[:, 1] > frame.eye_y + 0.9 * s) & (r < 2.4 * s)
    haired = crown & hair
    hanging = (np.linalg.norm(built - np.median(built[haired], 0), axis=1) < HAIR_LAB
               if haired.sum() > CROWN_HAIR_SHARE * crown.sum() > 0 else np.zeros(len(pos), bool))
    hue = np.degrees(np.arctan2(built[:, 2], built[:, 1]) - np.arctan2(skin_c[2], skin_c[1]))
    skin_hued = ((np.abs((hue + 180) % 360 - 180) < NECK_HUE) & (np.hypot(built[:, 1], built[:, 2]) > NECK_CHROMA * np.hypot(skin_c[1], skin_c[2]))
                 & (np.linalg.norm(built[:, 1:] - skin_c[1:], axis=1) < NECK_AB) & (np.linalg.norm(built - skin_c, axis=1) < NECK_LAB))
    radial = np.stack([pos[:, 0] - frame.centre[0], np.zeros(len(pos)), pos[:, 2] - frame.centre[1]], 1)
    outward = (atlas.nrm * radial).sum(1) / np.maximum(r, 1e-12)
    shape = ((below > NECK_FROM) & (below < headframe.BELOW_OUT) & (r < NECK_R * s) & (outward > NECK_OUT)
             & ~face_core(frame, pos) & (~hair | (r < NECK_HAIR_R * s)) & ~hanging
             & ~neck_cloth(painted.reshape(-1, 3)[atlas.idx]))
    skin_shape = shape & skin_hued
    neck = np.zeros(len(pos), bool)
    tooth = EdgeFade(pos, near, NECK_TOOTH_M / real).share(skin_shape)
    neck[near] = (tooth > 0.5) | (skin_shape[near] & (tooth > NECK_TOOTH_KEEP))    # teeth filled, specks dropped, edges kept
    neck &= shape
    low = face.smoothstep(*NECK_LOW, below[near])
    chroma = lambda lab: np.hypot(lab[:, 1], lab[:, 2])
    plab = _lab(painted.reshape(-1, 3)[atlas.idx])
    strip = ((chroma(built) < NECK_DOWN_C) | (chroma(plab) < NECK_DOWN_C)
             | (np.linalg.norm(plab - np.median(plab[_cheeks(frame, pos)], 0), axis=1) < NECK_LAB))
    neck |= neck_down(pos, neck, shape & strip & (outward > NECK_FOLD_OUT) & (below > NECK_LOW[0]), real)
    wide = face.smoothstep(*NECK_SHARE, EdgeFade(pos, near, NECK_VOTE_M / real).share(neck))
    crisp = face.smoothstep(*NECK_SHARE, EdgeFade(pos, near, NECK_EDGE_M / real).share(neck))
    out[near] = ((wide * (1 - low) + crisp * low) * face.smoothstep(NECK_FROM - 0.1, NECK_FROM + 0.2, below[near])
                 * (1 - face.smoothstep(headframe.BELOW_IN, headframe.BELOW_OUT, below[near])))
    return out


def neck_down(pos: np.ndarray, neck: np.ndarray, may: np.ndarray, real: float) -> np.ndarray:
    """Per texel: of the texels in may, those within NECK_DOWN_M below a neck texel (the nearest one lies above, more up
    than across, so a scarf or a collar beside bare skin is not reached into sideways). The builder's skin ends on the
    lower neck in a torn line of grey teeth, and the painter's picture, laid on its model, tears in the same place; the
    neck paint reaches down over them to where the neck turns in under the collar (may leaves that out)."""
    out = np.zeros(len(pos), bool)
    have, want = np.flatnonzero(neck), np.flatnonzero(may & ~neck)
    if not len(have) or not len(want):
        return out
    d, j = cKDTree(pos[have]).query(pos[want], distance_upper_bound=NECK_DOWN_M / real, workers=-1)
    ok = np.isfinite(d)
    ok[ok] = pos[have[j[ok]], 1] - pos[want[ok], 1] > 0.7 * d[ok]    # over 45 degrees up
    out[want[ok]] = True
    return out


def neck_paint(col: np.ndarray, pos: np.ndarray, weight: np.ndarray, have: np.ndarray, real: float) -> int:
    """The neck (weight per texel) painted with the skin of the texels in have (the face from the cheeks to the jaw, as
    the redraws painted it): each neck texel takes the mean of the nearest skin (NECK_FILL_K points of a NECK_FILL_CELL_M
    grid), so the neck is one smooth skin, shading into the jaw's. col is per texel and changed. Returns the texels
    painted."""
    need = np.flatnonzero(weight > 0.01)
    have = np.flatnonzero(have)
    if not len(need) or len(have) < NECK_FILL_K:
        return 0
    _, first = np.unique(np.floor(pos[have] / (NECK_FILL_CELL_M / real)).astype(np.int64), axis=0, return_index=True)
    sub = have[np.sort(first)]
    skin = col[sub].copy()
    tree = cKDTree(pos[sub])
    k = min(NECK_FILL_K, len(sub))
    for a in range(0, len(need), 1 << 15):              # in parts: (texels, k, 3) for a whole neck is large
        part = need[a:a + (1 << 15)]
        _, j = tree.query(pos[part], k=k, workers=-1)
        fill = skin[j.reshape(len(part), k)].mean(1)
        w = weight[part, None]
        col[part] = col[part] * (1 - w) + fill * w
    return int(len(need))


def flat_weight(atlas: Any, frame: headframe.HeadFrame, region: np.ndarray, skin: np.ndarray, hair: np.ndarray,
                neck: np.ndarray, real: float) -> np.ndarray:
    """Per texel 0..1: how far the normal map goes flat. The skin the bake paints (builder skin in the bake region, not
    hair), read as the share of such skin round each texel so it fades out towards the hair and the clothing; inside the
    face (read the same way, so its sides fade too) only from the nose down (FLAT_FADE), beside it from the ear lobes
    down (FLAT_SIDE_FADE); and the neck as neck_weight paints it."""
    pos = atlas.pos
    below = (frame.eye_y - pos[:, 1]) / frame.spacing
    near = np.flatnonzero(region > 0)
    out = np.zeros(len(pos))
    if len(near):
        fade = EdgeFade(pos, near, NECK_VOTE_M / real)
        baked = (region > 0.5) & skin & ~hair
        share = EdgeFade(pos, near, NECK_TOOTH_M / real).share(baked)
        baked[near] = (share > 0.5) | (baked[near] & (share > NECK_TOOTH_KEEP))     # the seams' own thin lines are filled
        skin_w = face.smoothstep(*NECK_SHARE, fade.share(baked & ~hair))
        in_face = fade.share(face_core(frame, pos))
        b = below[near]
        out[near] = skin_w * (in_face * face.smoothstep(*FLAT_FADE, b) + (1 - in_face) * face.smoothstep(*FLAT_SIDE_FADE, b))
    return np.maximum(out, neck)


def flatten_normal(normal: np.ndarray, atlas: Any, weight: np.ndarray) -> np.ndarray:
    """The tangent-space normal map (S, S, 3, 0..1) turned towards flat by weight (per texel of atlas, whose size may
    differ from the map's)."""
    from scipy.ndimage import grey_dilation  # noqa: PLC0415

    w = np.zeros(atlas.T * atlas.T)
    w[atlas.idx] = weight
    w = w.reshape(atlas.T, atlas.T)
    empty = np.ones(atlas.T * atlas.T, bool)
    empty[atlas.idx] = False
    # a few texels into the empty texture round the islands, so filtering at a seam does not bring the steps back
    w = np.where(empty.reshape(w.shape), grey_dilation(w, size=5), w)
    if normal.shape[0] != atlas.T:
        w = np.asarray(Image.fromarray(w.astype(np.float32), "F").resize(normal.shape[1::-1], Image.BILINEAR), np.float64)
    n = normal * 2.0 - 1.0
    n = n * (1.0 - w[..., None]) + np.array([0.0, 0.0, 1.0]) * w[..., None]
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    return np.where(w[..., None] > 0, (n + 1.0) / 2.0, normal)


def bake_region(atlas: Any, builder: np.ndarray, frame: headframe.HeadFrame, hair: np.ndarray, real: float) -> np.ndarray:
    """Per texel 0..1: what the close-ups may paint. The head, ending just below the chin, and from the mouth down only what
    the builder coloured as skin or hair: clothing that stands up round the chin keeps the painter's paint."""
    s, pos = frame.spacing, atlas.pos
    below = (frame.eye_y - pos[:, 1]) / s
    _, ahead, side = _in_frame(frame, pos)
    lab = _lab(builder.reshape(-1, 3)[atlas.idx])
    skin = builder_skin(lab, frame, pos)
    lips = _lips(frame, pos)
    # the hair map only says nearer hair than skin, which grey cloth is too when the hair is black
    hair_c = np.median(lab[(pos[:, 1] > frame.eye_y + 0.9 * s) & (_in_frame(frame, pos)[0] < 2.4 * s)], 0)
    keep = (below < SKIN_FROM) | skin | (hair & (np.linalg.norm(lab - hair_c, axis=1) < HAIR_LAB)) | lips
    out = headframe.head_region(frame, pos) * (1 - face.smoothstep(NECK_END[0], NECK_END[1], below))
    near = np.nonzero(out > 0)[0]
    if len(near):
        sub = near[:: max(1, len(near) // 400000)]
        _, j = cKDTree(pos[sub]).query(pos[near], k=9, distance_upper_bound=0.008 / real)
        ok = j < len(sub)
        vote = np.where(ok, keep[sub[np.minimum(j, len(sub) - 1)]], False).sum(1) / np.maximum(ok.sum(1), 1)
        out[near] *= vote                  # a short blend where skin meets cloth
    return out


def face_hair_share(mesh: dict[str, np.ndarray], atlas: Any, hair: np.ndarray, frame: headframe.HeadFrame, side: int,
                    size: int = 512) -> float:
    """The share of the face, seen straight on, that hair covers: from just above the eyes to below the mouth and one eye
    spacing either side of the middle (the forehead and a fringe are left out)."""
    s = frame.spacing
    a = np.radians(frame.yaw_deg)
    target = np.array([frame.centre[0] + np.sin(a) * headframe.BACK * s, frame.eye_y - 0.65 * s,
                       frame.centre[1] + np.cos(a) * headframe.BACK * s])
    camera = sp._camera(target, frame.yaw_deg, 2.0 * s, size)
    label = np.zeros(side * side * 3).reshape(-1, 3)
    label[atlas.idx] = hair[:, None]
    raster = sp.Raster(mesh, camera)
    seen = sp.render_colour(raster, label.reshape(side, side, 3), bg=0.0)[..., 0]
    box = np.zeros((size, size), bool)
    box[int(size * (0.5 - 0.85 / 2)):int(size * (0.5 + 0.85 / 2)), :] = True     # eyes + 0.2 to eyes - 1.5 spacings
    mask = raster.mask & box
    return float((seen[mask] > 0.5).mean()) if mask.any() else 1.0


def _feature_mask(marks: dict[str, Any], n: int) -> np.ndarray:
    """Eyes, brows, nose and mouth: face however dark they are."""
    import cv2  # noqa: PLC0415

    eyes, mouth = np.array(marks["eyes"]), np.array(marks["mouth"])
    d = max(float(np.linalg.norm(eyes[0] - eyes[1])), 30.0)
    out = np.zeros((n, n), np.uint8)
    nose = eyes.mean(0) + 0.62 * (mouth - eyes.mean(0))
    shapes = [((e[0], e[1] - 0.10 * d), (0.40, 0.30)) for e in eyes] + [(mouth, (0.42, 0.22)), (nose, (0.24, 0.14))]
    for (x, y), (w, h) in shapes:
        cv2.ellipse(out, (int(x), int(y)), (int(w * d), int(h * d)), 0, 0, 360, 1, -1)
    return out > 0


def marks(picture: np.ndarray) -> dict[str, Any] | None:
    """{eyes (2, 2) left to right, mouth (2)} of the one face in a picture, or None."""
    found = lipmarks.find((np.clip(picture, 0, 1) * 255).astype(np.uint8))
    if found is None:
        return None
    return {"eyes": np.array(sorted(tuple(e) for e in found["eyes"])), "mouth": np.array(found["mouth"])}


def clean_guide(mesh: dict[str, np.ndarray], atlas: Any, painted: np.ndarray, builder: np.ndarray, hair: np.ndarray,
                on_head: np.ndarray, frame: headframe.HeadFrame, pictures: dict[str, HeadPicture], real: float) -> np.ndarray:
    """The painted texture with the head redone like-for-like: hair texels in the pictures' hair colour and painted only by
    a picture's hair, face texels only by its face, and a face texel no picture may paint taking the nearest face."""
    s, eye_y = frame.spacing, frame.eye_y
    built, col = _lab(builder.reshape(-1, 3)[atlas.idx]), painted.reshape(-1, 3)[atlas.idx].copy()
    r, _, _ = _in_frame(frame, atlas.pos)
    crown = (atlas.pos[:, 1] > eye_y + 0.9 * s) & (r < 2.4 * s)
    lab = _lab(col)
    moved = crown & (np.linalg.norm(lab - built, axis=1) > 12)     # crown texels the painter painted
    hair_c = np.median(built[crown], 0)
    want = np.median(lab[moved], 0) if moved.sum() > 20 else hair_c
    lab[hair] = built[hair] + (want - hair_c)
    col = _from_lab(lab)
    covered = np.zeros(len(col))
    head_t = on_head > 0.3                     # the bake region: clothing keeps the painter's paint
    for name in sorted(pictures, key=lambda k: (k != sp.HEAD_VIEW, k)):
        p_ = pictures[name]
        cam, pic, n = p_.camera, p_.picture, p_.camera.size
        subject = face.erode(p_.subject, mv.px(3, n))
        pl = _lab(pic)
        hair_p = subject & ((pl[..., 0] < HAIR_L_DARK) | (np.linalg.norm(pl - want, axis=2) < HAIR_NEAR))
        m = marks(pic)
        if m is not None:
            hair_p &= ~_feature_mask(m, n)
        hair_p &= bool(hair.any())          # a bare head: its hair colour is its skin's, which every picture may paint
        raster = sp.Raster(mesh, cam)
        p, depth = cam.project(atlas.pos)
        xi, yi = np.clip(p[:, 0].astype(int), 0, n - 1), np.clip(p[:, 1].astype(int), 0, n - 1)
        cos = cam.cos_to_camera(atlas.nrm, atlas.pos)
        tol = 2.5 * (cam.scale / n) / np.maximum(np.abs(cos), 0.15)
        seen = ((p[:, 0] >= 0) & (p[:, 0] < n) & (p[:, 1] >= 0) & (p[:, 1] < n) & (depth <= raster.z[yi, xi] + tol)
                & (cos > 0.3) & subject[yi, xi])
        agree = seen & (hair == hair_p[yi, xi])
        w = np.clip(np.where(agree, np.clip(cos, 0, 1) ** 4, 0.0) * on_head / 0.3, 0, 1) * (1 - covered) * head_t
        col = col * (1 - w[:, None]) + sp._sample(pic, p[:, 0], p[:, 1]) * w[:, None]
        covered = np.maximum(covered, w)
    need = np.nonzero(head_t & ~hair & (covered < 0.5))[0]
    have = np.nonzero(head_t & ~hair & (covered > 0.9))[0]
    _fill_nearest(col, atlas.pos, need, have, FACE_FILL_M / real)
    flat = painted.reshape(-1, 3).copy()
    flat[atlas.idx[head_t]] = col[head_t]
    return flat.reshape(painted.shape)


def _fill_nearest(col: np.ndarray, pos: np.ndarray, need: np.ndarray, have: np.ndarray, reach: float) -> int:
    """Each texel in need takes the colour of the nearest one in have, within reach. col is per texel and changed."""
    if not len(need) or not len(have):
        return 0
    sub = have[:: max(1, len(have) // 400000)]
    dist, j = cKDTree(pos[sub]).query(pos[need], k=1, distance_upper_bound=reach)
    ok = np.isfinite(dist)
    col[need[ok]] = col[sub[j[ok]]]
    return int(ok.sum())


def _blend_unseen(col: np.ndarray, base: np.ndarray, pos: np.ndarray, seen: np.ndarray, on_head: np.ndarray,
                  reach: float) -> int:
    """A bare head's gaps: the share of a texel no view saw takes the weighted colour of the skin around it, not the
    nearest texel's, which leaves flat blocks with hard edges on skin that has nothing to hide them. col and base (col
    before any view) are per texel; col is changed. -> the texels filled (under half seen)."""
    need = np.nonzero((on_head > 0.5) & (seen < 1.0))[0]
    have = np.nonzero((on_head > 0.5) & (seen >= 1.0))[0]
    if not len(need) or not len(have):
        return 0
    # the seen skin averaged into cells, every one weighing in: only the nearest texels, or a reach limit, leaves a hard edge
    cell = reach / BLEND_CELLS
    _, of = np.unique(np.floor(pos[have] / cell).astype(np.int64), axis=0, return_inverse=True)
    of = of.reshape(-1)
    count = np.bincount(of)[:, None]
    at_pos = np.stack([np.bincount(of, pos[have, i]) for i in range(3)], 1) / count
    tone = np.stack([np.bincount(of, col[have, i]) for i in range(3)], 1) / count
    around = np.zeros((len(need), 3))
    nearest = np.zeros(len(need))
    for lo in range(0, len(need), 256):         # a chunk at a time, every texel against every cell: small, for memory
        s = slice(lo, lo + 256)
        d2 = cdist(pos[need[s]], at_pos, "sqeuclidean")
        nearest[s] = d2.min(1)
        w = count[:, 0] / (d2 + cell ** 2) ** 3
        around[s] = w @ tone / w.sum(1)[:, None]
    far = np.clip(BLEND_END - np.sqrt(nearest) / reach, 0.0, 1.0)     # fades out, well past any gap on a head
    at = need[far > 0]
    around, far = around[far > 0], far[far > 0]
    fade = (1.0 - seen[at]) * far * np.clip(2.0 * on_head[at] - 1.0, 0.0, 1.0)  # nothing at the region's edge
    col[at] = col[at] + fade[:, None] * (around - base[at])
    return int((seen[at] < 0.5).sum())


# --- the views and their checks --------------------------------------------------------------------------------------


def view_specs(frame: headframe.HeadFrame, pictures: dict[str, HeadPicture]) -> list[ViewSpec]:
    """The close-ups in the order they are drawn. A three-quarter with no head picture turned 30 degrees or more on its
    side is drawn at 45 degrees."""
    yaw = frame.yaw_deg
    front = pictures[sp.HEAD_VIEW]
    size = front.camera.size
    quarters = [(n, p) for n, p in sorted(pictures.items()) if n != sp.HEAD_VIEW][:2]
    specs = [ViewSpec("front", front.camera, "face", placed=front, front=True)]
    turns = [_turn(p.camera, frame) for _, p in quarters]
    eyes = frame_eyes(frame)
    specs += [ViewSpec(n, p.camera, "face", placed=p, eyes=eyes) for n, p in quarters]
    for name, turn in (("quarter_left", 45.0), ("quarter_right", -45.0)):
        if not any(t * turn > 0 and abs(t) >= QUARTER_MIN_TURN for t in turns):
            specs.append(ViewSpec(name, mv.head_camera(frame, yaw + turn, size=size), "face", eyes=eyes))
    facing = ", the face looking towards the {} edge of the picture"
    specs += [ViewSpec("side_left", mv.head_camera(frame, yaw + 90, size=size), "side", facing.format("left")),
              ViewSpec("side_right", mv.head_camera(frame, yaw - 90, size=size), "side", facing.format("right")),
              ViewSpec("back", mv.head_camera(frame, yaw + 180, size=size), "back", ", seen from directly behind"),
              ViewSpec("above", mv.head_camera(frame, yaw + 180, tilt=62.0, size=size, above_eyes=0.6), "back",
                       ", seen from above and behind")]
    return specs


def _turn(camera: face.Camera, frame: headframe.HeadFrame) -> float:
    """Degrees a camera is turned from the face's direction, -180..180."""
    return float((camera.yaw_deg - frame.yaw_deg + 180) % 360 - 180)


def retry_spec(spec: ViewSpec, frame: headframe.HeadFrame, laid: list[float] | None = None) -> ViewSpec | None:
    """A failed three-quarter drawn again at RETRY_TURN on the same side, where the face is less turned and the edit model
    keeps it in place more often; a real view then covers the temple and cheek, not the front's stretched edge. None
    for a view already turned that little, or when a face view laid on that side (laid: their turns) is already near it."""
    turn = _turn(spec.camera, frame)
    if spec.kind != "face" or spec.front or abs(turn) <= RETRY_TURN + 5:
        return None
    if any(t * turn > 0 and abs(abs(t) - RETRY_TURN) < 15 for t in laid or []):
        return None
    camera = mv.head_camera(frame, frame.yaw_deg + np.copysign(RETRY_TURN, turn), size=spec.camera.size)
    return ViewSpec(f"{spec.name}_at{int(RETRY_TURN)}", camera, "face", eyes=frame_eyes(frame))


def check_face(ref: dict[str, Any], got: dict[str, Any] | None, mm: float) -> dict[str, Any]:
    """The redraw's eyes and mouth against ref's; a ref with no mouth (the head frame) is held on the eyes, to its eye_mm."""
    if got is None:
        return {"face_found": False, "ok": False}
    eyes = [round(float(np.linalg.norm(a - b) * mm), 1) for a, b in zip(got["eyes"], ref["eyes"])]
    if ref.get("mouth") is None:
        return {"face_found": True, "eyes_off_mm": eyes, "ok": bool(max(eyes) <= ref.get("eye_mm", EYE_MM))}
    mouth = round(float(np.linalg.norm(got["mouth"] - ref["mouth"]) * mm), 1)
    return {"face_found": True, "eyes_off_mm": eyes, "mouth_off_mm": mouth, "ok": bool(max(eyes) <= EYE_MM and mouth <= MOUTH_MM)}


def head_match(picture: np.ndarray, guide: np.ndarray, head_px: np.ndarray) -> float | None:
    """How closely the redraw's head follows the render's broad light and dark (correlation of blurred lightness over the
    head's pixels). The outline check passes a side view that turned the head round while the shoulders stayed put,
    which would lay the face over the back of the hair. None when the render's head is too even to say."""
    import cv2  # noqa: PLC0415

    n = HEAD_MATCH_SIZE

    def light(img: np.ndarray) -> np.ndarray:
        small = cv2.resize(np.clip(img, 0, 1).astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2LAB)[..., 0], (0, 0), HEAD_MATCH_BLUR)

    m = cv2.resize(head_px.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA) > 0.5
    if m.sum() < 200:
        return None
    a, b = light(guide)[m], light(picture)[m]
    if a.std() < HEAD_MATCH_EVEN:
        return None
    if b.std() < 1.0:                   # a flat redraw where the render has a head follows none of it
        return 0.0
    return round(float(np.corrcoef(a, b)[0, 1]), 3)


def check_outline(picture: np.ndarray, guide_mask: np.ndarray, near: np.ndarray | None = None,
                  mm_per_px: float | None = None) -> dict[str, Any]:
    """How well the redraw keeps the render's outline. Given near (the head's pixels, at the guide's size) and the
    guide's mm_per_px it is read only within SIDE_OUTLINE_MM of them, on the head, neck and shoulders: a hand or weapon
    further out is not the head's."""
    full = guide_mask.shape[0]
    picture, guide_mask = mv.at_check_size(picture), mv.at_check_size(guide_mask)
    got = mv.redraw_mask(picture, guide_mask)
    near = mv.at_check_size(near) if near is not None else None
    if near is not None and near.any():
        import cv2  # noqa: PLC0415

        assert mm_per_px is not None, "the zone round the head is in millimetres"
        r = SIDE_OUTLINE_MM / (mm_per_px * full / guide_mask.shape[0])
        zone = cv2.distanceTransform((~near).astype(np.uint8), cv2.DIST_L2, 5) <= r
        got, guide_mask = got & zone, guide_mask & zone
    outline = round(sp.iou(got, guide_mask), 4)
    return {"outline": outline, "ok": bool(outline >= mv.MIN_OUTLINE)}


def line_up(picture: np.ndarray, render: mv.Render) -> tuple[np.ndarray, dict[str, Any]] | None:
    """The redraw scaled and moved onto the render it was drawn from, when the edit model framed it a little larger or
    smaller (it sometimes redraws the head up to a tenth larger and higher). Found on the whole figure's detail (hair,
    clothing and outline as well as the face), so the face is still checked on its own afterwards. None when the two
    do not match well enough to say, or when the redraw already sits where the render does."""
    a = face.align(picture, render.image, render.mask, scales=LINE_UP_SCALES, max_aspect=LINE_UP_ASPECT)
    if a["score"] < LINE_UP_MIN:
        return None
    if max(abs(a["sx"] - 1), abs(a["sy"] - 1)) < 0.005 and np.hypot(a["tx"], a["ty"]) < 1.5 * picture.shape[0] / mv.SIZE:
        return None
    fit = {k: a[k] for k in ("sx", "sy", "tx", "ty", "score")}
    return np.clip(face.apply_alignment(picture, a), 0, 1), fit


def shift_face(picture: np.ndarray, got: dict[str, Any], ref: dict[str, Any], mm: float
               ) -> tuple[np.ndarray, dict[str, Any]] | None:
    """A front redraw that drew the face whole but a few millimetres off (eyes and mouth off by the same amount), with
    the eyes, nose and mouth moved onto ref's, fading out before the chin, jaw and brow line, so the head's outline
    stays where the redraw drew it. None when the face is further off than FACE_SHIFT_MAX, or its marks disagree on the
    move (a face drawn differently, not moved)."""
    import cv2  # noqa: PLC0415

    src = np.vstack([got["eyes"], got["mouth"][None]])
    dst = np.vstack([ref["eyes"], ref["mouth"][None]])
    move = (dst - src).mean(0)
    left = np.linalg.norm(dst - src - move, axis=1) * mm
    span = float(np.linalg.norm(dst[1] - dst[0]))
    if (np.linalg.norm(move) > FACE_SHIFT_MAX * span or max(left[:2]) > FACE_SHIFT_LEFT * EYE_MM
            or left[2] > FACE_SHIFT_LEFT * MOUTH_MM):
        return None
    h, w = picture.shape[:2]
    core = np.ones((h, w), np.uint8)
    cv2.fillPoly(core, [np.round(dst).astype(np.int32)], 0)
    far = cv2.distanceTransform(core, cv2.DIST_L2, 5)
    weight = 1.0 - face.smoothstep(FACE_SHIFT_HOLD * span, FACE_SHIFT_FADE * span, far)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    moved = cv2.remap(picture.astype(np.float32), xs - (move[0] * weight).astype(np.float32),
                      ys - (move[1] * weight).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.clip(moved, 0, 1).astype(picture.dtype), {"dx_mm": round(float(move[0] * mm), 1), "dy_mm": round(float(move[1] * mm), 1)}


def hold_face(refs: dict[str, dict[str, Any]], got: dict[str, Any] | None, mm: float) -> dict[str, Any]:
    """check_face against each face it may hold (the placed head picture, the render it was drawn from): it passes on
    the first it holds, else the record of the nearest is kept."""
    best: dict[str, Any] | None = None
    for name, ref in refs.items():
        r = {**check_face(ref, got, mm), "held_to": name}
        if r["ok"]:
            return r
        if best is None or _miss(r) < _miss(best):
            best = r
    return best if best is not None else check_face({}, None, mm)


def _face_moved(picture: np.ndarray, got: dict[str, Any], result: dict[str, Any], refs: dict[str, dict[str, Any]],
                render: mv.Render) -> tuple[np.ndarray, dict[str, Any]] | None:
    """A failed front redraw (got: its marks) with its face moved onto the face it may hold that needs the smallest
    move (shift_face), found and checked again, and its outline no further from the render's than before; None when no
    move holds."""
    mm = render.mm_per_px
    tried = []
    for name, ref in refs.items():
        moved = shift_face(picture, got, ref, mm)
        if moved is not None:
            tried.append((np.hypot(moved[1]["dx_mm"], moved[1]["dy_mm"]), name, moved))
    for _, name, (img, info) in sorted(tried, key=lambda t: t[0]):
        again = hold_face({name: refs[name]}, marks(img), mm)
        if not again["ok"]:
            continue
        before, after = check_outline(picture, render.mask)["outline"], check_outline(img, render.mask)["outline"]
        if after < before - FACE_SHIFT_OUTLINE:
            continue
        kept = ("eyes_off_mm", "mouth_off_mm", "held_to", "lined_up", "outline")
        return img, {**again, "face_moved": {**info, "outline": [before, after]},
                     "before": {k: result[k] for k in kept if k in result}}
    return None


def _miss(r: dict[str, Any]) -> float:
    if not r.get("face_found"):
        return float("inf")
    return max(max(r["eyes_off_mm"]) / EYE_MM, r.get("mouth_off_mm", 0.0) / MOUTH_MM)


async def draw_view(spec: ViewSpec, render: mv.Render, draw: Draw, hair_note: str,
                    head_px: np.ndarray | None = None) -> tuple[np.ndarray | None, list[dict[str, Any]]]:
    """Redraw one view, a second seed after a failed check. The front and three-quarters are held to the eyes and mouth
    of the head picture as the painter placed it, or of the render of the model they were drawn from: the paint's face
    can sit a few millimetres from the picture's, and a redraw that keeps the render's face lays it back where the
    render had it. A redraw that holds neither is lined up to the render (line_up) and checked again. When neither
    shows a face, a three-quarter is held to its outline and, when the finder reads a face on it, to the head frame's
    eyes (to FRAME_EYE_MM); the front cannot be checked then.
    The others are held to their outline (a side view's on the head and shoulders only) and, given the head's pixels,
    to the head's light and dark (head_match)."""
    prompt = mv.head_prompt(spec.kind, hair_note, spec.where)
    refs: dict[str, dict[str, Any]] = {}
    if spec.kind == "face":
        placed = marks(spec.placed.picture) if spec.placed is not None else None
        drawn_from = marks(render.image)
        refs = {k: m for k, m in (("head picture", placed), ("render", drawn_from)) if m is not None}
        if not refs and not spec.front and spec.eyes is not None:
            # long hair can hide the face from the finder on the render; the outline alone does not test the face
            p, _ = spec.camera.project(spec.eyes)
            refs = {"head frame": {"eyes": np.array(sorted(tuple(e) for e in p[:, :2])), "mouth": None, "eye_mm": FRAME_EYE_MM}}
    tries: list[dict[str, Any]] = []
    for seed in mv.SEEDS:
        started = time.monotonic()
        picture = await draw(spec.name, render, prompt, seed)
        lined = None
        outline = check_outline(picture, render.mask) if "head frame" in refs else None
        if outline is not None and not outline["ok"]:
            result = outline                    # the head frame's eyes are a loose hold: the outline must pass too
        elif refs:
            found = marks(picture)
            result = hold_face(refs, found, render.mm_per_px)
            if outline is not None and not result.get("face_found"):
                result = {**outline, "face_found": False}   # hidden from the finder as on the render: the outline decides
            elif outline is not None:
                result["outline"] = outline["outline"]
            if not result["ok"] and result.get("face_found"):
                moved = await asyncio.to_thread(line_up, picture, render)
                if moved is not None:
                    again = hold_face(refs, marks(moved[0]), render.mm_per_px)
                    again["lined_up"] = moved[1]
                    if outline is not None:
                        again["outline"] = outline["outline"]
                    if again["ok"]:
                        picture, result = moved[0], again
                    else:
                        result["lined_up"] = {**moved[1], "ok": False}
                        lined = moved[0]                # a reframed redraw is moved as lined up, not as drawn
            if not result["ok"] and result.get("face_found") and spec.front:
                base = lined if lined is not None else picture
                base_marks = marks(base) if lined is not None else found
                face_moved = (await asyncio.to_thread(_face_moved, base, base_marks, result, refs, render)
                              if base_marks is not None else None)
                if face_moved is not None:
                    picture, result = face_moved
                    if lined is not None:               # laid as lined up, then moved
                        result["lined_up"] = {**result["before"]["lined_up"], "ok": True}
        elif spec.front:
            result = {"ok": False, "why": "no face to compare with"}
        else:
            near = head_px if spec.kind == "side" else None     # back and above keep the whole outline: no hand to drop
            result = check_outline(picture, render.mask, near, render.mm_per_px)
            if head_px is not None and result["ok"]:
                match = head_match(picture, render.image, head_px)
                result["head_match"] = match            # None: the head is too even to judge, the outline decides
                if match is not None:
                    result["ok"] = match >= HEAD_MATCH_MIN
        tries.append({"seed": seed, "seconds": round(time.monotonic() - started, 1), **result})
        if result["ok"]:
            return picture, tries
    return None, tries


def face_core(frame: headframe.HeadFrame, pos: np.ndarray) -> np.ndarray:
    """Per point: on the face (FACE_CORE), where the redraws paint as drawn."""
    s = frame.spacing
    _, ahead, side = _in_frame(frame, pos)
    a, w, d = FACE_CORE
    return (ahead > a * s) & (side < w * s) & ((frame.eye_y - pos[:, 1]) < d * s)


def same_kind(picture: np.ndarray, subject: np.ndarray, hair_px: np.ndarray, check_px: np.ndarray, face_px: np.ndarray,
              skin_ref: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
    """The redraw's pixels that may paint where the kind is checked (check_px: the neck, ears and the sides and back of
    the head): skin where the model has skin, hair where it has hair. The edit model draws its own collar up the neck,
    hair down over it and the background beside an ear the model has, and laid on the model's skin those paint bands of
    cloth and hair and pale patches. Skin is read as near the redraw's own face colour (its face pixels, else skin_ref,
    read from an earlier view; face_px: the face's skin in this view), hair as dark or near the redraw's own hair.
    Returns (the pixels kept, the skin colour)."""
    lab = _lab(picture)
    n = picture.shape[0]
    least = KIND_MIN_PX * (n / mv.SIZE) ** 2
    face_skin = subject & face_px
    if face_skin.sum() >= least:
        skin_ref = np.median(lab[face_skin], 0)
    dark = lab[..., 0] < HAIR_L_DARK
    hair_sel = hair_px & subject         # the redraw's own hair colour, however light (blonde, red, white)
    hairlike = dark | (np.linalg.norm(lab - np.median(lab[hair_sel], 0), axis=2) < HAIR_NEAR if hair_sel.sum() >= least / 4
                       else False)
    if skin_ref is None:
        skinlike = np.ones_like(dark)
    else:
        skinlike = ((np.linalg.norm(lab[..., 1:] - skin_ref[1:], axis=2) < SKIN_AB)
                    & (np.linalg.norm(lab - skin_ref, axis=2) < SKIN_LAB))
    wrong = check_px & subject & np.where(hair_px, ~hairlike, ~skinlike)
    return ~wrong, skin_ref


def match_hair(redraw: np.ndarray, guide: np.ndarray, hair_px: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """The redraw's hair moved to the colour the model's head already has, read where this view overlaps earlier ones."""
    import cv2  # noqa: PLC0415

    lr, lg = _lab(redraw), _lab(guide)
    sel = hair_px & (covered > 0.8)
    n = hair_px.shape[0]
    if sel.sum() < 800 * (max(n, mv.SIZE) / mv.SIZE) ** 2:
        return redraw
    off = np.median(lg[sel] - lr[sel], 0)
    off *= min(1.0, 20.0 / max(float(np.linalg.norm(off)), 1e-6))
    soft = cv2.GaussianBlur(hair_px.astype(np.float32), (0, 0), 2.0 * max(n, mv.SIZE) / mv.SIZE)[..., None]
    return _from_lab(lr + off * soft)


class EdgeFade:
    """Per head texel 0..1: how far inside what a view sees (or inside a set of texels) it is, read from its neighbours
    within about FADE_REACH_M. Hanging hair hides the temple from a view triangle by triangle, so a weight cut off where
    the view stops seeing ends in a jagged edge; faded over the neighbours, the views beside it take over smoothly. The
    neighbours are read on a grid of the head's texels, so the reach is the same at every texture size."""

    def __init__(self, pos: np.ndarray, head: np.ndarray, reach: float):
        self.head = head
        cell = reach / np.sqrt(FADE_K / np.pi)         # FADE_K grid points on the surface fill a disc of radius reach
        _, first = np.unique(np.floor(pos[head] / cell).astype(np.int64), axis=0, return_index=True)
        self.sub = head[np.sort(first)]
        tree = cKDTree(pos[self.sub])
        k = min(FADE_K, len(self.sub))
        self.j = np.empty((len(head), k), np.int32)
        self.ok = np.empty((len(head), k), bool)
        for a in range(0, len(head), 1 << 18):         # in parts: the distances of a whole head are large
            _, j = tree.query(pos[head[a:a + (1 << 18)]], k=k, distance_upper_bound=1.5 * reach, workers=-1)
            j = j.reshape(-1, k)
            self.ok[a:a + len(j)] = j < len(self.sub)
            self.j[a:a + len(j)] = np.where(j < len(self.sub), j, 0)

    def share(self, on: np.ndarray) -> np.ndarray:
        """Per head texel: the share of its neighbours that are on (per texel, bool)."""
        return np.where(self.ok, on[self.sub][self.j], False).sum(1) / np.maximum(self.ok.sum(1), 1)

    def inside(self, w: np.ndarray) -> np.ndarray:
        """Per head texel: 0 at the edge of what a view with weights w (per texel) sees, 1 at FADE_REACH_M inside."""
        return face.smoothstep(0.5, 1.0, self.share(w > 0))


def _render_scalar(ras: sp.Raster, tex: np.ndarray) -> np.ndarray:
    """Render a 1-channel (H, W) texture onto `ras` with background 0.0."""
    img = np.zeros(ras.mask.shape, dtype=np.float64)
    if np.any(ras.mask):
        uv = ras.uv[ras.mask] * tex.shape[0]
        img[ras.mask] = sp._sample(tex, uv[:, 0], uv[:, 1])[:, 0]
    return img


async def bake(mesh: dict[str, np.ndarray], atlas: Any, base: np.ndarray, hair: np.ndarray, frame: headframe.HeadFrame,
               specs: list[ViewSpec], draw: Draw, folder: Path | None = None,
               region: np.ndarray | None = None, neck: np.ndarray | None = None,
               skin: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Draw the views in order, each from the texture that shows the earlier ones, lay them on the head of `base` and fill
    what none sees. Given skin (per texel: the builder coloured it as skin), outside the face a view paints only skin on
    skin and hair on hair (same_kind); given neck (neck_weight), the neck is painted afresh (neck_paint). Returns the
    texture and the record; raises Skip when the front fails twice."""
    side = base.shape[0]
    on_head = headframe.head_region(frame, atlas.pos) if region is None else region
    down = mv.Laydown(atlas, power=POWER, edge_px=mv.px(2, specs[0].camera.size))
    hair_tex = np.zeros((side, side), dtype=np.float64)
    hair_tex.ravel()[atlas.idx] = hair
    work = base.copy()
    work_flat = work.reshape(-1, 3)
    head_idx = np.flatnonzero(on_head > 0)
    head_atlas_idx = atlas.idx[head_idx]
    head_base = work_flat[head_atlas_idx].copy()
    head_region = on_head[head_idx]
    cov_tex = np.zeros((side, side), dtype=np.float64)
    cov_flat = cov_tex.ravel()
    record: dict[str, Any] = {}
    front_laid: tuple[mv.Render, np.ndarray, np.ndarray] | None = None
    fade: EdgeFade | None = None

    def show() -> None:
        """The views laid so far onto the head of work, and their cover into cov_tex."""
        head_w = down.wsum[head_idx]
        head_cov = np.clip(head_w / FULL_AT, 0, 1) * head_region
        colour = down.acc[head_idx] / np.maximum(head_w, 1e-12)[:, None]
        work_flat[head_atlas_idx] = head_base * (1.0 - head_cov[:, None]) + colour * head_cov[:, None]
        cov_flat[head_atlas_idx] = head_cov

    def claim(camera: face.Camera) -> None:
        """A three-quarter that failed leaves the front and side views to meet with nothing between them, and they
        disagree there (the front draws hair falling over the temple, the side bare skin). The front is laid again over
        what that view would have painted, so as far as the front sees, the head looks as the front drew it."""
        nonlocal fade
        fade = fade or EdgeFade(atlas.pos, head_idx, FADE_REACH_M / real_scale(mesh))
        render, picture, mask = front_laid
        edge = fade
        # what the failed view would have painted, of the builder's skin only: the front sees the hair beside it edge on
        share = (GAP_CLAIM * face.smoothstep(0.3, 0.7, camera.cos_to_camera(atlas.nrm[head_idx], atlas.pos[head_idx]))
                 * edge.share(~hair))

        def soften(w: np.ndarray) -> np.ndarray:
            out = np.zeros(len(w))
            out[head_idx] = share * edge.inside(w)
            return out

        down.add(render, picture, mask, soften=soften, power=GAP_POWER)
        show()

    def head_px(render: mv.Render) -> np.ndarray:
        return render.mask & (_render_scalar(render.raster, region_tex) > 0.5)

    region_tex = np.zeros((side, side), dtype=np.float64)
    region_tex.ravel()[atlas.idx] = on_head
    check_tex = np.zeros((side, side), dtype=np.float64)
    face_tex = np.zeros((side, side), dtype=np.float64)
    if skin is not None:                    # a helmet or hat is neither, and takes the redraws as they are
        core = face_core(frame, atlas.pos)
        check_tex.ravel()[atlas.idx] = ~core & (hair | skin)
        face_tex.ravel()[atlas.idx] = core & skin & ~hair
    skin_ref: np.ndarray | None = None      # the redraws' skin colour, for a view that shows no face
    async def attempt(spec: ViewSpec) -> tuple[np.ndarray | None, mv.Render]:
        render = await asyncio.to_thread(mv.render_view, mesh, work, spec.camera)
        picture, tries = await draw_view(spec, render, draw, "The hair is the same colour all over, smooth, with fine strands." if hair.any() else "",
                                         head_px=None if spec.kind == "face" else await asyncio.to_thread(head_px, render))
        record[spec.name] = {"tries": tries, "used": tries[-1]["seed"] if picture is not None else None}
        return picture, render

    laid_turns: list[float] = []            # the turns of the three-quarters laid so far
    for planned in specs:
        picture, render = await attempt(planned)
        spec = planned
        if picture is None and (again := retry_spec(planned, frame, laid_turns)) is not None:
            record[planned.name]["retried_as"] = again.name
            picture, render = await attempt(again)
            spec = again
        if picture is None:
            if planned.front:
                raise Skip(FRONT_FAILED)
            side_laid = any(t * _turn(planned.camera, frame) > 0 for t in laid_turns)
            if planned.kind == "face" and front_laid is not None and not side_laid:   # a laid quarter beats the front there
                await asyncio.to_thread(claim, planned.camera)
                record[planned.name]["front_claims"] = True
            continue
        if folder is not None:
            await asyncio.to_thread(face.save_rgb, picture, folder / f"used_{spec.name}.png")

        def lay() -> None:
            nonlocal picture, front_laid, skin_ref
            hair_px = render.mask & (_render_scalar(render.raster, hair_tex) > 0.5)
            if not spec.front:
                cov_px = _render_scalar(render.raster, cov_tex)
                picture = match_hair(picture, render.image, hair_px, cov_px)
            mask = mv.cutout(picture, render.mask)
            check_px = mask & (_render_scalar(render.raster, check_tex * region_tex) > 0.5)
            face_px = mask & (_render_scalar(render.raster, face_tex * region_tex) > 0.5)
            keep, skin_ref = same_kind(picture, mask, hair_px, check_px, face_px, skin_ref)
            record[spec.name]["other_kind"] = round(float((check_px & ~keep).sum() / max(int(check_px.sum()), 1)), 3)
            mask &= keep
            down.add(render, picture, mask)
            if spec.front:
                front_laid = (render, picture, mask)
            show()

        await asyncio.to_thread(lay)
        if spec.kind == "face" and not spec.front:
            laid_turns.append(_turn(spec.camera, frame))

    def fill() -> tuple[np.ndarray, int, int]:
        col = work_flat[atlas.idx]
        seen = np.clip(down.wsum / FULL_AT, 0, 1)
        n = 0
        if not hair.any():
            base_col = base.reshape(-1, 3)[atlas.idx]
            n = _blend_unseen(col, base_col, atlas.pos, seen, on_head, FILL_REACH_M / real_scale(mesh))
        for kind in (hair, ~hair) if hair.any() else ():   # skin from skin, hair from hair: an unseen ear takes no hair
            need = np.nonzero((on_head > 0.5) & (seen < 0.5) & kind)[0]
            have = np.nonzero((on_head > 0.5) & (seen >= 1.0) & kind)[0]
            n += _fill_nearest(col, atlas.pos, need, have, FILL_REACH_M / real_scale(mesh))
        necked = 0
        if neck is not None:
            below = (frame.eye_y - atlas.pos[:, 1]) / frame.spacing
            jaw = (face_core(frame, atlas.pos) & ~hair & (seen >= 1.0) & (below > 0.8) & ~_lips(frame, atlas.pos)
                   & (on_head > 0.5))
            necked = neck_paint(col, atlas.pos, neck, jaw, real_scale(mesh))
            work_flat[atlas.idx] = col          # the neck reaches past the bake region (a mark the builder left on it)
        else:
            work_flat[head_atlas_idx] = col[head_idx]
        return work, n, necked

    out, filled, necked = await asyncio.to_thread(fill)
    return out, {"views": record, "texels_filled": filled, "neck_painted": necked}


def prepare(mesh: dict[str, np.ndarray], painted: np.ndarray, builder: np.ndarray, views: list[Any],
            size: int = mv.SIZE) -> dict[str, Any]:
    """Everything before the first redraw: the frame, the hair map, the skip rule and the clean guide."""
    frame, pictures = placed_pictures(mesh, views, size)
    atlas = sp.Atlas(mesh, painted.shape[0])
    real = real_scale(mesh)
    on_head = headframe.head_region(frame, atlas.pos)
    hair = hair_texels(atlas, builder, frame, on_head, real)
    share = face_hair_share(mesh, atlas, hair, frame, painted.shape[0])
    out = {"frame": frame, "pictures": pictures, "atlas": atlas, "hair": hair, "share": share}
    if share > HAIR_OVER_FACE_MAX:
        return out
    out["region"] = bake_region(atlas, builder, frame, hair, real)
    out["guide"] = clean_guide(mesh, atlas, painted, builder, hair, out["region"], frame, pictures, real)
    out["neck"] = neck_weight(atlas, painted, builder, frame, hair, real)
    out["skin"] = builder_skin(_lab(builder.reshape(-1, 3)[atlas.idx]), frame, atlas.pos)
    return out


async def run(sc: Any, glb: Path, current: dict[str, Path], builder: Path | None,
              kept: dict[str, Any]) -> tuple[dict[str, Path], headframe.HeadFrame | None]:
    """The clean-up's pass. Returns the maps (base colour replaced when the bake applied) and the head's frame when it did,
    which keep_head needs. Never fails the step: a failure or a skip leaves the painter's head."""
    from .jobs import JobCancelled
    from .stages import face_detail

    started = time.time()
    record: dict[str, Any] = {"applied": False}

    def done(reason: str | None = None) -> tuple[dict[str, Path], None]:
        record.update(seconds=round(time.time() - started, 1), **({"reason": reason} if reason else {}))
        sc.set_metrics(head_bake=record)
        return current, None

    base = current.get("base_color")
    if base is None or builder is None:
        return done("no builder colour to read the hair from")
    if not kept.get("views"):
        return done("no pictures were painted")
    cut = sc.lineage_file("cutout", ("concept",))
    if cut is None:
        return done("no step 1 picture")
    folder = sc.dir / "headbake"
    folder.mkdir(parents=True, exist_ok=True)
    size = mv.HIRES_HEAD_SIZE if mv.wants_hires(sc) else mv.SIZE
    record["redraw_size"] = size
    token = facemarks.use_local()       # the eyes and mouth are read on the processor, as the paint reads them
    try:
        def load() -> tuple[Any, ...]:
            mesh = face.load_mesh(glb)
            if mesh is None:
                raise Skip("the model has no texture layout")
            with Image.open(cut) as im:
                head = mv.head_picture(im)
            face.save_rgb(head, folder / "head.png")
            return mesh, prepare(mesh, face.read_rgb(base), face.read_rgb(builder, Image.open(base).width), kept["views"], size)

        mesh, p = await asyncio.to_thread(load)
        record["face_hair_share"] = round(p["share"], 3)
        if p["share"] > HAIR_OVER_FACE_MAX:
            return done(HAIR_OVER_FACE)
        inst = await face_detail.live_image_instance(sc)
        if inst is None:
            return done("no card to draw on")
        client = sc.client(inst)

        async def draw(name: str, render: mv.Render, prompt: str, seed: int) -> np.ndarray:
            guide_png = folder / f"guide_{name}.png"
            await asyncio.to_thread(face.save_rgb, render.image, guide_png)

            def on_poll(elapsed: float) -> None:
                sc.ctx.progress(None, f"Redrawing the head on {inst}: {name}, {int(elapsed)} s")
                sc.ctx.check_cancelled()

            path = await mv.redraw(client, guide_png, folder / f"redraw_{name}_s{seed}.png", prompt=prompt, seed=seed,
                                   prefix=sc.prefix(f"head_{name}_s{seed}"), staged=f"vgac_{sc.version.id[:8]}_head_{name}",
                                   head_png=None if "do not draw a face" in prompt else folder / "head.png",
                                   size=render.camera.size, timeout=sc.settings.job_timeout_seconds, on_poll=on_poll)
            return await asyncio.to_thread(face.read_rgb, path, render.camera.size)

        out, info = await bake(mesh, p["atlas"], p["guide"], p["hair"], p["frame"],
                               view_specs(p["frame"], p["pictures"]), draw, folder, region=p["region"],
                               neck=p["neck"], skin=p["skin"])
        record.update(info, applied=True)
        dest = folder / "base_color.png"
        await asyncio.to_thread(face.save_rgb, out, dest)
        await asyncio.to_thread(imaging.glb_replace_images, glb, base_color=dest)
        sc.register("base_color", dest)
        maps = {**current, "base_color": dest}
        if current.get("normal") is not None:
            def flatten() -> tuple[Path, int]:
                w = flat_weight(p["atlas"], p["frame"], p["region"], p["skin"], p["hair"], p["neck"], real_scale(mesh))
                to = folder / "normal.png"
                face.save_rgb(flatten_normal(face.read_rgb(current["normal"]), p["atlas"], w), to)
                return to, int((w > 0.01).sum())

            try:    # the colour is already in the model: a failure here leaves the builder's normal map, not the old head
                flat_png, record["normal_flattened"] = await asyncio.to_thread(flatten)
                if await asyncio.to_thread(imaging.glb_replace_images, glb, normal=flat_png):
                    sc.register("normal", flat_png)
                    maps["normal"] = flat_png
                else:               # the model carries no normal map (a look without one)
                    record["normal_flattened"] = 0
            except Exception as e:  # noqa: BLE001
                record["normal_flattened"] = f"failed: {str(e)[:200]}"
        done()
        return maps, p["frame"]
    except Skip as e:
        return done(str(e))
    except (JobCancelled, asyncio.CancelledError):
        raise
    except Exception as e:  # noqa: BLE001  (the pass never fails a run: the colour stays as it was)
        return done(f"failed: {str(e)[:200]}")
    finally:
        facemarks.done_local(token)


def blend_head(mesh: dict[str, np.ndarray], frame: headframe.HeadFrame, baked: np.ndarray, painted: np.ndarray) -> np.ndarray:
    """`painted` with the head of `baked` kept: both on the same layout."""
    atlas = sp.Atlas(mesh, painted.shape[0])
    w = headframe.head_region(frame, atlas.pos)[:, None]
    flat = painted.reshape(-1, 3).copy()
    flat[atlas.idx] = flat[atlas.idx] * (1 - w) + baked.reshape(-1, 3)[atlas.idx] * w
    return flat.reshape(painted.shape)


async def keep_head(glb: Path, relaid: Path, repainted: Path, frame: headframe.HeadFrame) -> None:
    """When the texture is laid out again and the pictures painted again onto it, the head keeps the baked paint the new
    layout carried across. Changes `repainted` and the model's picture in place."""
    def work() -> None:
        mesh = face.load_mesh(glb)
        out = face.read_rgb(repainted)
        face.save_rgb(blend_head(mesh, frame, face.read_rgb(relaid, out.shape[0]), out), repainted)

    await asyncio.to_thread(work)
    await asyncio.to_thread(imaging.glb_replace_images, glb, base_color=repainted)
