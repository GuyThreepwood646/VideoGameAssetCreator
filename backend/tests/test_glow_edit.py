"""The glow map's light test by the picture editor (vgac/glow_edit.py): what counts as lit, where it lands on the model, and that
without an answer the glow map is the one made before the test existed."""
import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from vgac import face, glow, glow_edit, imaging, srcproject
from vgac.comfy import ComfyError, ComfyStalled
from vgac.jobs import JobCancelled
from vgac.stages import face_detail, prep

S = glow_edit.SIDE
LAMP = (slice(300, 400), slice(300, 400))
PAINT = (slice(300, 400), slice(600, 700))


def _drawings(lamp=LAMP):
    """A grey object with a lit part and a pale painted part, and its night and lights-off drawings."""
    pic = np.full((S, S, 3), 0.4, np.float32)
    pic[lamp], pic[PAINT] = (1.0, 0.9, 0.6), (0.95, 0.95, 0.95)
    night = np.full_like(pic, 0.03)
    night[lamp] = (1.0, 0.9, 0.6)
    off = pic.copy()
    off[lamp] = 0.15
    return pic, night, off


def test_lit_is_bright_at_night_and_dark_with_the_lights_off():
    pic, night, off = _drawings()
    obj = np.ones((S, S), bool)
    lit, bright = glow_edit.lit_once(pic, night, off, obj)
    assert lit[350, 350] and not lit[350, 650] and not lit[50, 50]
    night[PAINT] = 0.9                                                  # a drawing that keeps pale paint bright at night
    lit, bright = glow_edit.lit_once(pic, night, off, obj)
    assert bright[350, 650] and not lit[350, 650] and lit[350, 350]
    assert not glow_edit.lit_once(pic, np.zeros_like(pic), off, obj)[0].any()    # dark at night
    assert not glow_edit.lit_once(pic, night, pic, obj)[0].any()                 # unchanged with the lights off
    assert not glow_edit.lit_once(pic, night, off, np.zeros_like(obj))[0].any()  # off the object


def test_a_lights_off_drawing_that_dims_everything_is_no_proof():
    pic, night, _ = _drawings()
    night[PAINT] = 0.9
    assert not glow_edit.lit_once(pic, night, pic * 0.3, np.ones((S, S), bool))[0].any()


def test_a_coloured_light_counts_when_its_colour_goes():
    pic, night, off = _drawings()
    pic[LAMP], night[LAMP], off[LAMP] = (0.2, 0.9, 0.9), (0.2, 0.9, 0.9), (0.5, 0.55, 0.55)
    assert glow_edit.lit_once(pic, night, off, np.ones((S, S), bool))[0][350, 350]
    off[LAMP] = (0.1, 0.65, 0.65)      # darker, its colour kept
    assert not glow_edit.lit_once(pic, night, off, np.ones((S, S), bool))[0][350, 350]


def test_the_picture_keeps_its_background_only_when_it_is_the_cut_outs(tmp_path):
    rng = np.random.default_rng(0).integers(0, 255, (80, 40, 3), np.uint8)
    cut = np.dstack([rng, np.zeros((80, 40), np.uint8)])
    cut[20:60, 10:30, 3] = 255
    Image.fromarray(cut, "RGBA").save(tmp_path / "c.png")
    Image.fromarray(rng, "RGB").save(tmp_path / "same.png")
    Image.fromarray(255 - rng, "RGB").save(tmp_path / "other.png")
    pic, obj = glow_edit.stage_picture(tmp_path / "same.png", tmp_path / "c.png", tmp_path / "o.png")
    assert pic.shape == (S, S, 3) and obj.sum() == 40 * 20
    x0, y0 = (S - 40) // 2, (S - 80) // 2
    assert np.array_equal(np.round(pic[y0:y0 + 80, x0:x0 + 40] * 255).astype(np.uint8), rng)
    grey = glow_edit.stage_picture(tmp_path / "other.png", tmp_path / "c.png", tmp_path / "o.png")[0]
    assert np.allclose(grey[y0 + 2, x0 + 2] * 255, glow_edit.BACK)      # the cut-out on grey instead


# --- a stage with a card ----------------------------------------------------------------------------------------------


class Client:
    name = "b"

    def __init__(self, sc):
        self.sc, self.sent, self.withdrawn, self.mode = sc, [], [], "ok"
        self.reachable = True

    async def vram_summary(self):
        return {"reachable": self.reachable}

    async def stage_input(self, path, name):
        return name

    async def queue_prompt(self, graph):
        if self.mode == "no editor":
            raise ComfyError("Value not in list: unet_name")
        self.sent.append(graph)
        return f"p{len(self.sent)}"

    async def wait(self, pid, poll_seconds=1.0, timeout=None, on_poll=None):
        self.limit = timeout
        if self.mode == "slow":
            raise ComfyStalled("timed out")
        if self.mode == "dies":
            raise ComfyError("out of memory")
        if self.mode == "hangs":
            while True:
                on_poll(0.0)
                await asyncio.sleep(0.02)
        if self.mode == "waits for ever":
            await asyncio.sleep(600)
        return {"outputs": {"save": {"images": [] if self.mode == "no picture" else [{"filename": pid}]}}}

    async def withdraw(self, pid):
        self.withdrawn.append(pid)

    async def download_output(self, img, dest):
        words = self.sent[int(img["filename"][1:]) - 1]["pos"]["inputs"]["prompt"]
        k = "off" if words == glow_edit.OFF else "night" if words == glow_edit.NIGHT else "sheet"
        Image.fromarray((self.sc.shots[k] * 255).astype(np.uint8)).save(dest)


class Stage:
    def __init__(self, tmp_path, lamp=LAMP, category="environment"):
        self.dir, self.asset = tmp_path, SimpleNamespace(category=category)
        self.version, self.settings = SimpleNamespace(id="abcdefgh12"), SimpleNamespace(job_timeout_seconds=77)
        pic, night, off = _drawings(lamp)
        self.shots = {"night": night, "off": off, "sheet": np.zeros_like(pic)}
        rgba = np.dstack([(pic * 255).astype(np.uint8), np.full((S, S), 255, np.uint8)])
        Image.fromarray(rgba, "RGBA").save(tmp_path / "cutout.png")
        self.card, self.stop, self.metrics, self.registered = Client(self), False, {}, {}
        self.lease, self.refuse, self.ended = None, "", 0

        def check():
            if self.stop:
                raise JobCancelled()

        async def end():
            self.ended += 1

        async def borrow(kind=None, avoid=None, only=None, step="", claimed=False):
            if self.refuse:
                return None, self.refuse
            self.lease = SimpleNamespace(end=end, revoked=False, revoked_reason="")
            return self.lease, ""

        self.ctx = SimpleNamespace(progress=lambda *a: None, check_cancelled=check, borrow=borrow)

    def client(self, name):
        return self.card

    def prefix(self, tag):
        return tag

    def note_card(self, name):
        pass

    def lineage_file(self, key, stages=None):
        return self.dir / "cutout.png"

    def register(self, key, path):
        self.registered[key] = Path(path)

    def set_metrics(self, **k):
        self.metrics.update(k)


@pytest.fixture
def card(monkeypatch):
    monkeypatch.setattr(face_detail, "image_instances", lambda sc: ["b"])
    monkeypatch.setattr(srcproject, "original_pictures", lambda sc, p: (None, None))


def _look(sc):
    return asyncio.run(glow_edit.look(sc, "b", None, sc.dir / "cutout.png", sc.dir / "cutout.png", 5, sc.dir / "w"))


def test_four_drawings_and_a_third_pair_only_for_a_small_lit_part(tmp_path):
    for side, drawings in ((60, 4), (100, 6), (200, 4)):      # 0.3, 1 and 3.8 percent of the object
        sc = Stage(tmp_path, (slice(300, 300 + side), slice(300, 300 + side)))
        seen = _look(sc)
        assert len(sc.card.sent) == seen["record"]["drawings"] == drawings
        assert seen["unlit"] == (side == 60) and seen["lit"].any() == (side != 60)
        assert sc.card.limit == 77      # the app's own limit for a card call
        seeds = [g["ks"]["inputs"]["seed"] for g in sc.card.sent]
        assert seeds == [5, 5, 6, 6, 7, 7][:drawings]


def test_the_third_pair_must_agree_and_the_floor_comes_after_it(tmp_path):
    sc = Stage(tmp_path)
    real = sc.card.download_output

    async def third_dark(img, dest):
        await real(img, dest)
        if int(img["filename"][1:]) == 5:
            Image.fromarray(np.zeros((S, S, 3), np.uint8)).save(dest)

    sc.card.download_output = third_dark
    seen = _look(sc)
    assert seen["unlit"] and not seen["lit"].any() and seen["record"]["lit_share_first_two"] > glow_edit.FLOOR


def test_a_sheet_lit_on_its_background_is_drawn_once_more_and_not_used(tmp_path, card, monkeypatch):
    sc = Stage(tmp_path)
    obj = np.zeros((S, S), bool)
    obj[400:600, 400:600] = True
    monkeypatch.setattr(glow_edit, "corner_sheet", lambda m, b: (np.zeros((S, S, 3)), obj, []))
    seen = {"lit": obj, "picture": np.ones((S, S, 3), np.float32), "card": "b", "lease": None, "record": {"seed": 1}}
    (tmp_path / "w").mkdir()
    sc.shots["sheet"][:60, :60] = 1.0
    got, rec = asyncio.run(glow_edit.sheet(sc, seen, {}, None, tmp_path / "w"))
    assert got is None and rec["drawings"] == 2 and not rec["used"]
    sc.shots["sheet"][:60, :60] = 0.0
    sc.shots["sheet"][450:500, 450:500] = 1.0
    got, rec = asyncio.run(glow_edit.sheet(sc, seen, {}, None, tmp_path / "w"))
    assert got is not None and rec["drawings"] == 1 and rec["used"]


# --- onto the model ---------------------------------------------------------------------------------------------------


def _board(path, size=256):
    """A board seen from the front and its back, side by side on the layout; a red lamp colour in the middle of each."""
    from test_signface import _write_glb

    def quad(sign):
        return [[-1 * sign, -1, 0.1 * sign], [1 * sign, -1, 0.1 * sign], [1 * sign, 1, 0.1 * sign], [-1 * sign, 1, 0.1 * sign]]

    uv = [[0.02, 0.98], [0.48, 0.98], [0.48, 0.02], [0.02, 0.02]]
    tex = np.full((size, size, 3), 0.5)
    for c in (64, 192):
        tex[104:152, c - 24:c + 24] = (0.8, 0.1, 0.1)
    _write_glb(path, np.array(quad(1) + quad(-1), np.float32), np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], np.uint32),
               np.array(uv + [[u + 0.5, v] for u, v in uv], np.float32), tex)
    return tex


def _kept(glb, n=512, yaw=0.0):
    mesh = face.load_mesh(glb)
    cam = face.Camera(target=np.zeros(3), yaw_deg=yaw, scale=2.4, size=n)
    v = srcproject.View("picture", 1.0)
    v.cam, v.raster, v.size = cam, srcproject.Raster(mesh, cam), n
    v.feather = v.feather0 = np.ones((n, n))
    v.gate_ag = v.gate_fs = np.ones((n, n), np.float32)
    v.pic_px_m, v.valid, v.render = cam.scale / n, v.raster.mask, np.full((n, n, 3), 0.8)
    v.pic_aligned = v.pic_affine = v.render
    v.alpha_img = v.raster.mask.astype(float)
    x, y = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n)
    v.pic_uv = (x.astype(np.float32), y.astype(np.float32))
    return mesh, {"views": [v], "images": [np.full((n, n, 3), 0.8)], "n_primary": 1, "category": "environment"}


def _middle(n=512, half=60):
    m = np.zeros((n, n), bool)
    m[n // 2 - half:n // 2 + half, n // 2 - half:n // 2 + half] = True
    return m


def test_lit_parts_land_where_the_picture_shows_them_and_nowhere_else(tmp_path):
    tex = _board(tmp_path / "m.glb")
    mesh, kept = _kept(tmp_path / "m.glb")
    atlas = srcproject.Atlas(mesh, 256)
    base = tex.reshape(-1, 3)[atlas.idx]
    masks = glow.view_masks(kept, "picture", _middle())
    g, rec = glow.project_lit(atlas, kept, {"masks": masks, "sheet": None}, base)
    front, mid = atlas.pos[:, 2] > 0, np.abs(atlas.pos[:, :2]).max(1) < 0.25
    assert (g[front & mid].max(1) > 0.7).all() and g[~front].max() == 0
    assert g[front & (np.abs(atlas.pos[:, :2]).max(1) > 0.32)].max() == 0 and rec["sheet_texels"] == 0
    assert glow.view_masks(kept, "source", _middle()) == [None]         # a view of another picture
    # 80 degrees to the side: too slanted; 60: not
    for yaw, lit in ((80.0, False), (60.0, True)):
        _, k = _kept(tmp_path / "m.glb", yaw=yaw)
        g, _ = glow.project_lit(atlas, k, {"masks": [np.ones((512, 512), bool)], "sheet": None}, base)
        assert bool(g[front & mid].max() > 0) == lit


def test_the_sheet_adds_only_unseen_parts_of_a_lit_parts_colour(tmp_path):
    tex = _board(tmp_path / "m.glb")
    mesh, kept = _kept(tmp_path / "m.glb")
    atlas = srcproject.Atlas(mesh, 256)
    base = tex.reshape(-1, 3)[atlas.idx]
    _, obj, rasters = glow_edit.corner_sheet(mesh, tex)
    sheet = {"night": np.ones((S, S, 3)), "rasters": rasters}
    g, rec = glow.project_lit(atlas, kept, {"masks": glow.view_masks(kept, "picture", _middle(half=40)), "sheet": sheet}, base)
    front, red = atlas.pos[:, 2] > 0, (base[:, 0] > 0.7) & (np.abs(atlas.pos[:, :2]).max(1) < 0.36)
    assert (g[~front & red].max(1) > 0.9).mean() > 0.95 and rec["sheet_texels"] > 0
    assert g[~front & (base[:, 0] < 0.55)].max() == 0                  # another colour
    assert g[front & (np.abs(atlas.pos[:, :2]).max(1) > 0.25)].max() == 0   # the picture shows it unlit
    sheet["night"] = np.full((S, S, 3), 0.3)                           # dark there
    assert glow.project_lit(atlas, kept, {"masks": glow.view_masks(kept, "picture", _middle(half=40)), "sheet": sheet}, base)[0][~front].max() == 0
    sheet["night"] = np.ones((S, S, 3))                                # nothing lit in the picture: the sheet says nothing
    assert glow.project_lit(atlas, kept, {"masks": [np.zeros((512, 512), bool)], "sheet": sheet}, base)[0].max() == 0


def test_corner_sheet_shows_the_model_from_four_corners_where_the_texels_say(tmp_path):
    tex = _board(tmp_path / "m.glb")
    mesh = face.load_mesh(tmp_path / "m.glb")
    day, obj, rasters = glow_edit.corner_sheet(mesh, tex)
    assert day.shape == (S, S, 3) and len(rasters) == 4 and all(0.02 < r.mask.mean() < 0.6 for r in rasters)
    for k, ras in enumerate(rasters):
        p, _ = ras.cam.project(np.array([[0.0, 0.0, 0.1 if k in (0, 3) else -0.1]]))
        x, y = int(p[0, 0]) + (k % 2) * S // 2, int(p[0, 1]) + (k // 2) * S // 2
        assert day[y, x, 0] > 2 * day[y, x, 1], k                      # the red patch of the side that corner sees


def _parts(path, kinds, n=100):
    gains = np.zeros((len(kinds), n, n), np.float32)
    for i in range(len(kinds)):
        gains[i, :, i * 10:i * 10 + 10] = 0.6
    np.savez_compressed(path, kinds=np.array(kinds, dtype="U8"), gains=gains)


def test_findings_the_night_drawings_show_dark_are_dropped(tmp_path):
    kinds = ["sign", "figure", "window", "light"]
    _parts(tmp_path / "p.npz", kinds)
    on = lambda g: [bool(g[:, i * 10:i * 10 + 10].any()) for i in range(4)]  # noqa: E731
    dark, bright = np.zeros((100, 100), bool), np.ones((100, 100), bool)
    case = lambda b, unlit: on(glow.keep_parts(tmp_path / "p.npz", b, unlit)[0])  # noqa: E731
    assert case(bright, False) == [True, True, True, False]
    assert case(dark, False) == [True, False, False, False]      # the lettered sign stays
    assert case(dark, True) == [True, False, False, False]
    assert case(None, False) == [True, True, True, False]        # a view of another picture
    assert case(None, True) == [True, False, False, False]
    _parts(tmp_path / "none.npz", [])
    g, rec = glow.keep_parts(tmp_path / "none.npz", bright, False)
    assert g.shape == (100, 100) and not g.any() and rec == []
    small = np.ones((50, 50), bool)
    assert case(small, False) == [True, True, True, False]


# --- the step ---------------------------------------------------------------------------------------------------------


def _stage(tmp_path, monkeypatch, category="environment"):
    """A stage, its model and its fitted view, with the finder stubbed to light the middle of the board."""
    sc = Stage(tmp_path, (slice(262, 762), slice(262, 762)), category)
    tex = _board(tmp_path / "m.glb")
    imaging_path = tmp_path / "base.png"  # a small texture: the map is made at its size
    Image.fromarray((tex * 255).astype(np.uint8)).resize((64, 64), Image.NEAREST).save(imaging_path)
    _, kept = _kept(tmp_path / "m.glb")
    kept["category"] = category
    gain = _middle(half=100).astype(np.float32)
    calls = []

    def finder(settings, k, work, windows=True, ctx=None, **kw):
        calls.append({"windows": windows, **kw})
        Path(work).mkdir(exist_ok=True)
        np.savez_compressed(Path(work) / "view_0_parts.npz", kinds=np.array(["window"], dtype="U8"), gains=gain[None])
        return [gain], [np.zeros_like(gain)], {"method": "finder"}

    monkeypatch.setattr(glow, "finder_gains", finder)
    return sc, kept, {"base_color": imaging_path}, calls, gain


def _shipped(tmp_path, kept, maps, gain):
    """The map made without the light test: the bytes and the record."""
    path, rec = glow.write_emission(tmp_path / "m.glb", kept, 64, tmp_path / "ref.png", [gain], [np.zeros_like(gain)],
                                    base=imaging.read_map(maps["base_color"], 64))
    return Path(path).read_bytes(), {**rec, "method": "finder"}


def _no_card(sc, mp):
    mp.setattr(face_detail, "image_instances", lambda s: [])


def _off(sc, mp):
    sc.card.reachable = False


def _busy(sc, mp):
    sc.refuse = "a job is running on it"
    mp.setattr(glow_edit, "BUSY_SECONDS", 0)


def _mode(mode):
    return lambda sc, mp: setattr(sc.card, "mode", mode)


def _taken_back(sc, mp):
    real = sc.card.queue_prompt

    async def then(graph):
        sc.lease.revoked, sc.lease.revoked_reason = True, "turned off"
        return await real(graph)

    sc.card.queue_prompt = then


def _unreadable(sc, mp):
    mp.setattr(glow, "project_lit", lambda *a: 1 / 0)


def _no_cutout(sc, mp):
    Image.fromarray(np.zeros((S, S, 4), np.uint8), "RGBA").save(sc.dir / "cutout.png")


FAILS = {"no card": _no_card, "engine not answering": _off, "busy": _busy, "time limit": _mode("slow"), "editor missing": _mode("no editor"),
         "drawing failed": _mode("dies"), "no picture": _mode("no picture"), "card taken back": _taken_back, "answer not usable": _unreadable,
         "empty cut-out": _no_cutout}


WHY = {"no card": "no_card", "engine not answering": "no_card", "busy": "busy", "time limit": "failed", "editor missing": "no_editor",
       "drawing failed": "failed", "no picture": "failed", "card taken back": "busy", "answer not usable": "other", "empty cut-out": "other"}


def test_every_shape_of_a_missing_editor_is_told_from_a_failed_drawing():
    missing = [ComfyError("node_errors: {}", node_errors={"u": {"errors": [{"type": "value_not_in_list"}]}}),
               ComfyError("/prompt returned 400: {'type': 'missing_node_type'}"), ComfyError("Value not in list: unet_name")]
    assert [glow_edit.why_not(e) for e in missing] == ["no_editor"] * 3
    assert glow_edit.why_not(ComfyError("out of memory")) == "failed" and glow_edit.why_not(ValueError("x")) == "other"
    assert glow_edit.why_not(glow_edit.NoAnswer("busy", "x")) == "busy"


@pytest.mark.parametrize("why", FAILS)
def test_without_an_answer_the_map_is_the_shipped_one_byte_for_byte(why, tmp_path, monkeypatch, card):
    sc, kept, maps, calls, gain = _stage(tmp_path, monkeypatch)
    want, rec = _shipped(tmp_path, kept, maps, gain)
    FAILS[why](sc, monkeypatch)
    asyncio.run(asyncio.wait_for(prep.make_glow(sc, tmp_path / "m.glb", maps, kept), 60))
    assert sc.registered["emission"].read_bytes() == want
    got = dict(sc.metrics["emission_map"])
    test = got.pop("light_test")
    assert test["used"] is False and test["reason"] and test["glow_seconds"] >= 0
    assert test["why"] == WHY[why]
    got.pop("spread_seconds"), rec.pop("spread_seconds")
    assert got == rec
    assert calls[-1] == {"windows": True, "lights": False}   # a building is never asked for lights
    if sc.lease is not None:
        assert sc.ended == 1
    if why in ("time limit", "drawing failed"):
        assert sc.card.withdrawn == ["p1"]


def test_an_answer_is_used_and_recorded(tmp_path, monkeypatch, card):
    sc, kept, maps, calls, gain = _stage(tmp_path, monkeypatch)
    want, _ = _shipped(tmp_path, kept, maps, gain)
    asyncio.run(prep.make_glow(sc, tmp_path / "m.glb", maps, kept))
    rec = sc.metrics["emission_map"]
    assert rec["light_test"]["used"] and rec["light_test"]["drawings"] == 4 and rec["light_test"]["sheet"]["used"]
    assert rec["lit_texels"] > 0 and sc.registered["emission"].read_bytes() != want
    assert calls == [{"windows": True, "lights": False}] and sc.ended == 1
    assert rec["light_test"]["night"]["findings"][0][0]["kept"]


def test_an_unlit_picture_makes_no_glow_and_no_sheet(tmp_path, monkeypatch, card):
    sc, kept, maps, calls, gain = _stage(tmp_path, monkeypatch)
    sc.shots["night"][:] = 0.0
    (tmp_path / "emission.png").write_bytes(b"old")
    asyncio.run(prep.make_glow(sc, tmp_path / "m.glb", maps, kept))
    rec = sc.metrics["emission_map"]
    assert rec["light_test"]["unlit"] and "sheet" not in rec["light_test"] and not rec["made"]
    assert "emission" not in sc.registered and not (tmp_path / "emission.png").exists()


@pytest.mark.parametrize("category", ["vehicle", "prop_rigid", "prop_articulated"])
def test_only_a_building_is_kept_from_the_light_prompts(category, tmp_path, monkeypatch, card):
    sc, kept, maps, calls, _ = _stage(tmp_path, monkeypatch, category)
    asyncio.run(prep.make_glow(sc, tmp_path / "m.glb", maps, kept))
    assert calls == [{"windows": False}]           # lights asked, as the finder does unless told not to


@pytest.mark.parametrize("early", [False, True])
def test_an_object_is_not_asked_and_keeps_the_shipped_map(early, tmp_path, monkeypatch, card):
    sc, kept, maps, calls, gain = _stage(tmp_path, monkeypatch, "vehicle")
    sc.shots["off"] = sc.shots["night"]   # an editor that would light the whole lamp
    found = ({"picture": (gain, np.zeros_like(gain))}, {"method": "finder"})
    if early:
        want, rec = _shipped(tmp_path, kept, maps, glow.early_gains(kept, found[0], found[1])[0][0])
    else:
        want, rec = _shipped(tmp_path, kept, maps, gain)

    async def go():
        fut = None
        if early:
            fut = asyncio.get_running_loop().create_future()
            fut.set_result(found)
        await prep.make_glow(sc, tmp_path / "m.glb", maps, kept, fut)

    asyncio.run(go())
    got = dict(sc.metrics["emission_map"])
    assert "light_test" not in got and sc.card.sent == [] and sc.lease is None
    assert sc.registered["emission"].read_bytes() == want
    assert calls == ([] if early else [{"windows": False}])


def test_a_stop_takes_the_drawing_off_the_card_and_stops_the_step(tmp_path, monkeypatch, card):
    sc, kept, maps, calls, gain = _stage(tmp_path, monkeypatch)
    sc.card.mode = "hangs"

    async def go():
        early = asyncio.get_running_loop().create_future()
        task = asyncio.ensure_future(prep.make_glow(sc, tmp_path / "m.glb", maps, kept, early))
        for _ in range(500):
            await asyncio.sleep(0.01)
            if sc.card.sent:
                break
        sc.stop, t0 = True, time.monotonic()
        with pytest.raises(JobCancelled):
            await asyncio.wait_for(task, 5)
        return time.monotonic() - t0, early.cancelled()

    seconds, early = asyncio.run(go())
    assert seconds < 1.0 and early
    assert sc.card.withdrawn == ["p1"] and sc.ended == 1 and len(sc.card.sent) == 1
    assert not sc.registered and not calls and "emission_map" not in sc.metrics


def test_a_cancelled_task_takes_a_waiting_drawing_off_the_card(tmp_path, monkeypatch, card):
    sc, kept, maps, calls, gain = _stage(tmp_path, monkeypatch)
    sc.card.mode = "waits for ever"

    async def go():
        task = asyncio.ensure_future(prep.make_glow(sc, tmp_path / "m.glb", maps, kept))
        for _ in range(500):
            await asyncio.sleep(0.01)
            if sc.card.sent:
                break
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)

    asyncio.run(go())
    assert sc.card.withdrawn == ["p1"] and sc.ended == 1 and not sc.registered


def test_a_step_that_cannot_ask_the_queue_draws_without_a_lease(tmp_path, card):
    sc = Stage(tmp_path)
    sc.ctx.borrow = None
    assert asyncio.run(glow_edit.take_card(sc)) == ("b", None)


def test_the_finder_run_looks_for_lights_unless_told_not_to(tmp_path, monkeypatch):
    import subprocess

    from vgac import item_suggest

    monkeypatch.setattr(item_suggest, "finder_python", lambda s: "py")
    monkeypatch.setattr(item_suggest, "finder_models", lambda s: "m")
    ran = []
    monkeypatch.setattr(subprocess, "run", lambda a, **k: ran.append(a) or SimpleNamespace(returncode=0, stdout="FINDER_OK", stderr=""))
    for args in ((True,), (False,), (True, False), (False, False)):
        glow._run_finder(None, [np.zeros((4, 4, 3))], tmp_path / "f", *args)
    assert [a[6:] for a in ran] == [[], ["nowindows"], ["nolights"], ["nowindows", "nolights"]]


def test_a_part_behind_another_gets_no_light(tmp_path):
    from test_signface import _write_glb

    quad = lambda r, z: [[-r, -r, z], [r, -r, z], [r, r, z], [-r, r, z]]  # noqa: E731
    uv = [[0.02, 0.98], [0.48, 0.98], [0.48, 0.02], [0.02, 0.02]]
    _write_glb(tmp_path / "m.glb", np.array(quad(1.0, 0.5) + quad(1.0, -0.5), np.float32),
               np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], np.uint32),
               np.array(uv + [[u + 0.5, v] for u, v in uv], np.float32), np.full((16, 16, 3), 0.5))
    mesh, kept = _kept(tmp_path / "m.glb")
    atlas = srcproject.Atlas(mesh, 128)
    g, _ = glow.project_lit(atlas, kept, {"masks": [np.ones((512, 512), bool)], "sheet": None}, np.full((atlas.idx.size, 3), 0.5))
    inner = np.abs(atlas.pos[:, :2]).max(1) < 0.9
    assert (g[inner & (atlas.pos[:, 2] > 0)].max(1) > 0.7).all() and g[inner & (atlas.pos[:, 2] < 0)].max() == 0


def test_a_kept_finding_still_glows_where_the_editor_lights_nothing(tmp_path, monkeypatch, card):
    sc, kept, maps, calls, gain = _stage(tmp_path, monkeypatch)
    gain[:] = 0
    gain[80:120, 200:320] = 1.0        # a window above the lit part
    for k in ("night", "off"):         # bright at night, and not dark with the lights off: not lit, but not dark either
        sc.shots[k][160:240, 400:640] = 0.9
    pic = np.array(Image.open(tmp_path / "cutout.png"))
    pic[160:240, 400:640, :3] = 230
    Image.fromarray(pic, "RGBA").save(tmp_path / "cutout.png")
    asyncio.run(prep.make_glow(sc, tmp_path / "m.glb", maps, kept))
    rec = sc.metrics["emission_map"]
    assert rec["light_test"]["night"]["findings"][0] == [{"kind": "window", "night": pytest.approx(1.0, abs=0.05), "kept": True}]
    em = imaging.read_map(sc.registered["emission"])
    assert em[10, 16].max() > 0.5      # the window on the board's front, outside the lit part


def _busy_stage(tmp_path, monkeypatch, card_free_after):
    """A stage whose card the queue refuses `card_free_after` times, asked often."""
    sc = Stage(tmp_path)
    sc.lines, asked, real = [], [], sc.ctx.borrow
    sc.ctx.progress = lambda f, line: sc.lines.append(line)

    async def borrow(kind=None, avoid=None, only=None, step="", claimed=False):
        asked.append((kind, only, claimed))
        if len(asked) <= card_free_after:
            return None, "a job is running on it"
        return await real(kind, avoid, only, step, claimed)

    sc.ctx.borrow = borrow
    monkeypatch.setattr(glow_edit, "BUSY_ASK", 0.1)
    monkeypatch.setattr(glow_edit, "BUSY_TICK", 0.02)
    return sc, asked


def test_a_busy_card_is_waited_for_and_the_job_says_so(tmp_path, monkeypatch, card):
    sc, asked = _busy_stage(tmp_path, monkeypatch, 2)
    got, lease = asyncio.run(glow_edit.take_card(sc))
    assert got == "b" and lease is not None and asked == [(face_detail.LEND_KIND, "b", True)] * 3
    assert sc.lines and all("waiting for a free graphics card" in x and "at most 10 min" in x for x in sc.lines)


def test_the_wait_for_a_busy_card_ends(tmp_path, monkeypatch, card):
    sc, asked = _busy_stage(tmp_path, monkeypatch, 10 ** 6)
    monkeypatch.setattr(glow_edit, "BUSY_SECONDS", 0.5)
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="stayed busy: a job is running on it"):
        asyncio.run(asyncio.wait_for(glow_edit.take_card(sc), 5))
    assert 0.5 <= time.monotonic() - t0 < 5 and len(asked) > 2


def test_a_stop_ends_the_wait_for_a_busy_card(tmp_path, monkeypatch, card):
    sc, asked = _busy_stage(tmp_path, monkeypatch, 10 ** 6)

    async def go():
        task = asyncio.ensure_future(prep.make_glow(sc, tmp_path / "m.glb", {"base_color": tmp_path / "base.png"}, {}))
        await asyncio.sleep(0.3)
        sc.stop, t0 = True, time.monotonic()
        with pytest.raises(JobCancelled):
            await asyncio.wait_for(task, 5)
        return time.monotonic() - t0

    assert asyncio.run(go()) < 1.0 and asked and not sc.card.sent and not sc.metrics


def test_a_silent_engine_is_not_waited_for(tmp_path, monkeypatch, card):
    sc, asked = _busy_stage(tmp_path, monkeypatch, 0)
    sc.card.reachable = False
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="does not answer"):
        asyncio.run(asyncio.wait_for(glow_edit.take_card(sc), 5))
    assert time.monotonic() - t0 < 1 and not asked


def test_a_resume_draws_the_same_and_a_redo_or_another_picture_draws_anew(tmp_path, card):
    def seed(version, lamp=LAMP):
        sc = Stage(tmp_path, lamp)
        sc.version.id = version
        cut = tmp_path / "cutout.png"
        sc.shots["night"][:] = 0.0   # unlit: no sheet to draw
        asyncio.run(glow_edit.ask(sc, cut, cut, None, None, tmp_path / "w"))
        return sc.card.sent[0]["ks"]["inputs"]["seed"]

    first = seed("version-1")
    assert seed("version-1") == first
    assert seed("version-2") != first
    assert seed("version-1", (slice(300, 420), slice(300, 420))) != first


def test_a_finder_run_clears_the_findings_of_an_earlier_one(tmp_path, monkeypatch):
    import subprocess

    from vgac import item_suggest

    monkeypatch.setattr(item_suggest, "finder_python", lambda s: "py")
    monkeypatch.setattr(item_suggest, "finder_models", lambda s: "m")
    monkeypatch.setattr(subprocess, "run", lambda a, **k: SimpleNamespace(returncode=0, stdout="FINDER_OK", stderr=""))
    for i in (0, 3):
        (tmp_path / f"view_{i}_parts.npz").write_bytes(b"old")
    (tmp_path / "keep.txt").write_bytes(b"")
    assert glow._run_finder(None, [np.zeros((4, 4, 3))], tmp_path, True) is None
    assert not list(tmp_path.glob("view_*_parts.npz")) and (tmp_path / "keep.txt").exists()


def test_findings_come_from_this_versions_folder_or_not_at_all(tmp_path, monkeypatch, card):
    """Another version's folder lies beside this one, with findings of its own; this version's finder left none."""
    other = tmp_path.parent / (tmp_path.name + "_older") / "glow"
    other.mkdir(parents=True)
    np.savez_compressed(other / "view_0_parts.npz", kinds=np.array(["window"], dtype="U8"), gains=np.ones((1, 8, 8), np.float32))
    sc, kept, maps, calls, gain = _stage(tmp_path, monkeypatch)
    want, _ = _shipped(tmp_path, kept, maps, gain)
    real = glow.finder_gains

    def none_left(*a, **k):
        got = real(*a, **k)
        (tmp_path / "glow" / "view_0_parts.npz").unlink()
        return got

    monkeypatch.setattr(glow, "finder_gains", none_left)
    asyncio.run(prep.make_glow(sc, tmp_path / "m.glb", maps, kept))
    assert sc.registered["emission"].read_bytes() == want
    assert not sc.metrics["emission_map"]["light_test"]["used"] and calls[-1] == {"windows": True, "lights": False}


def test_the_record_says_the_glows_whole_time(tmp_path, monkeypatch, card):
    for dark in (False, True):
        sc, kept, maps, calls, gain = _stage(tmp_path, monkeypatch)
        if dark:
            sc.shots["night"][:] = 0.0
        t0 = time.monotonic()
        asyncio.run(prep.make_glow(sc, tmp_path / "m.glb", maps, kept))
        rec = sc.metrics["emission_map"]["light_test"]
        assert rec["unlit"] == dark and "why" not in rec
        assert rec["draw_seconds"] <= rec["glow_seconds"] + 0.1 and 0 < rec["glow_seconds"] <= time.monotonic() - t0 + 0.1
