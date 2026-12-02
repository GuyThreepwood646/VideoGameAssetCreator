"""The face pass lays the texture out again and paints the body a second time while the close-up is drawn (Early): what
it leaves is what laying out and painting after the draws leaves, file for file; an early relayout whose arguments do
not turn out the pass's own, that fails, or that a stop meets is killed and never read. Blender and the paint are faked."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from vgac import srcproject, steptime
from vgac.jobs import JobCancelled
from vgac.stages import face_detail as fd
from vgac.tools import ToolError

EARLY = os.path.join("face", fd.EARLY_DIR)
from test_face_sharper import REC, _SC, stubbed  # noqa: F401  (the stubbed pass and its fixture)


class Proc:
    def __init__(self):
        self.killed = threading.Event()

    def poll(self):
        return 0 if self.killed.is_set() else None

    def kill(self):
        self.killed.set()


class Blender:
    """blender/faceuv.py as far as the pass reads it: every map baked into the folder of the GLB, the GLB, the report
    beside it naming them, and the log; its output follows its arguments and the maps it reads."""

    def __init__(self, mode="packed", fail=False, hold=False):
        self.mode, self.fail, self.hold, self.runs, self.procs = mode, fail, hold, [], []
        self.started = threading.Event()
        self.before: list = []

    def __call__(self, settings, script, args, log_path, timeout=3600, on_start=None):
        assert script == "faceuv.py"
        p = Proc()
        self.procs.append(p)
        if on_start is not None:
            on_start(p)
        self.before.append(all(q.killed.is_set() for q in self.procs[:-1]))  # earlier ones killed when this one starts
        self.runs.append([str(a) for a in args])
        self.started.set()
        Path(log_path).write_text("blender " + " ".join(map(str, args)))
        if self.hold and len(self.runs) == 1 and not p.killed.wait(20):  # the first one runs until it is killed
            raise AssertionError("never stopped")
        if self.fail or p.killed.is_set():
            raise ToolError("faceuv.py stopped on an error: no room")
        dst = os.path.abspath(args[1])
        out = os.path.dirname(dst)
        maps = json.loads(Path(args[args.index("--maps") + 1]).read_text())
        tail = " ".join(map(str, args[6:]))
        baked = {}
        for k, src in maps.items():
            baked[k] = os.path.join(out, f"{k}.png")
            Path(baked[k]).write_bytes(Path(src).read_bytes() + tail.encode())
        Path(dst).write_bytes(("glb " + tail).encode())
        rep = {"layout_mode": self.mode, "gain": 1.6, "rest_scale": 0.93, "island_scale": 1.2, "islands": 3, "glb": dst,
               "rebake_maps": baked, "rebake_seconds": 4.0}
        with open(os.path.splitext(dst)[0] + "_report.json", "w") as f:
            json.dump(rep, f, indent=1)
        return "FACEUV_OK"


class SC(_SC):
    def __init__(self, tmp, blender):
        super().__init__(tmp, 2048)
        self.settings = SimpleNamespace()
        self.ctx = SimpleNamespace(processes=[], register_process=lambda p: self.ctx.processes.append(p))
        self.fake, self.metrics = blender, {}

    async def blender(self, script, args, log_name=None, timeout=3600):
        return await asyncio.to_thread(self.fake, self.settings, script, args, self.dir / (log_name or "faceuv.log"), timeout,
                                       self.ctx.register_process)

    def set_metrics(self, **kw):
        self.metrics.update(kw)


@pytest.fixture
def world(tmp_path, stubbed, monkeypatch):
    """The stubbed pass, with a face that needs more texels, a relayout and a second paint of the body (the real
    srcproject.run_again, its repaint faked)."""
    calls, _, _ = stubbed
    state = {"guard": {"ok": True, "reason": None, "likeness": 0.98, "source_face_px": 459.0}, "draw_wait": 0.05,
             "stop_draw": False, "repaint": [], "applied": True}
    real_inspect = fd.inspect

    def inspect(glb_, base_, cutout, out_dir):
        return {**real_inspect(glb_, base_, cutout, out_dir), "face_width_texels": 120, "face_triangles": [[0.1, 1.6, 0.05]]}

    async def redraw(sc, instance, crop, seed, dest, prompt=fd.REDRAW_PROMPT, key="face_redraw", message="", reference=None,
                     margin=1.0, loras=None):
        await asyncio.sleep(state["draw_wait"])
        if state["stop_draw"]:
            raise JobCancelled()
        Image.new("RGB", (64, 64)).save(dest)
        return dest

    def repaint(mesh, tex, kept):
        state["repaint"].append(sorted(kept))
        kept.pop("cheek", None)
        kept["cheek"] = {"on": "new layout"}
        return {"applied": state["applied"], "reason": None if state["applied"] else "no closer", "base_color": tex * 0.5}

    monkeypatch.setattr(fd, "inspect", inspect)
    monkeypatch.setattr(fd, "redraw", redraw)
    monkeypatch.setattr(fd, "closeup_guard", lambda *a: dict(state["guard"]))
    monkeypatch.setattr(fd, "closeup_source", lambda crop, cu, px, dest: (Image.new("RGB", (8, 8)).save(dest), dest)[1])
    monkeypatch.setattr(srcproject.face, "load_mesh", lambda glb: {"glb": str(glb)})
    monkeypatch.setattr(srcproject.face, "read_rgb", lambda p: __import__("numpy").full((4, 4, 3), 0.5))
    monkeypatch.setattr(srcproject, "repaint", repaint)
    monkeypatch.setattr(srcproject.imaging, "glb_replace_images",
                        lambda glb, base_color=None, **k: Path(glb).write_bytes(Path(glb).read_bytes() + b"+" + Path(base_color).name.encode()))
    return state


def _go(tmp: Path, blender: Blender, state, monkeypatch, early=True, views=True, params=None):
    """One face pass in its own folder; -> (result, sc, kept, the Early started or None)."""
    import vgac.tools

    tmp.mkdir()
    base = tmp / "base_color.png"
    Image.new("RGB", (64, 64), (128, 100, 90)).save(base)
    normal = tmp / "normal.png"
    Image.new("RGB", (64, 64), (128, 128, 255)).save(normal)
    glb = tmp / "prep.glb"
    glb.write_bytes(b"glb")
    (tmp / "srcproject").mkdir()  # the first paint of the body made it
    monkeypatch.setattr(vgac.tools, "run_blender", blender)
    sc = SC(tmp, blender)
    kept = {"views": ["front"], "images": [], "n_primary": 1, "cheek": {"on": "old layout"}} if views else {}

    async def paint_body_again(glb_, maps_, early=None):
        if early is not None:  # as stages/prep.py: timed by the pass when it is used
            return await srcproject.run_again(sc, glb_, maps_, kept, early)
        with steptime.part(sc, "second_compose"):
            return await srcproject.run_again(sc, glb_, maps_, kept)

    after = paint_body_again if views else None
    holder: list = []
    real = fd._run

    async def run(*a):
        args = list(a)
        if not early:
            args[-1] = None
        holder.append(args[-1] if args[-1] is not None else [])  # filled by the pass as it runs
        return await real(*args)

    monkeypatch.setattr(fd, "_run", run)
    try:
        res = asyncio.run(fd.run(sc, glb, {"base_color": base, "normal": normal}, REC,
                                 {"face_detail_seed": 100, **(params or {})}, after_relayout=after))
    finally:
        monkeypatch.setattr(fd, "_run", real)
    return res, sc, kept, (holder[0][0] if holder and holder[0] else None)


def _files(tmp: Path) -> dict[str, bytes]:
    """Every file the pass left, by its place under the folder, with the folder's own path taken out of their text."""
    out = {}
    for p in sorted(tmp.rglob("*")):
        if p.is_file():
            b = p.read_bytes()
            for root in {str(tmp), os.path.abspath(tmp), str(tmp).replace("\\", "\\\\"), os.path.abspath(tmp).replace("\\", "\\\\")}:
                b = b.replace(root.encode(), b"<dir>")
            if p.name == "faceuv.log":  # Blender names the folder it worked in
                b = b.replace(os.path.join("<dir>", EARLY).encode(), os.path.join("<dir>", "face").encode())
            out[p.relative_to(tmp).as_posix()] = b
    return out


def _same_as_after_the_draws(tmp_path, world, monkeypatch, **kw):
    """The pass with the early relayout and without it leave the same files, result, metrics and kept pictures."""
    a = _go(tmp_path / "early", Blender(), world, monkeypatch, True, **kw)
    b = _go(tmp_path / "after", Blender(), world, monkeypatch, False, **kw)
    (ra, sa, ka, ea), (rb, sb, kb, eb) = a, b
    norm = lambda x: json.loads(json.dumps(x, default=str).replace(str(tmp_path / "early"), "<dir>").replace(str(tmp_path / "after"), "<dir>")
                                .replace(json.dumps(str(tmp_path / "early"))[1:-1], "<dir>").replace(json.dumps(str(tmp_path / "after"))[1:-1], "<dir>"))
    fa, fb = _files(tmp_path / "early"), _files(tmp_path / "after")
    assert sorted(fa) == sorted(fb) and fa == fb
    for r in (ra, rb):
        r["metrics"]["face_detail"].pop("seconds", None)
        (r["metrics"]["face_detail"].get("closeup") or {}).pop("seconds", None)
    for s in (sa, sb):
        (s.metrics.get("srcproject_again") or {}).pop("seconds", None)
        s.metrics["timing"] = sorted(s.metrics.get("timing") or {})  # seconds differ; the parts timed do not
    assert norm(ra) == norm(rb) and norm(sa.metrics) == norm(sb.metrics) and ka == kb
    assert eb is None
    return a, b


def test_a_used_close_up_finds_the_body_laid_out_and_painted_again_as_after_the_draws(tmp_path, world, monkeypatch):
    (ra, sa, ka, ea), _ = _same_as_after_the_draws(tmp_path, world, monkeypatch)
    assert ea is not None and len(sa.fake.runs) == 1 and EARLY in sa.fake.runs[0][1]  # the one relayout was the early one
    assert sa.fake.procs[0] in sa.ctx.processes  # a stop of the job kills it too
    assert ra["relayout"] and ka["cheek"] == {"on": "new layout"} and world["repaint"] == [["images", "n_primary", "views"]] * 2
    assert not (tmp_path / "early" / "face" / fd.EARLY_DIR).exists() and not (tmp_path / "early" / fd.EARLY_LOG).exists()
    assert sa.metrics["srcproject_again"]["applied"] and "second_compose" in steptime._timer(sa).parts


def test_a_second_paint_that_does_not_apply_leaves_the_rebaked_base_colour(tmp_path, world, monkeypatch):
    world["applied"] = False
    (ra, sa, ka, ea), _ = _same_as_after_the_draws(tmp_path, world, monkeypatch)
    assert ea is not None and sa.metrics["srcproject_again"]["applied"] is False and ka["cheek"] == {"on": "new layout"}


def test_a_layout_left_as_it_was_is_taken_and_paints_nothing(tmp_path, world, monkeypatch):
    a = _go(tmp_path / "early", Blender("unchanged"), world, monkeypatch, True)
    b = _go(tmp_path / "after", Blender("unchanged"), world, monkeypatch, False)
    assert a[3] is not None and len(a[1].fake.runs) == 1 and not world["repaint"]
    assert _files(tmp_path / "early") == _files(tmp_path / "after") and a[2] == b[2] == {**a[2], "cheek": {"on": "old layout"}}
    assert a[0]["relayout"] is False and b[0]["relayout"] is False


def test_a_refused_close_up_asks_for_another_layout_and_the_early_one_is_killed_and_not_read(tmp_path, world, monkeypatch):
    world["guard"] = {"ok": False, "reason": "likeness", "likeness": 0.8, "source_face_px": 459.0}
    (ra, sa, ka, ea), (rb, sb, kb, eb) = _same_as_after_the_draws(tmp_path, world, monkeypatch)
    assert ea is not None and len(sa.fake.runs) == 2 and ea.args != fd.relayout_args(fd.face_gain(
        {"face_width_texels": 120}, fd.plan_density("automatic", 2048, 2048, 68.3), 2048), None, 2048)
    assert ea.task.done() and not (sa.dir / "face" / fd.EARLY_DIR).exists()  # removed, never read
    assert sa.fake.before == [True, True]  # killed before the pass lays out its own
    assert ka == kb and ka["cheek"] == {"on": "new layout"}


def test_a_failing_early_relayout_leaves_the_pass_to_make_its_own(tmp_path, world, monkeypatch):
    class Once(Blender):
        def __call__(self, *a, **k):
            self.fail = len(self.runs) == 0
            return super().__call__(*a, **k)

    a = _go(tmp_path / "early", Once(), world, monkeypatch, True)
    b = _go(tmp_path / "after", Blender(), world, monkeypatch, False)
    assert len(a[1].fake.runs) == 2 and a[0]["relayout"] and a[2] == b[2]
    fa = {k: v for k, v in _files(tmp_path / "early").items() if not k.startswith("face/early/") and k != fd.EARLY_LOG}
    assert fa == _files(tmp_path / "after")


def test_a_relayout_that_fails_on_both_paths_is_recorded_as_after_the_draws(tmp_path, world, monkeypatch):
    a = _go(tmp_path / "early", Blender(fail=True), world, monkeypatch, True)
    b = _go(tmp_path / "after", Blender(fail=True), world, monkeypatch, False)
    la, lb = a[0]["layout"], b[0]["layout"]
    assert la["layout_mode"] == lb["layout_mode"] == "unchanged" and la["error"].replace(str(tmp_path / "early"), "") == lb["error"].replace(str(tmp_path / "after"), "")
    assert a[0]["relayout"] is False and a[2] == b[2]


def test_a_stop_while_the_close_up_is_drawn_kills_the_early_blender_and_reads_nothing(tmp_path, world, monkeypatch):
    world["stop_draw"], world["draw_wait"] = True, 0.3
    blender = Blender(hold=True)
    with pytest.raises(JobCancelled):
        _go(tmp_path / "early", blender, world, monkeypatch, True)
    assert blender.started.is_set() and blender.procs and all(p.killed.is_set() for p in blender.procs)
    assert not (tmp_path / "early" / "face" / "face.glb").exists() and not world["repaint"]


def test_an_error_after_the_start_kills_it_too(tmp_path, world, monkeypatch):
    blender = Blender(hold=True)

    def boom(*a, **k):
        assert blender.started.wait(10)
        raise RuntimeError("paint failed")

    monkeypatch.setattr(fd, "fit_and_paint", boom)
    with pytest.raises(RuntimeError, match="paint failed"):
        _go(tmp_path / "early", blender, world, monkeypatch, True, params={"face_density": "standard"})
    assert blender.procs[0].killed.is_set() and not (tmp_path / "early" / "face" / fd.EARLY_DIR).exists()


def test_nothing_is_started_early_without_pictures_to_paint_the_body_with(tmp_path, world, monkeypatch):
    a = _go(tmp_path / "early", Blender(), world, monkeypatch, True, views=False)
    assert a[3] is None and len(a[1].fake.runs) == 1 and EARLY not in a[1].fake.runs[0][1]


def test_nothing_is_started_early_when_no_close_up_is_made(tmp_path, world, monkeypatch):
    a = _go(tmp_path / "early", Blender(), world, monkeypatch, True, params={"face_closeup": False})
    assert a[3] is None and EARLY not in a[1].fake.runs[0][1]


def test_the_early_paint_changes_nothing_outside_its_folder_until_it_is_taken(tmp_path, monkeypatch):
    import numpy as np

    sc = SimpleNamespace(dir=tmp_path, metrics={}, set_metrics=lambda **k: sc.metrics.update(k))
    glb = tmp_path / "face.glb"
    glb.write_bytes(b"glb")
    base = tmp_path / "base_color.png"
    base.write_bytes(b"png")
    kept = {"views": ["front"], "cheek": "old"}

    def repaint(mesh, tex, k):
        k.pop("cheek", None)
        k["cheek"] = "new"
        return {"applied": True, "reason": None, "base_color": np.zeros((2, 2, 3))}

    monkeypatch.setattr(srcproject.face, "load_mesh", lambda g: {})
    monkeypatch.setattr(srcproject.face, "read_rgb", lambda p: np.zeros((2, 2, 3)))
    monkeypatch.setattr(srcproject, "repaint", repaint)
    monkeypatch.setattr(srcproject.imaging, "glb_replace_images", lambda *a, **k: True)
    (tmp_path / "early" / "srcproject").mkdir(parents=True)
    rec = {"dir": tmp_path / "early"}
    maps = asyncio.run(srcproject.run_again(sc, glb, {"base_color": base}, kept, rec))
    assert kept == {"views": ["front"], "cheek": "old"} and not sc.metrics and not (tmp_path / "srcproject").exists()
    assert maps["base_color"] == tmp_path / "early" / "srcproject" / "base_color_relaid.png"
    assert rec["commit"]() == tmp_path / "srcproject" / "base_color_relaid.png"
    assert kept == {"views": ["front"], "cheek": "new"} and sc.metrics["srcproject_again"]["applied"]
    assert (tmp_path / "srcproject" / "base_color_relaid.png").is_file() and not maps["base_color"].exists()
    assert asyncio.run(srcproject.run_again(sc, glb, {"base_color": base}, {}, {"dir": tmp_path})) == {"base_color": base}


def test_stop_is_harmless_twice_and_after_the_relayout_ended(tmp_path):
    async def go():
        e = fd.Early.__new__(fd.Early)
        p = Proc()
        e.procs, e.task, e.taken = [p], asyncio.ensure_future(asyncio.sleep(0)), True
        await e.task
        e.stop()
        e.stop()
        return p

    assert asyncio.run(go()).killed.is_set()


def test_the_hair_alone_asks_for_a_relayout_at_the_faces_own_size():
    hair = {"points": "hair.json", "gain": 1.6}
    assert fd.relayout_args(1.0, hair, 2048)[:2] == ["--gain", 1.0] and fd.relayout_args(1.0, hair, 2048)[-4:] == ["--hair-points", "hair.json", "--hair-gain", 1.6]
    assert fd.relayout_args(1.0, {**hair, "gain": 1.0}, 2048) is None and fd.relayout_args(1.0, None, 2048) is None
    assert fd.relayout_args(1.5, None, 2048)[:2] == ["--gain", 1.5]


def test_a_cheek_the_new_paint_does_not_measure_is_not_kept(tmp_path, monkeypatch):
    import numpy as np

    sc = SimpleNamespace(dir=tmp_path, metrics={}, set_metrics=lambda **k: sc.metrics.update(k))
    (tmp_path / "srcproject").mkdir()
    (tmp_path / "early" / "srcproject").mkdir(parents=True)
    monkeypatch.setattr(srcproject.face, "load_mesh", lambda g: {})
    monkeypatch.setattr(srcproject.face, "read_rgb", lambda p: np.zeros((2, 2, 3)))
    monkeypatch.setattr(srcproject, "repaint", lambda mesh, tex, k: {"applied": False, "reason": "no closer"})
    kept = {"views": ["front"], "cheek": "old"}
    rec = {"dir": tmp_path / "early"}
    asyncio.run(srcproject.run_again(sc, tmp_path / "face.glb", {"base_color": tmp_path / "b.png"}, kept, rec))
    assert kept["cheek"] == "old" and rec["commit"]() is None and kept == {"views": ["front"]}


def test_a_stop_during_the_early_second_paint_ends_it(tmp_path, monkeypatch):
    import vgac.tools

    blender = Blender()
    monkeypatch.setattr(vgac.tools, "run_blender", blender)
    sc = SC(tmp_path, blender)
    (tmp_path / "face").mkdir()
    base = tmp_path / "base_color.png"
    Image.new("RGB", (8, 8)).save(base)
    painting = asyncio.Event()

    async def paint_body_again(glb_, maps_, early=None):
        painting.set()
        await asyncio.Event().wait()  # never ends by itself

    async def go():
        e = fd.Early(sc, tmp_path / "prep.glb", {"base_color": base}, [], ["--gain", 1.5], tmp_path / "face", paint_body_again)
        await asyncio.wait_for(painting.wait(), 10)
        e.stop()
        await asyncio.wait([e.task], timeout=5)
        return e, e.task.cancelled()  # ended by stop(), not by the loop closing

    e, ended = asyncio.run(go())
    assert ended and not (tmp_path / "face" / fd.EARLY_DIR).exists()
