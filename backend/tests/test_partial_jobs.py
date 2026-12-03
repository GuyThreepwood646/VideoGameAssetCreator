"""A step 1 picture drawn from the person's one picture, through the API, the queue and the real stage code. Only the
graphics-card calls are replaced: the painter "draws" a stick person on the app's own A-pose (or a plain shape for a
thing), the cut-out is a Pillow background removal. Nothing reaches ComfyUI. The look lists are filled here only."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from own_images_helpers import BIG, b64, cut, figure
from vgac import autopilot, compose, guidance, imaging, partial, people, pose_control, reference
from vgac.comfy import ComfyClient
from vgac.stages import base as stage_base

GREY = (235, 235, 235)
DRAWN_BG = (224, 224, 224)  # the painter's backdrop: not the stored grey, but taken out by the stand-in cut-out
LIMBS = [(1, 2), (1, 5), (1, 8), (1, 11), *partial.LIMBS]


def drawing(width: int, height: int, mode: str = "person") -> Image.Image:
    """What the stand-in painter returns: a person on the app's stick figure, one without legs, a box for a thing, or
    nothing at all."""
    im = Image.new("RGB", (width, height), DRAWN_BG)
    d = ImageDraw.Draw(im)
    if mode == "empty":
        return im
    if mode == "thing":
        d.rectangle([width * 0.15, height * 0.35, width * 0.85, height * 0.7], fill=(30, 90, 160))
        return im
    pts = pose_control.points(width, height)
    for a, b in LIMBS:
        if mode == "nolegs" and a in (8, 9, 11, 12):
            continue
        d.line([pts[a], pts[b]], fill=(150, 60, 50), width=int(height * 0.035))
    x, y = pts[0]
    r = height * 0.045
    d.ellipse([x - r, y - r, x + r, y + r], fill=(220, 180, 150))
    return im


def _size_of(graph: dict[str, Any]) -> tuple[int, int] | None:
    for node in graph.values():
        inputs = node.get("inputs") or {}
        if "width" in inputs and "height" in inputs and isinstance(inputs["width"], int):
            return inputs["width"], inputs["height"]
    return None


def wait_job(client: TestClient, job_id: str, timeout: float = 30.0) -> dict[str, Any]:
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "error", "cancelled"):
            return j
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish: {j}")


@pytest.fixture(autouse=True)
def _no_pose_finders(monkeypatch):
    from vgac import buildpose

    monkeypatch.setattr(buildpose, "_model", lambda name: None)
    monkeypatch.setattr(people, "find", lambda img: {"status": "unavailable", "people": []})


@pytest.fixture
def engine(monkeypatch):
    calls: dict[str, Any] = {"comfy": [], "staged": [], "draw": "person", "fail": False}

    async def stage_input(self, path, name, instance=None):
        calls["staged"].append({"name": name, "path": str(path)})
        return name

    async def comfy(self, graph, instance=None, poll=1.0, message="", base=0.0, span=1.0):
        if calls["fail"]:
            raise RuntimeError("the painter ran out of memory")
        calls["comfy"].append({"message": message, "graph": graph, "size": _size_of(graph)})
        return {"outputs": {}, "elapsed_seconds": 0.1, "prompt_id": "p"}

    async def download_image(self, entry, node, dest, instance=None):
        size = calls["comfy"][-1]["size"] if calls["comfy"] and calls["comfy"][-1]["size"] else (1024, 1024)
        if calls["draw"] == "figure":
            figure("wide", legs="apart", **BIG).save(dest)
        else:
            drawing(*size, mode=calls["draw"]).save(dest)
        return Path(dest)

    async def cutout(self, image_path, name, instance=None, base=0.0, span=0.1):
        dest = self.dir / f"{name}.png"
        cut(Image.open(image_path).convert("RGB")).save(dest)
        return {"cutout": dest, "white": imaging.white_composite(dest), "stats": imaging.alpha_bbox(dest)}

    monkeypatch.setattr(stage_base.StageContext, "stage_input", stage_input)
    monkeypatch.setattr(stage_base.StageContext, "comfy", comfy)
    monkeypatch.setattr(stage_base.StageContext, "download_image", download_image)
    monkeypatch.setattr(stage_base.StageContext, "cutout", cutout)

    async def c_run(self, graph, poll_seconds=1.0, timeout=None, on_poll=None):
        return {"outputs": {"show": {"text": ['"Painted."']}}}

    monkeypatch.setattr(ComfyClient, "run", c_run)
    monkeypatch.setattr(autopilot, "POLL_SECONDS", 0.05)
    return calls


@pytest.fixture
def offered():
    """Fill the look lists of people and vehicles with Painted (the shipped lists are empty)."""
    saved = {}
    for cid in ("humanoid", "vehicle"):
        c = reference.category(cid)
        saved[cid] = dict(c["complete"])
        c["complete"] = {**c["complete"], "part": ["painted"], **({"change": ["painted"]} if cid == "humanoid" else {})}
    yield
    for cid, comp in saved.items():
        reference.category(cid)["complete"] = comp


@pytest.fixture
def client(settings, engine):
    from vgac.main import app

    with TestClient(app) as c:
        yield c


def _project(client):
    return client.post("/api/projects", json={"name": "P"}).json()["id"]


def head_photo() -> Image.Image:
    im = Image.new("RGB", (600, 500), (120, 140, 160))
    d = ImageDraw.Draw(im)
    d.ellipse([200, 80, 400, 330], fill=(220, 180, 150))
    d.rectangle([150, 330, 450, 500], fill=(40, 80, 40))
    return im


def car_photo(size=(900, 600)) -> Image.Image:
    im = Image.new("RGB", size, GREY)
    ImageDraw.Draw(im).rectangle([100, 200, size[0] - 100, size[1] - 150], fill=(200, 40, 40))
    return im


def create(client, pid, category="humanoid", build=None, image=None, **extra) -> dict[str, Any]:
    body = {"name": "x", "category": category, "style_preset": "painted", "prompt": "", **extra}
    if image is not None:
        body["image"] = b64(image)
    if build is not None:
        body["build"] = build
    r = client.post(f"/api/projects/{pid}/assets", json=body)
    assert r.status_code == 201, r.text
    return r.json()


def version(client, vid) -> dict[str, Any]:
    return client.get(f"/api/versions/{vid}").json()


def asset(client, aid) -> dict[str, Any]:
    return client.get(f"/api/assets/{aid}").json()


def drawn_person(client, pid, prompt="A woman in a red coat", **extra) -> tuple[dict, dict]:
    a = create(client, pid, build={"shows": "part"}, image=head_photo(), prompt=prompt, **extra)
    job = a["compose"]["job"]
    assert wait_job(client, job["id"])["status"] == "done"
    return a, version(client, a["compose"]["version"]["id"])


# --- the route itself --------------------------------------------------------------------------------------------------


def test_person_part_draws_to_the_stick_figure_and_cuts_out(client, engine, offered, settings):
    pid = _project(client)
    a, v = drawn_person(client, pid)
    assert v["status"] == "done" and v["selected"] is True
    m = v["metrics"]["drawn"]
    assert m["shows"] == "part" and m["for"] == v["id"] and m["replaces"] == "" and m["applied"] is True and m["guide"] is True
    call = engine["comfy"][0]
    assert call["size"] == (1024, 1216) and call["message"] == "drawing the whole thing from your picture"
    graph = call["graph"]
    assert graph["img"]["inputs"]["image"].endswith("compose_1.png")
    assert graph["img2"]["inputs"]["image"].endswith("compose_guide.png")  # the stick figure last
    pos = call["graph"]["pos"]["inputs"]
    assert pos["image2"] and "image3" not in pos and pos["prompt"].endswith(partial.GUIDE.format(n=2))
    assert v["params"]["source"] == "compose" and len(v["params"]["compose_roles"]) == 1
    for key in ("shows", "replaces", "build", "for", "model"):
        assert key not in v["params"]
    assert {"compose_1", "compose_guide", "drawn", "cutout", "image"} <= set(v["files"])
    lib = settings.library_path
    cutout = Image.open(lib / v["files"]["cutout"])
    assert Image.open(lib / v["files"]["image"]).tobytes() == imaging_flat(cutout).tobytes()
    assert Image.open(lib / v["files"]["image"]).getpixel((2, 2)) == GREY
    assert Image.open(lib / v["files"]["drawn"]).getpixel((2, 2)) == DRAWN_BG
    assert Image.open(lib / v["files"]["drawn"]).size == (1024, 1216)
    assert np.array_equal(np.asarray(Image.open(lib / v["files"]["compose_1"]).convert("RGB")), np.asarray(head_photo()))
    assert "compose_match" not in {c["name"] for c in v["metrics"]["checks"]}
    assert v["metrics"]["compose"]["pictures"] == 1 and v["metrics"]["compose"]["sheet"] is False


def imaging_flat(cutout: Image.Image) -> Image.Image:
    from vgac import uploads

    return uploads.flatten(cutout)


def test_thing_part_sends_one_picture_at_its_size(client, engine, offered):
    engine["draw"] = "thing"
    pid = _project(client)
    a = create(client, pid, "vehicle", build={"shows": "part"}, image=car_photo(), prompt="the front of a red car")
    assert wait_job(client, a["compose"]["job"]["id"])["status"] == "done"
    call = engine["comfy"][0]
    assert call["size"] == (1024, 1024) and "image2" not in call["graph"]["pos"]["inputs"]
    assert "stick figure" not in call["graph"]["pos"]["inputs"]["prompt"]
    assert call["graph"]["pos"]["inputs"]["prompt"].startswith("Picture 1 shows only part of a red car.")
    got = asset(client, a["id"])
    assert got["build"]["what"] == "a red car" and got["prompt"] == "the front of a red car"  # the typed words stay


def test_empty_description_is_filled_from_the_noun_only(client, engine, offered):
    engine["draw"] = "thing"
    pid = _project(client)
    a = create(client, pid, "vehicle", build={"shows": "part", "what": "a red car"}, image=car_photo())
    assert asset(client, a["id"])["prompt"] == "a red car"


def test_whole_picture_with_changes_edits_at_its_own_shape(client, engine, offered):
    pid = _project(client)
    a = create(client, pid, build={"shows": "whole", "details": "They wear a long cloak down the back."},
               image=figure("wide", legs="apart", **BIG))
    assert wait_job(client, a["compose"]["job"]["id"])["status"] == "done"
    assert len(engine["comfy"]) == 1
    call = engine["comfy"][0]
    assert call["size"] == compose.edit_size(*BIG["size"]) and call["message"] == "changing your picture as you asked"
    prompt = call["graph"]["pos"]["inputs"]["prompt"]
    assert prompt.startswith("Change this picture: They wear a long cloak down the back. Everything else stays")
    assert "now a hover" not in prompt and "image2" not in call["graph"]["pos"]["inputs"]
    v = version(client, a["compose"]["version"]["id"])
    assert v["metrics"]["drawn"]["shows"] == "whole" and "compose_guide" not in v["files"] and "hover_edit" not in v["metrics"]


@pytest.mark.parametrize("build", [{"shows": "whole"}, {"shows": "whole", "details": ""}, None])
def test_whole_picture_with_nothing_asked_is_todays_upload(client, engine, offered, build):
    pid = _project(client)
    a = create(client, pid, "vehicle", build=build, image=car_photo(), movement=["hover"])
    assert "compose" not in a and a["upload"]["job"]["kind"] == "concept.upload"
    assert a["build"] is None and "drawn" not in a["upload"]["version"]["metrics"]
    assert not engine["comfy"]


def test_combine_keeps_todays_words_and_no_mark(client, engine, offered):
    pid = _project(client)
    body = {"name": "x", "category": "humanoid", "style_preset": "painted", "prompt": "A knight in red",
            "image": b64(figure("wide", legs="apart", **BIG)), "features": [{"role": "outfit", "image": b64(head_photo())}]}
    r = client.post(f"/api/projects/{pid}/assets", json=body).json()
    v = r["compose"]["version"]
    assert v["params"]["words"] == "A knight in red" and "drawn" not in v["metrics"] and "model" not in v["params"]
    assert wait_job(client, r["compose"]["job"]["id"])["status"] == "done"
    prompt = engine["comfy"][0]["graph"]["pos"]["inputs"]["prompt"]
    assert prompt.startswith("Draw one new full-body picture of a single character that combines these pictures.")
    assert engine["comfy"][0]["size"] == (1024, 1024)


def test_lone_face_photo_is_drawn_whole_and_keeps_its_role(client, engine, offered):
    pid = _project(client)
    body = {"name": "x", "category": "humanoid", "style_preset": "painted", "prompt": "A pilot",
            "features": [{"role": "face", "image": b64(head_photo()), "note": "a scar over the left eye"}]}
    r = client.post(f"/api/projects/{pid}/assets", json=body).json()
    v = r["compose"]["version"]
    assert v["params"]["compose_roles"][0]["role"] == "face"
    assert v["metrics"]["drawn"]["answers"]["build"]["details"] == "a scar over the left eye"
    assert r.get("face_closeup") is True
    assert wait_job(client, r["compose"]["job"]["id"])["status"] == "done"
    assert "face_crop" not in version(client, v["id"])["files"]


# --- refusals ---------------------------------------------------------------------------------------------------------


def test_refusals_on_create_make_no_asset(client, engine, offered):
    pid = _project(client)
    before = len(client.get(f"/api/projects/{pid}").json().get("assets") or [])
    cases = [
        ({"build": {"shows": "part"}, "category": "vehicle"}, guidance.PARTIAL_NO_PICTURE),
        ({"build": {"shows": "part"}, "image": b64(car_photo()), "category": "vehicle"}, guidance.PARTIAL_NO_NOUN),
        ({"build": {"shows": "part"}, "image": b64(car_photo()), "category": "vehicle", "prompt": "a car",
          "features": [{"role": "other", "image": b64(car_photo())}]}, guidance.PARTIAL_WITH_PHOTOS),
        ({"build": {"shows": "part", "gear": "replace"}, "image": b64(car_photo()), "category": "vehicle"}, guidance.PARTIAL_UNKNOWN),
        ({"build": {"shows": "part"}, "image": b64(car_photo()), "category": "vehicle", "style_preset": "cel", "prompt": "a car",
          "different_look": True}, None),
    ]
    for extra, text in cases:
        body = {"name": "x", "style_preset": "painted", "prompt": "", **extra}
        r = client.post(f"/api/projects/{pid}/assets", json=body)
        assert r.status_code == 400, r.text
        if text:
            assert r.json()["detail"] == text
    assert len(client.get(f"/api/projects/{pid}").json().get("assets") or []) == before
    assert not engine["comfy"]


# --- the hook: the new picture takes over on success only ----------------------------------------------------------


def _complete(client, aid, **body):
    return client.post(f"/api/assets/{aid}/stages/concept/complete", json=body)


def _upload(client, pid, category="humanoid", **extra):
    a = create(client, pid, category, image=figure("wide", legs="apart", **BIG), **extra)
    assert wait_job(client, a["upload"]["job"]["id"])["status"] == "done"
    return a


def test_drawing_takes_over_an_upload_and_applies_its_answers_on_success(client, engine, offered):
    pid = _project(client)
    a = _upload(client, pid, prompt="A woman in a red coat")
    old = a["upload"]["version"]["id"]
    r = _complete(client, a["id"], build={"shows": "part"}, face_matters=False)
    assert r.status_code == 200, r.text
    new = r.json()["version"]
    assert new["metrics"]["drawn"]["replaces"] == old and new["metrics"]["drawn"]["applied"] is False
    assert asset(client, a["id"])["build"] is None  # nothing on the asset before the drawing succeeds
    assert wait_job(client, r.json()["job"]["id"])["status"] == "done"
    got = asset(client, a["id"])
    assert got["build"]["shows"] == "part" and got["face_matters"] is False
    assert version(client, new["id"])["selected"] is True
    assert version(client, old)["status"] == "rejected"  # an old upload is set aside
    assert version(client, new["id"])["metrics"]["drawn"]["applied"] is True


def test_failed_drawing_changes_nothing_and_keeps_its_answers(client, engine, offered):
    pid = _project(client)
    a = _upload(client, pid, prompt="A woman in a red coat")
    before = asset(client, a["id"])
    engine["fail"] = True
    r = _complete(client, a["id"], build={"shows": "part", "details": "They wear tall boots."}, face_matters=False)
    assert wait_job(client, r.json()["job"]["id"])["status"] == "error"
    after = asset(client, a["id"])
    for key in ("build", "prompt", "movement", "parts", "hover", "make_it_move", "face_matters", "wears_armour"):
        assert after[key] == before[key], key
    assert version(client, a["upload"]["version"]["id"])["selected"] is True
    # Draw it again sends the failed one's answers.
    engine["fail"] = False
    r2 = _complete(client, a["id"])
    assert r2.status_code == 200, r2.text
    assert r2.json()["version"]["metrics"]["drawn"]["answers"]["build"]["details"] == "They wear tall boots."
    assert r2.json()["version"]["metrics"]["drawn"]["answers"]["face_matters"] is False


def test_cut_out_that_lost_the_legs_fails_the_job_and_replaces_nothing(client, engine, offered):
    pid = _project(client)
    a = _upload(client, pid, prompt="A woman")
    engine["draw"] = "nolegs"
    r = _complete(client, a["id"], build={"shows": "part"})
    assert wait_job(client, r.json()["job"]["id"])["status"] == "error"
    v = version(client, r.json()["version"]["id"])
    assert guidance.PARTIAL_NOT_CUT in v["error"]
    assert version(client, a["upload"]["version"]["id"])["selected"] is True


def test_draw_it_again_starts_from_the_original_with_the_newest_answers(client, engine, offered, settings):
    pid = _project(client)
    a, first = drawn_person(client, pid)
    # an edit in words of the drawing, then Try again on the edit: drawn again from the person's picture
    r = client.post(f"/api/versions/{first['id']}/refine", json={"instruction": "Make the coat blue."})
    assert r.status_code == 200, r.text
    assert wait_job(client, r.json()["job"]["id"])["status"] == "done"
    edit = r.json()["version"]
    again = client.post(f"/api/assets/{a['id']}/stages/concept/run", json={"again_of": edit["id"]})
    assert again.status_code == 200, again.text
    out = again.json()
    v = (out[0] if isinstance(out, list) else out)["version"]
    assert v["metrics"]["drawn"]["shows"] == "part" and v["metrics"]["drawn"]["replaces"] == first["id"]
    lib = settings.library_path
    assert Image.open(lib / v["files"]["compose_1"]).tobytes() == Image.open(lib / first["files"]["compose_1"]).tobytes()


def test_change_the_answers_then_draw_again_sends_the_new_ones(client, engine, offered):
    pid = _project(client)
    a, first = drawn_person(client, pid)
    r = _complete(client, a["id"], build={"shows": "part", "details": "Their feet are bare."})
    assert wait_job(client, r.json()["job"]["id"])["status"] == "done"
    r2 = _complete(client, a["id"])
    assert r2.json()["version"]["metrics"]["drawn"]["answers"]["build"]["details"] == "Their feet are bare."
    assert version(client, first["id"])["status"] == "done"  # an earlier drawing stays done, unkept
    assert version(client, first["id"])["selected"] is False


def test_use_my_picture_as_it_is_takes_over_and_keeps_the_answers(client, engine, offered):
    pid = _project(client)
    a, first = drawn_person(client, pid)
    r = _complete(client, a["id"], build=None)
    assert r.status_code == 200, r.text
    assert r.json()["job"]["kind"] == "concept.upload"
    mark = r.json()["version"]["metrics"]["drawn"]
    assert mark["answers"]["build"] is None and "shows" not in mark
    assert asset(client, a["id"])["build"] is not None  # cleared only on success
    assert wait_job(client, r.json()["job"]["id"])["status"] == "done"
    assert asset(client, a["id"])["build"] is None
    assert version(client, r.json()["version"]["id"])["selected"] is True
    again = _complete(client, a["id"])  # the answers are still there
    assert again.json()["version"]["metrics"]["drawn"]["answers"]["build"]["shows"] == "part"


def test_fine_tune_of_a_drawing_is_refused(client, engine, offered):
    pid = _project(client)
    a, first = drawn_person(client, pid)
    r = client.post(f"/api/versions/{first['id']}/adjust", json={"params": {"seed": 3}})
    assert r.status_code == 409 and r.json()["detail"] == guidance.PARTIAL_NO_FINE_TUNE


def test_variant_of_an_edited_drawing_can_be_drawn_again(client, engine, offered, settings):
    pid = _project(client)
    a, first = drawn_person(client, pid)
    r = client.post(f"/api/versions/{first['id']}/refine", json={"instruction": "Make the coat blue."})
    assert wait_job(client, r.json()["job"]["id"])["status"] == "done"
    client.post(f"/api/versions/{r.json()['version']['id']}/select")
    var = client.post(f"/api/assets/{a['id']}/variants", json={"change": "a green coat"})
    assert var.status_code == 201, var.text
    vaid = var.json()["asset"]["id"]
    wait_job(client, var.json()["job"]["id"])
    copy = next(v for v in client.get(f"/api/assets/{vaid}").json()["stages"]["concept"] if v["params"].get("copied_from_version"))
    assert "compose_1" in copy["files"] and copy["metrics"]["drawn"]["for"] != copy["id"]
    assert compose.drawn(type("V", (), {"metrics": copy["metrics"], "id": copy["id"]})())
    assert not compose.completed(type("V", (), {"metrics": copy["metrics"], "id": copy["id"]})())
    assert var.json()["asset"]["build"]["shows"] == "part"


def test_variant_of_a_plain_upload_has_no_mark(client, engine, offered):
    pid = _project(client)
    a = _upload(client, pid, prompt="A woman")
    var = client.post(f"/api/assets/{a['id']}/variants", json={"change": "a green coat"}).json()
    copy = next(v for v in client.get(f"/api/assets/{var['asset']['id']}").json()["stages"]["concept"]
                if v["params"].get("copied_from_version"))
    assert "compose_1" not in copy["files"] and "drawn" not in copy["metrics"]


def test_complete_refusals_change_nothing(client, engine, offered):
    pid = _project(client)
    a = _upload(client, pid, prompt="A woman")
    other = _upload(client, pid, prompt="A man")
    before = asset(client, a["id"])
    r = _complete(client, a["id"], from_version=other["upload"]["version"]["id"], build={"shows": "part"})
    assert r.status_code == 400 and r.json()["detail"] == guidance.PARTIAL_OTHER_VERSION
    r = _complete(client, a["id"])  # no answers of this kind of asset, and none sent
    assert r.status_code == 409 and r.json()["detail"] == guidance.PARTIAL_OTHER_KIND
    r = _complete(client, a["id"], build={"shows": "part", "drawing": True})
    assert r.status_code == 400
    r = _complete(client, a["id"], build={"shows": "whole", "details": "Blue."}, movement=["hover"])
    assert r.status_code == 400  # movement is for vehicles: refused before anything is made
    assert asset(client, a["id"]) == before
    client.put(f"/api/assets/{a['id']}", json={"style_preset": "cel"})
    r = _complete(client, a["id"], build={"shows": "part"})
    assert r.status_code == 400


def test_answers_of_another_kind_of_asset_are_refused_on_try_again(client, engine, offered):
    pid = _project(client)
    a, first = drawn_person(client, pid)
    client.put(f"/api/assets/{a['id']}", json={"category": "vehicle"})
    assert asset(client, a["id"])["build"] is None
    r = client.post(f"/api/assets/{a['id']}/stages/concept/run", json={"again_of": first["id"]})
    assert r.status_code == 409 and r.json()["detail"] == guidance.PARTIAL_OTHER_KIND


def test_face_of_the_part_photo_is_kept_with_the_version(client, engine, offered, monkeypatch):
    def find(img):
        w, h = img.size
        lm = [[0.5, 0.5, 0.1] for _ in range(33)]
        for i, (x, y) in {0: (300, 230), 2: (270, 190), 5: (330, 190), 7: (220, 200), 8: (380, 200), 9: (280, 280), 10: (320, 280)}.items():
            lm[i] = [x / w, y / h, 0.95]
        return {"status": "ok", "people": [{"box": [0, 0, 1, 1], "score": 0.9, "landmarks": lm}]}

    monkeypatch.setattr(people, "find", find)
    pid = _project(client)
    a, v = drawn_person(client, pid)
    assert "face_crop" in v["files"]
    helmet = drawn_person(client, pid, prompt="a helmeted knight")[1]
    assert "face_crop" not in helmet["files"]


def test_cut_ok_rules(tmp_path):
    def _cutfile(im):
        p = tmp_path / f"cut_{len(list(tmp_path.iterdir()))}.png"
        cut(im).save(p)
        return p

    def check(mode, guided, size=(1024, 1216)):
        return partial.cut_ok(_cutfile(drawing(*size, mode=mode)), guided)

    assert check("person", True)
    assert not check("nolegs", True)
    assert not check("empty", False)
    assert check("thing", False)
    im = drawing(1024, 1216, "person")
    shifted = Image.new("RGB", im.size, GREY)
    shifted.paste(im, (int(1216 * 0.02), 0))  # arms a little off the stick figure
    assert partial.cut_ok(_cutfile(shifted), True)
    small = Image.new("RGB", (1024, 1024), GREY)
    ImageDraw.Draw(small).rectangle([500, 500, 600, 560], fill=(0, 0, 0))
    assert not partial.cut_ok(_cutfile(small), False)
    one_arm = drawing(1024, 1216, "person")
    pts = pose_control.points(1024, 1216)
    ImageDraw.Draw(one_arm).line([pts[3], pts[4]], fill=GREY, width=90)
    assert not partial.cut_ok(_cutfile(one_arm), True)


def test_face_box_takes_the_main_person_and_a_clear_face(monkeypatch):
    im = Image.new("RGB", (1000, 1000))

    def person(cx, vis=0.9):
        lm = [[0.5, 0.5, 0.1] for _ in range(33)]
        for i, (x, y) in {0: (0, 40), 2: (-30, 0), 5: (30, 0), 7: (-80, 10), 8: (80, 10), 9: (-20, 90), 10: (20, 90)}.items():
            lm[i] = [(cx + x) / 1000, (300 + y) / 1000, vis]
        return {"box": [cx / 1000 - 0.2, 0.1, cx / 1000 + 0.2, 0.9], "score": 0.9, "landmarks": lm}

    monkeypatch.setattr(people, "find", lambda img: {"status": "ok", "people": [person(150), person(500)]})
    box = partial.face_box(im)
    assert box is not None and box[0] < 500 < box[2]  # the middle person, not the first one found
    monkeypatch.setattr(people, "find", lambda img: {"status": "ok", "people": [person(500, vis=0.3)]})
    assert partial.face_box(im) is None
    monkeypatch.setattr(people, "find", lambda img: {"status": "failed", "people": []})
    assert partial.face_box(im) is None


def test_keep_on_an_older_applied_drawing_writes_nothing(client, engine, offered):
    pid = _project(client)
    a, first = drawn_person(client, pid)
    r = _complete(client, a["id"], build={"shows": "part", "details": "Their feet are bare."})
    assert wait_job(client, r.json()["job"]["id"])["status"] == "done"
    assert asset(client, a["id"])["build"]["details"] == "Their feet are bare."
    client.post(f"/api/versions/{first['id']}/select")
    assert version(client, first["id"])["selected"] is True
    assert asset(client, a["id"])["build"]["details"] == "Their feet are bare."  # its answers were applied before


def test_a_whole_vehicle_changed_in_words_is_refused(client, engine, offered):
    pid = _project(client)
    r = client.post(f"/api/projects/{pid}/assets", json={"name": "x", "category": "vehicle", "style_preset": "painted", "prompt": "",
                                                        "image": b64(car_photo()), "build": {"shows": "whole", "details": "It has a roof rack."}})
    assert r.status_code == 400 and r.json()["detail"] == guidance.PARTIAL_NOT_CHANGE.format(look="Painted")


# --- drawings and demo pictures ------------------------------------------------------------------------------------------


def test_a_persons_drawing_is_drawn_finished_without_the_stick_figure_or_a_kept_face(client, engine, offered, monkeypatch):
    def find(img):
        w, h = img.size
        lm = [[0.5, 0.5, 0.1] for _ in range(33)]
        for i, (x, y) in {0: (300, 230), 2: (270, 190), 5: (330, 190), 7: (220, 200), 8: (380, 200), 9: (280, 280), 10: (320, 280)}.items():
            lm[i] = [x / w, y / h, 0.95]
        return {"status": "ok", "people": [{"box": [0, 0, 1, 1], "score": 0.9, "landmarks": lm}]}

    monkeypatch.setattr(people, "find", find)
    c = reference.category("humanoid")
    c["complete"] = {**c["complete"], "drawing": ["painted"]}
    pid = _project(client)
    a = create(client, pid, build={"shows": "whole", "drawing": True}, image=head_photo(), prompt="A knight in red armour")
    assert wait_job(client, a["compose"]["job"]["id"])["status"] == "done"
    v = version(client, a["compose"]["version"]["id"])
    m = v["metrics"]["drawn"]
    assert m["shows"] == "whole" and m["drawing"] is True and m["guide"] is False
    call = engine["comfy"][0]
    assert call["size"] == (1024, 1216) and call["message"] == "drawing a finished picture from your drawing"
    assert "image2" not in call["graph"]["pos"]["inputs"]
    assert call["graph"]["pos"]["inputs"]["prompt"].startswith(partial.PERSON_DRAWING_WHOLE.format(copy=partial.COPY))
    assert "compose_guide" not in v["files"] and "face_crop" not in v["files"]
    assert asset(client, a["id"])["build"]["drawing"] is True


def test_a_vehicle_part_with_a_demo_sends_it_understood_only(client, engine, offered, settings):
    engine["draw"] = "thing"
    c = reference.category("vehicle")
    c["complete"] = {**c["complete"], "demos": {"tracks": {"picture": "hover_demo.png", "shows": "caterpillar tracks on a vehicle"}}}
    pid = _project(client)
    a = create(client, pid, "vehicle", build={"shows": "part"}, image=car_photo(), prompt="the front of a red car", movement=["tracks"])
    assert wait_job(client, a["compose"]["job"]["id"])["status"] == "done"
    graph = engine["comfy"][0]["graph"]
    pos = graph["pos"]["inputs"]
    assert "vae" not in pos and pos["image2"] == ["sc2", 0] and "image3" not in pos
    assert graph["rl1_pos"]["inputs"]["latent"] == ["e1", 0] and "e2" not in graph  # the demo is never drawn from
    assert pos["prompt"].endswith(partial.DEMO.format(n=2, shows="caterpillar tracks on a vehicle"))
    staged = [s for s in engine["staged"] if "demo" in s["name"]]
    assert len(staged) == 1 and staged[0]["path"].endswith("hover_demo.png")
    # without a table entry the same request sends today's graph
    c["complete"] = {k: v for k, v in c["complete"].items() if k != "demos"}
    b = create(client, pid, "vehicle", build={"shows": "part"}, image=car_photo(), prompt="the front of a red car", movement=["tracks"])
    assert wait_job(client, b["compose"]["job"]["id"])["status"] == "done"
    plain = engine["comfy"][-1]["graph"]
    assert plain["pos"]["inputs"]["vae"] == ["vae", 0] and "image2" not in plain["pos"]["inputs"]
    assert not any(n["class_type"] == "ReferenceLatent" for n in plain.values())
