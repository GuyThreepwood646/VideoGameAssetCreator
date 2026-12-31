"""Hover pads in place of wheels for a vehicle typed in words that only hovers: the pads edit after the step 1 drawing
(compose.HOVER, compose.hover_pass, graphs.qwen_edit.meaning_graph, stages/concept.py _generate) and the wheels note
after step 3 (stages/mesh.py measure_wheels, wheels_check).

The drawing tests run the real queue and stage code; only the graphics-card calls of StageContext are replaced, and they
record every graph they are sent."""

from __future__ import annotations

import asyncio
import hashlib
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image

from own_images_helpers import BIG, b64, cut, figure
from vgac import autopilot, check_headlines, check_tiers, compose, declared_parts as dp, fixnotes, guidance, imaging, quality, reference
from vgac.comfy import ComfyError
from vgac.config import DATA_DIR
from vgac.graphs.qwen_edit import compose_graph, meaning_graph
from vgac.jobs import JobCancelled
from vgac.stages import base as stage_base, mesh

BACKEND = Path(__file__).resolve().parent.parent
DEMO_SHA256 = "464f75c76e9e0e384c84fd8e21bc14716b2ff680e21d4d79fd36a60e79b8fe0d"
PADS = "putting the hover pads on"
PAINTER = "concept image"


# --- G32: the graph and the demo picture --------------------------------------------------------------------------------


def _flat(g: dict[str, Any]) -> dict[tuple[str, str], Any]:
    return {(k, i): v for k, n in g.items() for i, v in [("class_type", n["class_type"]), *n["inputs"].items()]}


def test_meaning_graph_differs_from_compose_graph_in_exactly_the_reference_latent_nodes():
    base = compose_graph(["a.png", "demo.png"], "words", 7, "p")
    g = meaning_graph("a.png", "demo.png", "words", 7, "p")
    fb, fg = _flat(base), _flat(g)
    changed = {k for k in fb.keys() | fg.keys() if fb.get(k, "absent") != fg.get(k, "absent")}
    new_nodes = {k for k in fg if k[0] in ("e1", "rl_pos")}
    assert changed == {("pos", "vae"), ("posr", "conditioning")} | new_nodes
    # Picture 1 alone is encoded, and the positive conditioning carries it while negative zeros it.
    assert g["img"]["inputs"]["image"] == "a.png" and g["img2"]["inputs"]["image"] == "demo.png"
    assert g["e1"] == {"class_type": "VAEEncode", "inputs": {"pixels": ["sc", 0], "vae": ["vae", 0]}}
    assert "vae" not in g["pos"]["inputs"] and "neg" not in g
    assert g["pos"]["inputs"]["image1"] == ["sc", 0] and g["pos"]["inputs"]["image2"] == ["sc2", 0]
    assert g["rl_pos"] == {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["pos", 0], "latent": ["e1", 0]}}
    assert g["posr"]["inputs"]["conditioning"] == ["rl_pos", 0]
    assert g["negr"] == {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["posr", 0]}}
    # The demo picture never reaches an encoder of pixels.
    assert not any(n["class_type"] == "VAEEncode" and n["inputs"]["pixels"] == ["sc2", 0] for n in g.values())


def test_meaning_graph_keeps_the_persons_add_ons_and_their_trigger_words():
    lora = [{"file": "VGAC/mine/shiny.safetensors", "value": 0.8, "trigger": "shinystyle"}]
    g = meaning_graph("a.png", "demo.png", "words", 7, "p", loras=lora)
    assert g["my1"]["class_type"] == "LoraLoaderModelOnly" and g["ms"]["inputs"]["model"] == ["my1", 0]
    assert "shinystyle" in g["pos"]["inputs"]["prompt"]


def test_the_demo_picture_is_in_git_square_plain_and_the_one_recorded():
    path = DATA_DIR / compose.HOVER_DEMO
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DEMO_SHA256
    assert not any(chunk in raw for chunk in (b"tEXt", b"iTXt", b"zTXt"))  # the engine's job record was taken out
    with Image.open(path) as im:
        assert im.size == (1024, 1024)
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], cwd=BACKEND, capture_output=True)
    assert tracked.returncode == 0, "data/hover_demo.png is not in git"
    ignored = subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=BACKEND)
    assert ignored.returncode == 1


class _EditSC:
    """Just what compose.hover_pass needs, recording what it stages and sends."""

    def __init__(self, tmp: Path, vid: str = "abcdef12" + "9" * 28):
        self.version = SimpleNamespace(id=vid, metrics={})
        self.staged: list[tuple[Path, str]] = []
        self.sent: list[dict[str, Any]] = []
        self.models: list[str] = []
        self.dir = tmp

    async def stage_input(self, path, name, instance=None):
        self.staged.append((Path(path), name))
        return name

    def use_model(self, m):
        self.models.append(m)

    def prefix(self, tag=""):
        return f"vgac/{tag}"

    async def comfy(self, graph, message="", base=0.0, span=1.0, **kw):
        self.sent.append({"graph": graph, "message": message})
        return {"outputs": {}, "prompt_id": "pid", "elapsed_seconds": 12.5}

    async def download_image(self, entry, node, dest, instance=None):
        Image.new("RGB", (8, 8)).save(dest)
        return Path(dest)

    def set_metrics(self, **kw):
        self.version.metrics.update(kw)


def test_hover_pass_stages_the_drawing_as_picture_1_and_the_demo_as_picture_2_under_the_versions_own_names(tmp_path):
    sc = _EditSC(tmp_path)
    src = tmp_path / "drawn_whole.png"
    Image.new("RGB", (8, 8)).save(src)
    prompt = compose.HOVER.format(n="car")
    out = asyncio.run(compose.hover_pass(sc, src, prompt, 7, tmp_path / "image.png", 944, 1120))
    assert out == tmp_path / "image.png" and out.is_file()
    (p1, n1), (p2, n2) = sc.staged
    assert p1 == src and p2 == DATA_DIR / compose.HOVER_DEMO
    assert n1 != n2 and all(n.startswith("vgac_abcdef12") for n in (n1, n2))
    g = sc.sent[0]["graph"]
    assert g["img"]["inputs"]["image"] == n1 and g["img2"]["inputs"]["image"] == n2 and "rl_pos" in g
    assert g["ks"]["inputs"]["seed"] == 7 and (g["lat"]["inputs"]["width"], g["lat"]["inputs"]["height"]) == (944, 1120)
    assert g["pos"]["inputs"]["prompt"] == prompt and sc.sent[0]["message"] == PADS
    assert sc.version.metrics["hover_edit"] == {"prompt": prompt, "prompt_id": "pid", "elapsed_seconds": 12.5}
    assert {"qwen_edit", "qwen_lightning_lora"} <= set(sc.models)


def test_two_versions_stage_the_demo_under_different_names(tmp_path):
    names = []
    for vid in ("11111111" + "a" * 28, "22222222" + "a" * 28):
        sc = _EditSC(tmp_path, vid)
        asyncio.run(compose.hover_pass(sc, tmp_path / "x.png", "w", 1, tmp_path / "o.png"))
        names.append(sc.staged[1][1])
    assert names[0] != names[1]


HOVER_CAR = (
    "Change Picture 1: the car is now a hover car that was built without wheels. Its doors and painted side panels simply "
    "continue, flush and unbroken, through the places where wheels would be, down to one straight lower edge level with the "
    "bottom of the bumpers. Four flat, level, round metal hover pads, one under each corner, are joined to the underside by "
    "short struts and glow softly underneath. The car floats well above the floor on them, with a clear gap under it. Picture 2 "
    "only shows what such closed sides and pads look like; nothing else is taken from it. Everything else in Picture 1 stays "
    "exactly the same: the front with its grille, lamps and bumper, the windows, the paint, every colour and marking and "
    "nothing added to them, the art style, the view, the size and the position, plain light grey background.")


def test_the_hover_words_are_the_trials_word_for_word():
    text = compose.HOVER.format(n="car")
    assert text == HOVER_CAR
    assert text.startswith("Change Picture 1: the car is now a hover car that was built without wheels. ")
    assert "{n}" not in text and text.count("built without wheels") == 1 and "stripe" not in text.lower()
    assert text.endswith("the art style, the view, the size and the position, plain light grey background.")


def test_edit_size_keeps_the_shape_near_one_megapixel():
    assert compose.edit_size(1536, 1536) == (1024, 1024)
    assert compose.edit_size(1024, 1024) == (1024, 1024)
    w, h = compose.edit_size(1920, 1080)
    assert w % 16 == 0 and h % 16 == 0 and abs(w * h - 1024 * 1024) < 40_000 and abs(w / h - 1920 / 1080) < 0.02


# --- the word rules ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text,word", [
    ("a red sports car", "car"), ("a hover truck", "truck"), ("a hovercraft", "vehicle"), ("a red pickup", "vehicle"),
    ("", "vehicle"), ("A taxi, with yellow lettering", "taxi"), ("a hover van with a car on its roof", "van"),
    ("a tractor. A car follows it", "tractor"),
])
def test_gear_noun_is_one_plain_word(text, word):
    assert dp.gear_noun(text) == word


def test_gear_noun_falls_back_to_the_name():
    assert dp.gear_noun("My grandfather drove this one every summer", "Hover Van") == "van"


@pytest.mark.parametrize("movement,name,prompt,want", [
    (["hover"], "x", "", True),
    (None, "hover truck", "", True),
    (None, "bus", "it levitates", True),
    (None, "milk float", "", False),
    (None, "wagon", "a wooden wagon with paper lanterns floating above it", False),
    (["hover", "jets"], "x", "", False),
    (["hover", "wheels"], "x", "", False),
    (["jets"], "x", "", False),
    (None, "hover car with wheels", "", False),
    (["wheels"], "hover car", "", False),
])
def test_only_hovers(movement, name, prompt, want):
    assert dp.only_hovers("vehicle", movement, name, prompt) is want


def test_only_hovers_is_for_vehicles():
    assert dp.only_hovers("prop_rigid", ["hover"], "hover board", "") is False


# --- G33: a drawing from words, through the real job --------------------------------------------------------------------


def wait_job(client: TestClient, job_id: str, timeout: float = 30.0) -> dict[str, Any]:
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "error", "cancelled"):
            return j
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish: {j}")


@pytest.fixture
def hover_looks(monkeypatch):
    """The looks in vehicle.yaml's hover_edit for this test (it ships empty)."""
    looks: list[str] = []
    real = reference.category

    def category(cid):
        c = real(cid)
        return {**c, "hover_edit": list(looks)} if cid == "vehicle" else c

    monkeypatch.setattr(reference, "category", category)
    return looks


@pytest.fixture
def engine(monkeypatch):
    calls: dict[str, Any] = {"comfy": [], "staged": [], "fail": None}

    async def stage_input(self, path, name, instance=None):
        calls["staged"].append((Path(path), name))
        return name

    async def comfy(self, graph, instance=None, poll=1.0, message="", base=0.0, span=1.0, timeout=None):
        calls["comfy"].append({"message": message, "graph": graph, "version": self.version.id})
        if message == PADS and calls["fail"] is not None:
            raise calls["fail"]
        return {"outputs": {}, "elapsed_seconds": 10.0 if message == PADS else 20.0, "prompt_id": f"p{len(calls['comfy'])}"}

    async def download_image(self, entry, node, dest, instance=None):
        figure("wide", legs="apart", **BIG).save(dest)
        return Path(dest)

    async def cutout(self, image_path, name, instance=None, base=0.0, span=0.1):
        calls.setdefault("cut", []).append(Path(image_path).name)
        dest = self.dir / f"{name}.png"
        cut(Image.open(image_path).convert("RGB")).save(dest)
        return {"cutout": dest, "white": imaging.white_composite(dest), "stats": imaging.alpha_bbox(dest)}

    monkeypatch.setattr(stage_base.StageContext, "stage_input", stage_input)
    monkeypatch.setattr(stage_base.StageContext, "comfy", comfy)
    monkeypatch.setattr(stage_base.StageContext, "download_image", download_image)
    monkeypatch.setattr(stage_base.StageContext, "cutout", cutout)
    monkeypatch.setattr(autopilot, "POLL_SECONDS", 0.1)
    return calls


@pytest.fixture
def client(settings, engine, hover_looks):
    from vgac.main import app

    with TestClient(app) as c:
        yield c


def _asset(client, name="taxi", prompt="", movement=("hover",), category="vehicle", look="painted", lock=None):
    pid = client.post("/api/projects", json={"name": "P", **({"style_lock": lock} if lock else {})}).json()["id"]
    body = {"name": name, "category": category, "style_preset": look, "prompt": prompt}
    if movement is not None:
        body["movement"] = list(movement)
    r = client.post(f"/api/projects/{pid}/assets", json=body)
    assert r.status_code == 201, r.text
    return r.json()


def _run(client, aid, **body):
    r = client.post(f"/api/assets/{aid}/stages/concept/run", json={"params": {"seed": 7}, **body})
    assert r.status_code == 200, r.text
    out = r.json()
    pairs = out if isinstance(out, list) else [out]
    for p in pairs:
        wait_job(client, p["job"]["id"])
    return [client.get(f"/api/versions/{p['version']['id']}").json() for p in pairs]


def _calls(engine, vid=None):
    return [c for c in engine["comfy"] if vid is None or c["version"] == vid]


def _messages(engine, vid=None):
    return [c["message"] for c in _calls(engine, vid)]


def test_a_vehicle_that_only_hovers_is_drawn_then_edited_once(client, engine, hover_looks, settings):
    hover_looks.append("painted")
    a = _asset(client, "Speedster", "a red sports car, low and wide")
    (v,) = _run(client, a["id"])
    assert v["status"] == "done", v.get("error")
    assert _messages(engine) == [PAINTER, PADS]
    painter, edit = _calls(engine)
    g = edit["graph"]
    # One edit with the same seed on the painter's own picture, the trial's words alone, at about one megapixel.
    assert g["pos"]["inputs"]["prompt"] == compose.HOVER.format(n="car")
    assert g["ks"]["inputs"]["seed"] == 7 and "rl_pos" in g and "e1" in g
    assert (g["lat"]["inputs"]["width"], g["lat"]["inputs"]["height"]) == (1024, 1024)
    staged = dict((n, p) for p, n in engine["staged"])
    assert staged[g["img"]["inputs"]["image"]].name == "drawn_whole.png"
    assert staged[g["img2"]["inputs"]["image"]] == DATA_DIR / compose.HOVER_DEMO
    # The edited picture is the image, and only it is cut out; the painter's picture is kept beside it.
    assert {"image", "drawn_whole", "cutout"} <= set(v["files"])
    assert engine["cut"] == ["image.png"]
    m = v["metrics"]
    assert m["hover_edit"]["prompt"] == compose.HOVER.format(n="car") and m["elapsed_seconds"] == 30.0
    assert m["prompt_final"] == v["params"]["prompt"] or m["prompt_final"].startswith(v["params"]["prompt"])
    # The painter's own prompt is today's: nothing of the edit is in it.
    assert "built without wheels" not in painter["graph"].__repr__()


def test_params_are_as_today_and_the_painter_graph_is_unchanged(client, engine, hover_looks):
    a = _asset(client, "Speedster", "a red sports car")
    (plain,) = _run(client, a["id"])
    hover_looks.append("painted")
    (edited,) = _run(client, a["id"])
    drop = ("parent_version_id",)
    assert {k: v for k, v in plain["params"].items() if k not in drop} == {k: v for k, v in edited["params"].items() if k not in drop}
    first, second = (c["graph"] for c in _calls(engine) if c["message"] == PAINTER)
    strip = lambda g: {k: ({**n, "inputs": {i: x for i, x in n["inputs"].items() if i != "filename_prefix"}}) for k, n in g.items()}  # noqa: E731
    assert strip(first) == strip(second)


def test_the_edit_is_sent_alone_without_the_projects_rules_or_look_words(client, engine, hover_looks):
    hover_looks.append("painted")
    a = _asset(client, "Speedster", "a red sports car", lock={"rules": [{"scope": "all", "add": "chrome trim everywhere", "avoid": ""}]})
    (v,) = _run(client, a["id"])
    painter, edit = _calls(engine)
    assert "chrome trim everywhere" in painter["graph"].__repr__()  # the painter is told the rule, as today
    assert edit["graph"]["pos"]["inputs"]["prompt"] == compose.HOVER.format(n="car")
    assert edit["graph"]["negr"]["class_type"] == "ConditioningZeroOut" and "neg" not in edit["graph"]


def test_the_shipped_list_is_empty_so_no_look_gets_the_edit_yet():
    import yaml

    data = yaml.safe_load((DATA_DIR / "categories" / "vehicle.yaml").read_text(encoding="utf-8"))
    assert data["hover_edit"] == []
    assert reference.category("vehicle").get("hover_edit") == []


def test_the_word_comes_from_the_name_when_the_description_names_no_vehicle(client, engine, hover_looks):
    hover_looks.append("painted")
    a = _asset(client, "hover truck", "", movement=None)
    _run(client, a["id"])
    assert _calls(engine)[-1]["graph"]["pos"]["inputs"]["prompt"] == compose.HOVER.format(n="truck")


def test_no_vehicle_word_sends_vehicle(client, engine, hover_looks):
    hover_looks.append("painted")
    a = _asset(client, "Skimmer", "")
    _run(client, a["id"])
    assert _calls(engine)[-1]["graph"]["pos"]["inputs"]["prompt"] == compose.HOVER.format(n="vehicle")


def test_a_large_drawing_is_edited_near_one_megapixel(client, engine, hover_looks):
    hover_looks.append("painted")
    a = _asset(client, "Speedster", "a car")
    _run(client, a["id"], params={"seed": 7, "width": 1536, "height": 1536})
    painter, edit = _calls(engine)
    lat = lambda g: next((n["inputs"]["width"], n["inputs"]["height"]) for n in g.values() if "width" in n["inputs"] and "height" in n["inputs"] and "batch_size" in n["inputs"])  # noqa: E731
    assert lat(painter["graph"]) == (1536, 1536) and lat(edit["graph"]) == (1024, 1024)


@pytest.mark.parametrize("looks,name,prompt,movement,category", [
    ([], "Speedster", "a car", ("hover",), "vehicle"),                 # as shipped
    (["cel"], "Speedster", "a car", ("hover",), "vehicle"),            # another look
    (["painted"], "Speedster", "a car", None, "vehicle"),              # nothing said
    (["painted"], "milk float", "", None, "vehicle"),                  # the float words alone
    (["painted"], "Speedster", "a car", ("wheels",), "vehicle"),
    (["painted"], "Speedster", "a car", ("hover", "jets"), "vehicle"),
    (["painted"], "Speedster", "a car", ("hover", "wings"), "vehicle"),
    (["painted"], "Speedster", "a car", ("hover", "rotors"), "vehicle"),
    (["painted"], "Speedster", "a car", ("hover", "water"), "vehicle"),
    (["painted"], "Speedster", "a rocket car", ("jets",), "vehicle"),
    (["painted"], "Copter", "a helicopter", ("rotors",), "vehicle"),
    (["painted"], "hover board", "a hover board", None, "prop_rigid"),
])
def test_no_edit_and_nothing_new_otherwise(client, engine, hover_looks, looks, name, prompt, movement, category):
    hover_looks.extend(looks)
    a = _asset(client, name, prompt, movement=movement, category=category)
    (v,) = _run(client, a["id"])
    assert v["status"] == "done", v.get("error")
    assert PADS not in _messages(engine)
    assert "drawn_whole" not in v["files"] and "hover_edit" not in v["metrics"]
    assert v["metrics"]["elapsed_seconds"] == 20.0


def test_try_again_fine_tune_and_each_of_two_candidates_make_one_edit_each(client, engine, hover_looks):
    hover_looks.append("painted")
    a = _asset(client, "Speedster", "a car")
    v1, v2 = _run(client, a["id"], count=2)
    for v in (v1, v2):
        assert _messages(engine, v["id"]) == [PAINTER, PADS] and "drawn_whole" in v["files"]
    (again,) = _run(client, a["id"], again_of=v1["id"])
    assert _messages(engine, again["id"]) == [PAINTER, PADS]
    r = client.post(f"/api/versions/{v1['id']}/adjust", json={"params": {}}).json()
    wait_job(client, r["job"]["id"])
    tuned = client.get(f"/api/versions/{r['version']['id']}").json()
    assert tuned["status"] == "done", tuned.get("error")
    assert _messages(engine, tuned["id"]) == [PAINTER, PADS]
    # Fine-tune draws afresh with the kept seed and edits that drawing, never the parent's edited picture.
    edit = _calls(engine, tuned["id"])[-1]["graph"]
    staged = dict((n, p) for p, n in engine["staged"])
    assert staged[edit["img"]["inputs"]["image"]].parent.name != Path(v1["files"]["image"]).parent.name
    assert staged[edit["img"]["inputs"]["image"]].name == "drawn_whole.png"


def test_a_picture_the_person_gave_and_edits_of_an_edited_picture_get_no_pads_edit(client, engine, hover_looks):
    hover_looks.append("painted")
    a = _asset(client, "Speedster", "a car")
    up = client.post(f"/api/assets/{a['id']}/stages/concept/upload", json={"image": b64(cut(figure("wide", legs="apart", **BIG)))}).json()
    wait_job(client, up["job"]["id"])
    assert PADS not in _messages(engine)
    (v,) = _run(client, a["id"])
    before = len(engine["comfy"])
    r = client.post(f"/api/versions/{v['id']}/refine", json={"instruction": "make it blue"}).json()
    wait_job(client, r["job"]["id"])
    u = client.post(f"/api/versions/{v['id']}/upscale").json()
    wait_job(client, u["job"]["id"])
    assert PADS not in [c["message"] for c in engine["comfy"][before:]]
    for vid in (r["version"]["id"], u["version"]["id"], up["version"]["id"]):
        got = client.get(f"/api/versions/{vid}").json()
        assert "hover_edit" not in got["metrics"]


@pytest.mark.parametrize("fault", [ComfyError("the engine stopped"), JobCancelled()])
def test_a_failed_or_stopped_edit_makes_no_picture_and_draws_nothing_again(client, engine, hover_looks, fault):
    hover_looks.append("painted")
    engine["fail"] = fault
    a = _asset(client, "Speedster", "a car")
    (v,) = _run(client, a["id"])
    assert v["status"] in ("error", "cancelled", "stopped") or v.get("error")
    assert "image" not in v["files"] and "drawn_whole" in v["files"]
    assert _messages(engine, v["id"]) == [PAINTER, PADS]


# --- G34: the wheels note -------------------------------------------------------------------------------------------------


class _MeshSC:
    def __init__(self, category="vehicle", movement=("hover",), name="Speedster", prompt="a car", engine="trellis"):
        self.asset = SimpleNamespace(category=category, movement=list(movement) if movement else None, name=name, prompt=prompt)
        self.version = SimpleNamespace(params={"engine": engine}, resolved={}, metrics={}, stage="mesh")
        self.said: list[str] = []

    def progress(self, fraction=None, message=None):
        self.said.append(message)

    def set_metrics(self, **kw):
        self.version.metrics.update(kw)


@pytest.fixture
def finder(monkeypatch):
    """A stand-in wheel finder: returns `found["n"]` wheels, or raises `found["error"]`."""
    from vgac import colliders
    from vgac.blender import wheelfit

    found: dict[str, Any] = {"n": 0, "error": None, "calls": 0}

    def find(surface, given=()):
        found["calls"] += 1
        if found["error"]:
            raise found["error"]
        return [object()] * found["n"], []

    monkeypatch.setattr(colliders, "load_glb_zup", lambda path: (np.zeros((3, 3)), np.array([[0, 1, 2]])))
    monkeypatch.setattr(wheelfit, "Surface", lambda v, f: (v, f))
    monkeypatch.setattr(wheelfit, "find", find)
    return found


def _measure(sc):
    asyncio.run(mesh.measure_wheels(sc, Path("model.glb")))
    return mesh.wheels_check(sc.version.metrics)


@pytest.mark.parametrize("n,row", [(0, False), (1, False), (2, True), (4, True)])
def test_the_note_shows_at_two_wheels_or_more(finder, n, row):
    finder["n"] = n
    sc = _MeshSC()
    c = _measure(sc)
    assert sc.version.metrics["wheels_left"] == n
    assert (c is not None) is row
    if row:
        assert c["name"] == "wheels_left" and c["passed"] is False and c["value"] == n
        assert c["help"] == f"The app found {n} wheels on this vehicle, which should float."


def test_a_finder_error_is_recorded_and_gives_no_row(finder):
    finder["error"] = RuntimeError("bad mesh")
    sc = _MeshSC()
    assert _measure(sc) is None
    assert "wheels_left" not in sc.version.metrics and "bad mesh" in sc.version.metrics["wheels_error"]


@pytest.mark.parametrize("kw", [
    {"movement": ("wheels",)},
    {"movement": ("hover", "wheels")},
    {"movement": ("hover", "jets")},
    {"movement": None, "name": "milk float", "prompt": ""},
    {"category": "prop_rigid"},
    {"engine": "upload"},
])
def test_the_finder_is_not_asked_otherwise(finder, kw):
    finder["n"] = 4
    sc = _MeshSC(**kw)
    assert _measure(sc) is None
    assert finder["calls"] == 0 and "wheels_left" not in sc.version.metrics


def test_the_row_is_a_note_that_stops_nothing_and_moves_no_ranking():
    row = mesh.wheels_check({"wheels_left": 4})
    ok = quality.check("triangle_budget", True, 10, 20)
    with_row, without = quality.summarise([ok, row]), quality.summarise([ok])
    assert with_row["gate_ok"] is True and with_row["checks_failed"] == [] and with_row["checks_passed"] == without["checks_passed"]
    for stop_on in ("never", "block", "warn"):
        v_with = SimpleNamespace(metrics=with_row, created_at=None)
        v_without = SimpleNamespace(metrics=without, created_at=None)
        assert autopilot._passes(v_with, stop_on) == autopilot._passes(v_without, stop_on), stop_on
    assert autopilot._rank(SimpleNamespace(metrics=with_row, created_at=None)) == autopilot._rank(SimpleNamespace(metrics=without, created_at=None))


def test_the_row_is_registered_everywhere_a_check_is():
    assert "wheels_left" in quality.NOTE_CHECKS
    assert check_tiers.tier_for("wheels_left") == "advice"
    assert check_headlines.headline_for("wheels_left") == "Wheels were found on a floating vehicle"
    assert guidance.CHECK_GUIDE["wheels_left"]["severity"] == "warn"
    assert fixnotes.NOTES["wheels_left"][0] == "by_hand"


def _glb(tmp: Path, co, faces) -> Path:
    """A GLB in glTF's frame (y up) from a mesh in Blender's (z up), as step 3 writes it."""
    v = np.stack([co[:, 0], co[:, 2], -co[:, 1]], axis=1)
    path = tmp / "model.glb"
    trimesh.Trimesh(v, faces, process=False).export(path)
    return path


def test_the_real_finder_sees_a_floating_body_on_four_wheels_and_not_the_body_alone(tmp_path):
    sys.path.insert(0, str(BACKEND / "tests"))
    from test_wheelfit import car

    for skip, want in (((), 4), ((0, 1, 2, 3), 0)):
        co, faces, _ = car(skip=skip)
        sub = tmp_path / str(len(skip))
        sub.mkdir()
        sc = _MeshSC()
        asyncio.run(mesh.measure_wheels(sc, _glb(sub, co, faces)))
        assert sc.version.metrics.get("wheels_left") == want, sc.version.metrics
    assert mesh.wheels_check({"wheels_left": 4}) is not None and mesh.wheels_check({"wheels_left": 0}) is None
