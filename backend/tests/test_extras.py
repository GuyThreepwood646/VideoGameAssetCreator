"""The extra downloads of the setup box (extras.py): the shipped list entries and pins, the animation zip check and unpack,
the item finder steps and the routes. Stand-in files and a stand-in network; nothing real is downloaded or installed."""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vgac import downloader, extras, finder_setup, item_suggest, pixal3d
from vgac.downloader import DownloadError

PROJECT = Path(__file__).resolve().parents[2]
REAL = json.loads((PROJECT / "setup" / "downloads.json").read_text(encoding="utf-8"))
LOCK = json.loads((PROJECT / "setup" / "finder-lock.json").read_text(encoding="utf-8"))
SHA = re.compile(r"[0-9a-f]{64}")


# --- the shipped list ------------------------------------------------------------------------------------------------


def test_the_starter_set_holds_the_four_view_builder_with_pins_sizes_and_licences():
    s = next(s for s in REAL["sets"] if s["id"] == extras.PIXAL3D_SET)
    assert s["required"] is True and s.get("gate") == "dinov3" and set(extras.PIXAL3D_ITEMS) <= set(s["items"])
    assert not any(x["id"] == "pixal3d" for x in REAL["sets"]) and extras.PIXAL3D_LICENCE
    entries = [REAL["models"][i.removeprefix("model:")] for i in extras.PIXAL3D_ITEMS]
    assert {e["save_as"] for e in entries} == set(pixal3d.FILES.values())
    for e in entries:
        assert SHA.fullmatch(e["sha256"]) and e["size"] > 0 and e["licence"] and e["url"].startswith("https://huggingface.co/Comfy-Org/")
    for e in entries:  # each goes in the folder the app looks for it in
        assert pixal3d.FILES[e["dest"]] == e["save_as"]


def test_every_set_names_only_entries_that_exist():
    kinds = {"model": "models", "addon": "addons", "project_file": "project_files"}
    for s in REAL["sets"]:
        for item in s["items"]:
            kind, key = item.split(":", 1)
            assert key in REAL[kinds[kind]], (s["id"], item)


def test_the_animation_packs_pin_every_file_and_match_the_configured_paths():
    config = yaml.safe_load((PROJECT / "backend" / "config.yaml").read_text(encoding="utf-8"))
    for key, pack in REAL["animation_packs"].items():
        assert pack["licence"] and pack["size_mb"] > 0 and pack["files"]
        for f in pack["files"]:
            assert SHA.fullmatch(f["sha256"]) and f["size"] > 0
        configured = config["clips_libraries"][key]
        assert configured in {f"data/animations/{key}/{pack['folder']}/{f['path']}" for f in pack["files"]}


def test_the_animal_clips_are_all_pinned():
    for pack in REAL["creature_clip_packs"].values():
        assert pack["licence"]
        for f in pack["files"]:
            assert SHA.fullmatch(f["sha256"]) and f["size"] > 0


def test_the_finder_lock_has_one_pinned_wheel_for_each_pinned_package():
    pins = finder_setup.read_pins((PROJECT / finder_setup.REQUIREMENTS).read_text(encoding="utf-8"))
    locked = {finder_setup._canon(w["name"]): w["version"] for w in LOCK["wheels"]}
    assert locked == pins and len(LOCK["wheels"]) == len(pins)
    for w in LOCK["wheels"]:
        assert SHA.fullmatch(w["sha256"]) and w["size"] > 0 and w["licence"] and w["file"].endswith(".whl")
        assert w["url"].startswith(("https://files.pythonhosted.org/", "https://download.pytorch.org/", "https://download-r2.pytorch.org/"))
    finder = [v for k, v in REAL["project_files"].items() if k.startswith("finder_")]
    assert finder and all(SHA.fullmatch(v["sha256"]) and v["size"] > 0 and v["licence"] for v in finder)


# --- a stand-in project ----------------------------------------------------------------------------------------------

FBX, GLB, LIC, CLIP = b"fbx" * 100, b"glTF" * 50, b"CC0\n", b"clip" * 20
MODEL, WHEEL = b"weights" * 30, b"wheel" * 40


def pin(data: bytes) -> dict:
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    snap = "local/finder/hf/hub/models--x--y/snapshots/" + "a" * 40
    lst = {
        "animation_packs": {"ual1": {"name": "Moves one", "what": "Moves.", "author": "Q", "licence": "CC0 1.0", "page": "https://page",
                                     "size_mb": 1, "check_file": "UAL1.fbx", "folder": "Lib[Standard]",
                                     "files": [{"path": "Unity/UAL1.fbx", **pin(FBX)}, {"path": "Unreal-Godot/UAL1.glb", **pin(GLB)},
                                               {"path": "License.txt", **pin(LIC)}]}},
        "creature_clip_packs": {"m2m": {"name": "Animal clips", "what": "Clips.", "author": "M", "licence": "CC0 1.0", "page": "https://page",
                                        "base_url": "https://fake/assets/", "dest": "data/animations/m2m",
                                        "files": [{"path": "fox/animations/walk.glb", **pin(CLIP)}]}},
        "project_files": {"finder_model": {"name": "Finder weights", "url": "https://fake/model.safetensors", "dest": snap,
                                           "save_as": "model.safetensors", "licence": "Apache-2.0", **pin(MODEL)}},
    }
    (tmp_path / "setup").mkdir()
    (tmp_path / "setup" / "downloads.json").write_text(json.dumps(lst), encoding="utf-8")
    (tmp_path / "setup" / "finder-lock.json").write_text(json.dumps(
        {"wheels": [{"name": "thing", "version": "1.0", "file": "thing-1.0-py3-none-any.whl", "url": "https://fake/thing-1.0-py3-none-any.whl",
                     "licence": "MIT", **pin(WHEEL)}]}), encoding="utf-8")
    settings = SimpleNamespace(clips_libraries={}, creature_clips_dir=None, finder_python=None, finder_models=None, instances={})
    monkeypatch.setattr(extras, "get_settings", lambda: settings)
    monkeypatch.setattr(downloader, "get_settings", lambda: settings)
    monkeypatch.setattr(downloader, "project_dir", lambda: tmp_path)
    monkeypatch.setattr(downloader, "models_root", lambda: None)
    monkeypatch.setattr(downloader, "free_bytes", lambda p: 10**13)
    monkeypatch.setattr(pixal3d, "available", lambda fresh=False: False)
    downloader.JOBS.clear()
    yield tmp_path
    downloader.JOBS.clear()


class Net:
    FILES = {"walk.glb": CLIP, "model.safetensors": MODEL, "thing-1.0-py3-none-any.whl": WHEEL}

    def __init__(self) -> None:
        self.log: list[str] = []

    def __call__(self, url: str, start: int):
        self.log.append(url)
        data = self.FILES[url.rsplit("/", 1)[1]]
        r = io.BytesIO(data[start:])
        r.status = 206 if start else 200
        r.headers = {"Content-Length": str(len(data) - start)}
        return r


def make_zip(path: Path, files: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


GOOD = {"Wrapper/Unity/UAL1.fbx": FBX, "Wrapper/Unreal-Godot/UAL1.glb": GLB, "Wrapper/License.txt": LIC,
        "Wrapper/Extra/License.txt": b"other", "Wrapper/Unity/UAL1_RM.fbx": b"not wanted", "../climb.txt": b"x"}


def app() -> TestClient:
    a = FastAPI()
    a.include_router(extras.router)
    return TestClient(a)


def rows(client: TestClient) -> dict[str, dict]:
    return {r["id"]: r for r in client.get("/api/extras").json()["items"]}


# --- the animation zip -----------------------------------------------------------------------------------------------


def test_the_pinned_files_are_taken_out_of_the_zip_and_nothing_else(world):
    written = extras.unpack_animation(make_zip(world / "a.zip", GOOD), "ual1")
    folder = world / "data" / "animations" / "ual1" / "Lib[Standard]"
    assert sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()) == [
        "License.txt", "Unity/UAL1.fbx", "Unreal-Godot/UAL1.glb"]
    assert len(written) == 3 and (folder / "Unity" / "UAL1.fbx").read_bytes() == FBX
    assert not list(world.rglob("climb.txt"))
    assert extras.unpack_animation(world / "a.zip", "ual1") == []  # already there: left as it is


@pytest.mark.parametrize("files", [
    {**GOOD, "Wrapper/Unity/UAL1.fbx": b"xbf" * 100},  # same size, other contents
    {k: v for k, v in GOOD.items() if not k.endswith("UAL1.glb")},
])
def test_a_zip_that_does_not_match_the_pins_writes_nothing(world, files):
    with pytest.raises(DownloadError) as e:
        extras.unpack_animation(make_zip(world / "a.zip", files), "ual1")
    assert e.value.code == "bad_checksum" and "Setup-Extras" in e.value.fix
    assert not (world / "data").exists()


def test_a_file_that_is_not_a_zip_is_refused(world):
    (world / "a.zip").write_bytes(b"hello")
    with pytest.raises(DownloadError) as e:
        extras.unpack_animation(world / "a.zip", "ual1")
    assert e.value.code == "not_zip"


def test_another_file_in_the_way_is_not_replaced(world):
    target = world / "data" / "animations" / "ual1" / "Lib[Standard]" / "Unity" / "UAL1.fbx"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"mine")
    with pytest.raises(DownloadError) as e:
        extras.unpack_animation(make_zip(world / "a.zip", GOOD), "ual1")
    assert e.value.code == "in_the_way" and target.read_bytes() == b"mine"


# --- the routes ------------------------------------------------------------------------------------------------------


def test_every_row_has_a_size_a_licence_and_a_state_and_looking_downloads_nothing(world, monkeypatch):
    net = Net()
    monkeypatch.setattr(downloader, "default_open", net)
    got = rows(app())
    assert set(got) == {"pixal3d", "pixal3d_native", "animation_ual1", "item_finder", "creature_clips", "ultra_detail"}
    for r in got.values():
        assert r["licence"] is not None and r["installed"] is False and r["state"] == "idle"
    assert got["creature_clips"]["size"] == len(CLIP) and got["animation_ual1"]["how"] == "zip"
    assert "No ComfyUI" in got["pixal3d"]["blocked"] and "one picture" in got["pixal3d"]["what"]
    assert net.log == []


def test_the_animal_clips_download_against_their_pins(world, monkeypatch):
    monkeypatch.setattr(downloader, "default_open", Net())
    c = app()
    assert c.post("/api/extras/creature_clips/start").status_code == 200
    downloader.JOBS["extra-creature_clips"].thread.join(10)
    assert (world / "data" / "animations" / "m2m" / "fox" / "animations" / "walk.glb").read_bytes() == CLIP
    r = rows(c)["creature_clips"]
    assert r["installed"] and r["state"] == "done"


def test_a_damaged_clip_is_reported_and_not_kept(world, monkeypatch):
    net = Net()
    net.FILES = {"walk.glb": b"x" * len(CLIP)}
    monkeypatch.setattr(downloader, "default_open", net)
    c = app()
    c.post("/api/extras/creature_clips/start")
    downloader.JOBS["extra-creature_clips"].thread.join(10)
    r = rows(c)["creature_clips"]
    assert not r["installed"] and r["state"] == "failed" and "not the original file" in r["error"]["message"]
    assert not (world / "data" / "animations" / "m2m" / "fox" / "animations" / "walk.glb").exists()


def test_the_zip_route_unpacks_then_removes_the_upload(world):
    c = app()
    data = make_zip(world / "a.zip", GOOD).read_bytes()
    r = c.post("/api/extras/animation_ual1/zip", content=data)
    assert r.status_code == 200 and {i["id"]: i for i in r.json()["items"]}["animation_ual1"]["installed"]
    assert not (world / "data" / "animations" / "ual1" / ".upload.zip").exists()
    bad = c.post("/api/extras/animation_ual1/zip", content=b"nonsense")
    assert bad.status_code == 400 and "not a zip" in bad.json()["detail"]
    assert c.post("/api/extras/animation_nope/zip", content=data).status_code == 404
    assert c.post("/api/extras/item_finder/zip", content=data).status_code == 404


def test_unknown_downloads_and_the_unlinked_comfyui_are_refused(world):
    c = app()
    assert c.post("/api/extras/nope/start").status_code == 404
    assert c.post("/api/extras/animation_ual1/start").status_code == 404
    r = c.post("/api/extras/pixal3d/start")
    assert r.status_code == 400 and "ComfyUI" in r.json()["detail"]
    assert c.post("/api/extras/creature_clips/stop").status_code == 200


def test_adding_the_four_view_builder_fetches_only_its_files_of_the_starter_set(world, monkeypatch):
    got: list = []
    monkeypatch.setattr(extras.models_setup, "start_set", lambda set_id, typed, only=None: got.append((set_id, only)))
    assert app().post("/api/extras/pixal3d/start").status_code == 200
    assert got == [("starter", ["model:pixal3d_mv", "model:pixal3d_dino", "model:moge2"])]


def test_the_four_view_builder_points_to_the_sentence_box_while_its_gated_file_is_missing(world, monkeypatch):
    (world / "setup" / "downloads.json").write_text(json.dumps(REAL), encoding="utf-8")
    (world / "models").mkdir()
    monkeypatch.setattr(downloader, "models_root", lambda: world / "models")
    monkeypatch.setattr(extras.models_setup, "read_roots", lambda root: {"typed": {}, "bases": [root]})
    net = Net()
    monkeypatch.setattr(downloader, "default_open", net)
    c = app()
    assert rows(c)["pixal3d"]["blocked"] == extras.PIXAL3D_SENTENCE and "Starter set" in extras.PIXAL3D_SENTENCE
    r = c.post("/api/extras/pixal3d/start")
    assert r.status_code == 400 and r.json()["detail"] == extras.PIXAL3D_SENTENCE
    assert net.log == [] and not downloader.JOBS


# --- the item finder -------------------------------------------------------------------------------------------------


def fake_run(calls: list, fail_on: str = ""):
    def run(argv, cwd, env, log_path, cancel, timeout):
        calls.append((argv, env))
        if fail_on and fail_on in argv:
            return 1
        if "venv" in argv:
            py = finder_setup.venv_python()
            py.parent.mkdir(parents=True, exist_ok=True)
            py.write_bytes(b"")
        return 0

    return run


@pytest.fixture
def can_set_up(world, monkeypatch):
    monkeypatch.setattr(extras, "finder_blocked", lambda: "")
    return world


def test_the_finder_is_set_up_from_pinned_files_offline(can_set_up):
    world, calls, net = can_set_up, [], Net()
    job = extras.start_finder(opener=net, run=fake_run(calls), wait=True)
    assert job.state == "done", job.error
    install = next(a for a, _ in calls if "install" in a)
    assert {"--no-index", "--require-hashes", "--no-deps"} <= set(install)
    assert calls[-1][1]["HF_HUB_OFFLINE"] == "1"
    assert Path(calls[0][1]["TEMP"]).is_relative_to(world)
    assert f"--hash=sha256:{hashlib.sha256(WHEEL).hexdigest()}" in (world / "local" / "finder" / "requirements.lock.txt").read_text()
    assert extras.finder_installed() and not (world / "local" / "finder" / "wheels").exists()
    refs = world / "local" / "finder" / "hf" / "hub" / "models--x--y" / "refs" / "main"
    assert refs.read_text() == "a" * 40


def test_a_failed_install_is_not_called_installed_and_can_be_tried_again(can_set_up, monkeypatch):
    world, net = can_set_up, Net()
    job = extras.start_finder(opener=net, run=fake_run([], fail_on="install"), wait=True)
    assert job.state == "failed" and "item-finder-setup.log" in job.error["fix"]
    assert not extras.finder_installed()
    monkeypatch.setattr(item_suggest, "FINDER_DIR", world / "local" / "finder")
    (world / "local" / "finder" / "hf" / "hub" / "models--IDEA-Research--grounding-dino-tiny").mkdir(parents=True)
    (world / "local" / "finder" / "hf" / "hub" / "models--facebook--sam2.1-hiera-small").mkdir(parents=True)
    assert not item_suggest.installed(SimpleNamespace())  # half made: not offered
    again = extras.start_finder(opener=net, run=fake_run([]), wait=True)
    assert again.state == "done" and item_suggest.installed(SimpleNamespace())


def test_an_environment_with_other_packages_is_left_for_the_person(can_set_up, monkeypatch):
    py = finder_setup.venv_python()
    py.parent.mkdir(parents=True)
    py.write_bytes(b"theirs")
    monkeypatch.setattr(finder_setup, "installed_versions", lambda p: {"thing": "0.9"})
    job = extras.start_finder(opener=Net(), run=fake_run([]), wait=True)
    assert job.state == "failed" and job.error["code"] == "env_differs" and py.read_bytes() == b"theirs"
