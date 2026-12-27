"""Native Pixal3D runner (vgac.pixal3d_native), its GLB turn (vgac.glb_turn) and its extras item. Stand-in program and
files; nothing is run on a card and nothing is downloaded."""

from __future__ import annotations

import io
import json
import re
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vgac import downloader, extras, glb_turn, job_object, jobs, pixal3d_native, reference

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
SHA = re.compile(r"[0-9a-f]{64}")


@pytest.fixture
def install(tmp_path, monkeypatch):
    """A scratch project folder with a stand-in install under local/pixal3d-native."""
    for k in ("VGAC_PIXAL3D_NATIVE_DIR", "VGAC_PIXAL3D_CLI", "VGAC_PIXAL3D_MODELS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(downloader, "project_dir", lambda: tmp_path)
    monkeypatch.setattr(job_object, "assign_process", lambda proc: False)
    root = tmp_path / "local" / "pixal3d-native"
    (root / "bin").mkdir(parents=True)
    (root / "bin" / pixal3d_native.CLI_NAME).write_bytes(b"MZ stand-in")
    for mode in ("sv", "mv"):
        (root / "models" / mode).mkdir(parents=True)
        (root / "models" / mode / "pixal3d-models.json").write_text("{}", encoding="utf-8")
    return root


# --- a small GLB -----------------------------------------------------------------------------------------------------


def make_glb(positions: np.ndarray, normals: np.ndarray | None = None, faces: np.ndarray | None = None,
             picture: bytes | None = None) -> bytes:
    pos = np.asarray(positions, dtype="<f4")
    chunks, views, accessors = [], [], []

    def add(data: bytes) -> int:
        off = sum(len(c) for c in chunks)
        pad = data + b"\0" * (-len(data) % 4)
        chunks.append(pad)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(data)})
        return len(views) - 1

    accessors.append({"bufferView": add(pos.tobytes()), "componentType": 5126, "count": len(pos), "type": "VEC3",
                      "min": pos.min(0).tolist(), "max": pos.max(0).tolist()})
    attrs = {"POSITION": 0}
    if normals is not None:
        accessors.append({"bufferView": add(np.asarray(normals, "<f4").tobytes()), "componentType": 5126, "count": len(normals), "type": "VEC3"})
        attrs["NORMAL"] = len(accessors) - 1
    prim: dict = {"attributes": attrs}
    if faces is not None:
        f = np.asarray(faces, "<u4").reshape(-1)
        accessors.append({"bufferView": add(f.tobytes()), "componentType": 5125, "count": len(f), "type": "SCALAR"})
        prim["indices"] = len(accessors) - 1
    doc: dict = {"asset": {"version": "2.0"}, "meshes": [{"primitives": [prim]}], "nodes": [{"mesh": 0}], "accessors": accessors}
    if picture is not None:
        doc["images"] = [{"bufferView": add(picture), "mimeType": "image/png"}]
        doc["textures"] = [{"source": 0}]
        doc["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]
        prim["material"] = 0
    doc["bufferViews"] = views
    binary = b"".join(chunks)
    doc["buffers"] = [{"byteLength": len(binary)}]
    return glb_turn.build_glb(doc, binary)


def positions_of(data: bytes, accessor: int = 0) -> np.ndarray:
    doc, binary = glb_turn.parse_glb(data)
    a = doc["accessors"][accessor]
    v = doc["bufferViews"][a["bufferView"]]
    return np.frombuffer(binary, "<f4", count=a["count"] * 3, offset=v.get("byteOffset", 0)).reshape(-1, 3)


POS = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 3.0], [-1.0, 2.0, -4.0]])
NRM = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


# --- existing runner pieces ------------------------------------------------------------------------------------------


def test_backend_watch_accepts_gpu_and_aborts_on_cpu_fallback():
    ok = pixal3d_native.BackendWatch()
    ok.feed("ggml_cuda_init: found 1 CUDA devices (Total VRAM: 10239 MiB):")
    ok.feed("[trellis] using CUDA0: NVIDIA GeForce RTX 3080 (10239 MB) [auto]")
    ok.feed("load_backend: loaded CPU backend")  # fine after a GPU was confirmed
    assert ok.gpu_seen is True

    bad = pixal3d_native.BackendWatch()
    with pytest.raises(pixal3d_native.CpuFallbackError):
        bad.feed("load_backend: loaded CPU backend")


def test_build_sv_command_shape():
    cmd = pixal3d_native.build_sv_command(
        Path("trellis-cli.exe"), Path("models/sv"), Path("in.png"), Path("out.glb"),
        seed=7, res=1024, fov_rad=0.34906585, gss=10.0,
    )
    assert cmd[0] == "trellis-cli.exe"
    assert "--sv-image" in cmd and "in.png" in cmd
    assert "--pixal3d-weights" in cmd and "sv" in cmd
    assert "--seed" in cmd and "7" in cmd
    assert cmd[-1] == "out.glb"
    dumped = pixal3d_native.with_dump(cmd, Path("out.post.bin"))
    assert dumped[-1] == "out.glb" and dumped[-3:-1] == ["--dump-post", "out.post.bin"]


def test_pixal3d_native_is_offered_only_when_installed(install):
    assert "pixal3d_native" in reference.MESH_BUILDERS
    v = reference.validate_params("mesh", {"builder": "pixal3d_native"}, "humanoid")
    assert v["builder"] == "pixal3d_native"
    (install / "bin" / pixal3d_native.CLI_NAME).unlink()
    with pytest.raises(ValueError):
        reference.validate_params("mesh", {"builder": "pixal3d_native"}, "humanoid")


def test_stage_views_and_mv_command(tmp_path):
    for name, color in (("front", (200, 40, 40, 255)), ("back", (40, 40, 200, 255))):
        im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        for x in range(32, 96):
            for y in range(16, 112):
                im.putpixel((x, y), color)
        im.save(tmp_path / f"{name}.png")

    staged = pixal3d_native.stage_views({"front": tmp_path / "front.png", "back": tmp_path / "back.png"}, tmp_path / "mv")
    assert (staged / "view_000.png").is_file()
    assert (staged / "view_180.png").is_file()
    rig = json.loads((staged / "transforms.json").read_text())
    assert [f["file_path"] for f in rig["frames"]] == ["view_000.png", "view_180.png"]

    cmd = pixal3d_native.build_mv_command(Path("trellis-cli.exe"), Path("models/mv"), staged, Path("out.glb"), seed=9)
    assert "--views" in cmd and "--pixal3d-weights" in cmd and "mv" in cmd


# --- where the files are ---------------------------------------------------------------------------------------------


def test_files_are_found_under_the_projects_own_local_folder(install, tmp_path):
    assert pixal3d_native.install_root() == tmp_path / "local" / "pixal3d-native"
    assert pixal3d_native.find_cli() == install / "bin" / pixal3d_native.CLI_NAME
    assert pixal3d_native.find_models("sv") == install / "models" / "sv"
    assert pixal3d_native.find_models("mv") == install / "models" / "mv"
    assert pixal3d_native.available("sv") and pixal3d_native.available("mv")
    assert pixal3d_native.find_post_replay() is None
    (install / "bin" / pixal3d_native.REPLAY_NAME).write_bytes(b"x")
    assert pixal3d_native.find_post_replay() == install / "bin" / pixal3d_native.REPLAY_NAME
    (install / "models" / "mv" / "pixal3d-models.json").unlink()
    assert pixal3d_native.find_models("mv") is None and not pixal3d_native.available("mv")


def test_vgac_named_overrides(install, tmp_path, monkeypatch):
    other = tmp_path / "elsewhere"
    (other / "bin").mkdir(parents=True)
    (other / "bin" / pixal3d_native.CLI_NAME).write_bytes(b"x")
    monkeypatch.setenv("VGAC_PIXAL3D_NATIVE_DIR", str(other))
    assert pixal3d_native.find_cli() == other / "bin" / pixal3d_native.CLI_NAME
    assert pixal3d_native.find_models("sv") is None
    monkeypatch.setenv("VGAC_PIXAL3D_MODELS", str(install / "models"))
    assert pixal3d_native.find_models("mv") == install / "models" / "mv"
    monkeypatch.setenv("VGAC_PIXAL3D_CLI", str(tmp_path / "missing.exe"))
    assert pixal3d_native.find_cli() is None


def test_nothing_points_into_another_projects_folder():
    # The Apache-2.0 credit names AssetFurnace's repository; no path into its folder on disk may remain.
    for rel in ("vgac/pixal3d_native.py", "vgac/stages/mesh.py", "vgac/glb_turn.py"):
        text = (BACKEND / rel).read_text(encoding="utf-8").replace("github.com/Bingeljell/image-to-3dlab", "")
        assert "image-to-3dlab" not in text, rel
        assert "image_to_3dlab" not in text.replace("(image_to_3dlab/", "("), rel


# --- the facing turn -------------------------------------------------------------------------------------------------


def test_turn_glb_turns_vertices_normals_and_bounds_once():
    data = make_glb(POS, NRM)
    turned = glb_turn.turn_glb(data)
    want = POS * np.array([-1.0, 1.0, -1.0])
    assert np.allclose(positions_of(turned, 0), want)
    assert np.allclose(positions_of(turned, 1), NRM * np.array([-1.0, 1.0, -1.0]))
    doc, _ = glb_turn.parse_glb(turned)
    assert doc["accessors"][0]["min"] == want.min(0).tolist() and doc["accessors"][0]["max"] == want.max(0).tolist()
    assert glb_turn.faces_front(doc)
    assert glb_turn.turn_glb(turned) == turned  # a second turn changes nothing


def test_turn_glb_refuses_node_transforms():
    doc, binary = glb_turn.parse_glb(make_glb(POS))
    doc["nodes"][0]["rotation"] = [0, 1, 0, 0]
    with pytest.raises(ValueError):
        glb_turn.turn_glb(glb_turn.build_glb(doc, binary))


def test_face_front_turns_the_model_and_its_cameras_together(tmp_path):
    glb = tmp_path / "model.glb"
    glb.write_bytes(make_glb(POS, NRM))
    views = tmp_path / "model.svviews"
    views.mkdir()
    cam = [[1.0, 0.0, 0.0, 0.1], [0.0, 0.0, -1.0, -2.8], [0.0, 1.0, 0.0, 0.3], [0.0, 0.0, 0.0, 1.0]]
    (views / "transforms.json").write_text(json.dumps({"frames": [{"file_path": "v.png", "transform_matrix": cam}]}))
    pixal3d_native.face_front(glb)
    assert np.allclose(positions_of(glb.read_bytes()), POS * np.array([-1.0, 1.0, -1.0]))
    rig = json.loads((views / "transforms.json").read_text())
    assert rig[glb_turn.CAMERA_KEY] is True
    assert np.allclose(rig["frames"][0]["transform_matrix"], np.diag([-1.0, -1.0, 1.0, 1.0]) @ np.array(cam))
    # A point the camera saw in GLB space keeps its place in the camera's view after both turn: GLB (x, y, z) is view
    # (-x, z, y), and both the point and the camera got half a turn.
    p_glb = POS[0]
    view_of = lambda p: np.array([-p[0], p[2], p[1], 1.0])  # noqa: E731
    before = np.linalg.inv(np.array(cam)) @ view_of(p_glb)
    after = np.linalg.inv(np.array(rig["frames"][0]["transform_matrix"])) @ view_of(p_glb * np.array([-1.0, 1.0, -1.0]))
    assert np.allclose(before, after)
    pixal3d_native.face_front(glb)  # twice: still turned once
    assert np.allclose(positions_of(glb.read_bytes()), POS * np.array([-1.0, 1.0, -1.0]))
    assert np.allclose(json.loads((views / "transforms.json").read_text())["frames"][0]["transform_matrix"], rig["frames"][0]["transform_matrix"])


# --- post-replay ---------------------------------------------------------------------------------------------------


def test_convert_replay_glb_lands_on_the_turned_model_and_frame_check_catches_a_wrong_turn():
    raw = glb_turn.turn_glb(make_glb(POS, NRM, faces=[[0, 1, 2]]))
    # post-replay writes its own frame; REPLAY_FRAME maps it onto the turned model, so its inverse makes a stand-in
    turned_pos = positions_of(raw).astype(np.float64)
    replay_pos = turned_pos @ np.linalg.inv(pixal3d_native.REPLAY_FRAME).T
    converted = pixal3d_native.convert_replay_glb(make_glb(replay_pos, NRM, faces=[[0, 1, 2]]))
    assert np.allclose(positions_of(converted), turned_pos, atol=1e-5)
    assert pixal3d_native.frame_problem(glb_turn.glb_bounds(raw), glb_turn.glb_bounds(converted)) is None
    wrong = glb_turn.glb_bounds(make_glb(turned_pos * np.array([-1.0, 1.0, -1.0])))
    assert "turned round" in pixal3d_native.frame_problem(glb_turn.glb_bounds(raw), wrong)


def test_dump_problem_reads_the_header(tmp_path):
    dump = tmp_path / "m.post.bin"
    dump.write_bytes(struct.pack("<4i", 3, 1, 0, 64) + b"\0" * (12 * 3 + 12))
    assert pixal3d_native.dump_problem(dump) is None
    dump.write_bytes(struct.pack("<4i", 3, 1, 0, 64) + b"\0" * 10)
    assert "not written completely" in pixal3d_native.dump_problem(dump)


# --- run_native with a stand-in program ------------------------------------------------------------------------------


class FakeProc:
    def __init__(self, code: int | None = 0, on_start=None):
        self.pid = 999999
        self.returncode = None
        self._code = code
        if on_start:
            on_start()

    def poll(self):
        if self._code is None:
            return None
        self.returncode = self._code
        return self._code


def picture(tmp_path) -> Path:
    p = tmp_path / "in.png"
    Image.new("RGBA", (8, 8), (255, 0, 0, 255)).save(p)
    return p


def test_timeout_ends_the_whole_process_tree(install, tmp_path, monkeypatch):
    killed, started = [], []
    monkeypatch.setattr(jobs, "kill_process", lambda proc: killed.append(proc))

    def popen(cmd, **kw):
        started.append(kw)
        return FakeProc(code=None)

    with pytest.raises(TimeoutError):
        pixal3d_native.run_native(picture(tmp_path), tmp_path / "v" / "model.glb", timeout_s=0.01, popen=popen)
    assert len(killed) == 1 and killed[0].pid == 999999
    kw = started[0]
    assert kw["creationflags"] == pixal3d_native._no_window()
    env = kw["env"]
    assert env["TEMP"] == env["TMP"] == str(tmp_path / "v" / "pixal3d_native_tmp")
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_a_stop_ends_the_whole_process_tree(install, tmp_path, monkeypatch):
    killed = []
    monkeypatch.setattr(jobs, "kill_process", lambda proc: killed.append(proc))

    def stop():
        raise jobs.JobCancelled()

    with pytest.raises(jobs.JobCancelled):
        pixal3d_native.run_native(picture(tmp_path), tmp_path / "v" / "model.glb", check_cancelled=stop,
                                  popen=lambda cmd, **kw: FakeProc(code=None))
    assert len(killed) == 1


def test_child_env_keeps_only_what_the_program_needs(tmp_path):
    base = {"SystemRoot": "C:\\Windows", "PATH": "C:\\Windows\\System32", "OPENAI_API_KEY": "secret", "PYTHONPATH": "x",
            "PIXAL3D_STEPS": "4", "LOCALAPPDATA": "C:\\Users\\u\\AppData\\Local"}
    env = pixal3d_native.child_env(tmp_path / "bin" / "trellis-cli.exe", tmp_path / "t", 1, dump=True, base=base)
    assert "OPENAI_API_KEY" not in env and "PYTHONPATH" not in env and "PIXAL3D_STEPS" not in env
    assert env["SYSTEMROOT"] == "C:\\Windows" and env["LOCALAPPDATA"].endswith("Local")
    assert env["PATH"].split(";" if ";" in env["PATH"] else ":")[0] == str(tmp_path / "bin")
    assert env["CUDA_VISIBLE_DEVICES"] == "1" and env[pixal3d_native.DUMP_ENV] == "1"
    assert pixal3d_native.DUMP_ENV not in pixal3d_native.child_env(tmp_path / "c.exe", tmp_path, None, dump=False, base=base)


def test_a_finished_run_is_turned_and_left_to_prep_without_post_replay(install, tmp_path, monkeypatch):
    out = tmp_path / "v" / "model.glb"

    def popen(cmd, **kw):
        assert "--dump-post" not in cmd  # no post-replay beside the program: no dump asked for
        return FakeProc(code=0, on_start=lambda: Path(cmd[-1]).write_bytes(make_glb(POS, NRM)))

    res = pixal3d_native.run_native(picture(tmp_path), out, target_faces=20000, popen=popen)
    assert res["mode"] == "sv" and res["facing"] == "+Z"
    assert res["decimation"]["route"] == "prep" and "post-replay" in res["decimation"]["why"]
    assert np.allclose(positions_of(out.read_bytes()), POS * np.array([-1.0, 1.0, -1.0]))
    assert not (tmp_path / "v" / "pixal3d_native_tmp").exists()


def test_post_replay_brings_the_model_to_the_target(install, tmp_path, monkeypatch):
    cli = install / "bin" / pixal3d_native.CLI_NAME
    cli.write_bytes(b"MZ ... " + pixal3d_native.DUMP_ENV.encode() + b" ...")
    (install / "bin" / pixal3d_native.REPLAY_NAME).write_bytes(b"MZ")
    out = tmp_path / "v" / "model.glb"
    png = io.BytesIO()
    Image.new("RGB", (4, 4), (10, 200, 30)).save(png, "PNG")
    calls = []

    def popen(cmd, **kw):
        calls.append(cmd)
        if Path(cmd[0]).name == pixal3d_native.CLI_NAME:
            assert kw["env"][pixal3d_native.DUMP_ENV] == "1"
            dump = Path(cmd[cmd.index("--dump-post") + 1])

            def write():
                Path(cmd[-1]).write_bytes(make_glb(POS, NRM, faces=[[0, 1, 2]]))
                dump.write_bytes(struct.pack("<4i", 3, 1, 0, 64) + b"\0" * 48)
            return FakeProc(0, write)
        # post-replay: the same triangle in its own frame, with its own baked picture
        assert cmd[cmd.index("--faces") + 1] == "20000" and cmd[cmd.index("--atlas") + 1] == "1024"
        turned = POS * np.array([-1.0, 1.0, -1.0])
        replay_pos = turned @ np.linalg.inv(pixal3d_native.REPLAY_FRAME).T
        return FakeProc(0, lambda: Path(cmd[2]).write_bytes(make_glb(replay_pos, NRM, faces=[[0, 1, 2]], picture=png.getvalue())))

    res = pixal3d_native.run_native(picture(tmp_path), out, target_faces=20000, atlas=1024, popen=popen)
    assert len(calls) == 2
    assert res["decimation"]["route"] == "post-replay" and res["decimation"]["triangles"] == 1
    assert np.allclose(positions_of(out.read_bytes()), POS * np.array([-1.0, 1.0, -1.0]), atol=1e-5)
    assert res["base_color"] is not None and Image.open(res["base_color"]).getpixel((0, 0))[:3] == (10, 200, 30)
    assert not out.with_suffix(".post.bin").exists()


# --- the extras item -------------------------------------------------------------------------------------------------


def test_the_lock_pins_every_file_with_its_source():
    lock = json.loads((PROJECT / "setup" / "pixal3d-native-lock.json").read_text(encoding="utf-8"))
    assert "DINOv3" in lock["licence"] and "MIT" in lock["licence"] and lock["gate"] == "dinov3" and lock["min_driver"] == "575"
    prog = lock["program"]
    assert prog["release"] == "pixal3d-nvidia-c89126d-r2"
    assert prog["zip"]["url"] == ("https://github.com/Bingeljell/image-to-3dlab/releases/download/pixal3d-nvidia-c89126d-r2/"
                                  "pixal3d-cuda12-windows-x64.zip")
    assert SHA.fullmatch(prog["zip"]["sha256"]) and prog["zip"]["size"] > 0
    names = {f["path"] for f in prog["files"]}
    assert {"trellis-cli.exe", "post-replay.exe", "ggml-cuda.dll", "cudart64_12.dll"} <= names
    for f in prog["files"]:
        assert SHA.fullmatch(f["sha256"]) and f["size"] > 0
    for mode, ms in lock["models"].items():
        for f in ms["files"]:
            assert SHA.fullmatch(f["sha256"]) and f["size"] > 0, (mode, f["path"])
            assert f["url"].startswith(f"https://huggingface.co/{ms['repo']}/resolve/{ms['revision']}/")
    sv = {f["path"]: f for f in lock["models"]["sv"]["files"]}
    assert sv["dinov3.gguf"].get("optin") == "dinov3" and "DINOV3_LICENSE.md" in sv
    assert set(lock["models"]["mv"]["shared_with_sv"]) <= set(sv)
    mv = {f["path"] for f in lock["models"]["mv"]["files"]}
    assert {"pixal3d_ss_flow_mv.gguf", "pixal3d-models.json"} <= mv


def test_the_models_yaml_entries_name_the_native_sets():
    for mid in ("pixal3d_native_sv", "pixal3d_native_mv"):
        rec = reference.model_record(mid)
        assert "DINOv3" in rec["licence"] and rec["name"].startswith("Pixal3D native")
        assert reference.models()[mid]["source"].startswith("https://huggingface.co/raven38/")


def _tiny_lock(tmp_path) -> dict:
    files = {"trellis-cli.exe": b"cli", "post-replay.exe": b"replay"}
    zpath = tmp_path / "pixal3d-cuda12-windows-x64.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for n, b in files.items():
            z.writestr(n, b)
    import hashlib

    def pin(b: bytes) -> dict:
        return {"size": len(b), "sha256": hashlib.sha256(b).hexdigest()}
    sv = {"pixal3d-models.json": b"{}", "dinov3.gguf": b"enc"}
    mv = {"pixal3d-models.json": b"{ }"}
    lock = {"licence": "MIT; DINOv3 License", "gate": "dinov3", "page": "https://example.invalid",
            "program": {"release": "r", "page": "", "zip": {"file": zpath.name, "url": "https://example.invalid/z", **pin(zpath.read_bytes())},
                        "files": [{"path": n, **pin(b)} for n, b in files.items()]},
            "models": {"sv": {"page": "", "files": [{"path": n, "url": f"https://example.invalid/{n}", **pin(b),
                                                     **({"optin": "dinov3"} if n == "dinov3.gguf" else {})} for n, b in sv.items()]},
                       "mv": {"page": "", "files": [{"path": n, "url": f"https://example.invalid/mv/{n}", **pin(b)} for n, b in mv.items()],
                              "shared_with_sv": ["dinov3.gguf"]}}}
    return lock, zpath, sv, mv


def test_the_extras_item_unpacks_by_pin_links_shared_files_and_counts_as_installed(tmp_path, monkeypatch):
    for k in ("VGAC_PIXAL3D_NATIVE_DIR", "VGAC_PIXAL3D_CLI", "VGAC_PIXAL3D_MODELS"):
        monkeypatch.delenv(k, raising=False)
    proj = tmp_path / "proj"
    monkeypatch.setattr(downloader, "project_dir", lambda: proj)
    lock, zpath, sv, mv = _tiny_lock(tmp_path)
    assert not extras.native_installed(lock)
    assert extras.unpack_native(zpath, lock) and (pixal3d_native.bin_dir() / "trellis-cli.exe").read_bytes() == b"cli"
    for mode, files in (("sv", sv), ("mv", mv)):
        for n, b in files.items():
            (pixal3d_native.models_dir(mode)).mkdir(parents=True, exist_ok=True)
            (pixal3d_native.models_dir(mode) / n).write_bytes(b)
    extras.link_native_shared(lock)
    assert (pixal3d_native.models_dir("mv") / "dinov3.gguf").read_bytes() == b"enc"
    assert extras.native_installed(lock)
    assert extras.unpack_native(zpath, lock) == []  # already there: nothing written again
    # a zip whose file differs from its pin is refused before anything is written
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("trellis-cli.exe", b"clx")
        z.writestr("post-replay.exe", b"replay")
    (pixal3d_native.bin_dir() / "trellis-cli.exe").unlink()
    with pytest.raises(downloader.DownloadError):
        extras.unpack_native(bad, lock)
    assert not (pixal3d_native.bin_dir() / "trellis-cli.exe").exists()


def test_the_encoder_is_not_fetched_without_the_typed_sentence(tmp_path, monkeypatch):
    for k in ("VGAC_PIXAL3D_NATIVE_DIR", "VGAC_PIXAL3D_CLI", "VGAC_PIXAL3D_MODELS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(downloader, "project_dir", lambda: tmp_path / "proj")
    lock, *_ = _tiny_lock(tmp_path)
    monkeypatch.setattr(extras, "native_lock", lambda: lock)
    monkeypatch.setattr(extras.models_setup, "accepted_for", lambda typed: {"dinov3"} if typed.get("dinov3") else set())
    row = extras.native_row()
    assert row["id"] == "pixal3d_native" and not row["installed"] and "DINOv3" in row["blocked"] and "575" in row["what"]
    specs = extras.native_model_specs(lock)
    assert [s.optin for s in specs if s.dest.name == "dinov3.gguf"] == [True]
    job = extras.start_native({}, opener=lambda url, start: (_ for _ in ()).throw(AssertionError("no network")), wait=True)
    assert job.state == "failed" and job.error["code"] == "licence"


def test_the_start_route_is_this_items_own_and_takes_an_empty_body(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    monkeypatch.setattr(downloader, "project_dir", lambda: tmp_path)  # no pin list here: refused in words, not 404
    a = FastAPI()
    a.include_router(extras.router)
    r = TestClient(a).post("/api/extras/pixal3d_native/start")
    assert r.status_code == 400 and "pixal3d-native-lock.json" in r.json()["detail"]
