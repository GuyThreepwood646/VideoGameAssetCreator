"""A ComfyUI install and model folders the person linked from outside the project keep working with the network-path
checks (safepath.py, host_guard.py, machine_migrate.py): only network paths are refused, never local folders."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from vgac import instances, machine_migrate, safepath
from vgac.config import EngineConfig

PACK = Path(__file__).resolve().parents[2] / "comfy-nodes" / "vgac-nodes"
_spec = importlib.util.spec_from_file_location("vgac_nodes_host_guard_linked", PACK / "host_guard.py")
host_guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(host_guard)


def _outside(tmp_path: Path) -> tuple[Path, Path, Path]:
    comfy = tmp_path / "Other Drive" / "ComfyUI-Install"
    (comfy / "ComfyUI").mkdir(parents=True)
    models = tmp_path / "Other Drive" / "Models"
    (models / "checkpoints").mkdir(parents=True)
    paths = comfy / "extra_model_paths.yaml"
    paths.write_text(f"mine:\n  base_path: {models.as_posix()}\n  checkpoints: checkpoints\n", encoding="utf-8")
    return comfy, models, paths


def test_a_linked_install_and_its_model_folders_outside_the_project_start_as_set(settings, tmp_path, monkeypatch):
    comfy, models, paths = _outside(tmp_path)
    inst = settings.instances["b"].model_copy(update={"engine": EngineConfig(comfy_dir=comfy, extra_model_paths=paths)})
    monkeypatch.setitem(settings.instances, "b", inst)
    argv, cwd, _ = instances.engine_command(settings, "b")
    assert Path(cwd) == comfy
    assert argv[argv.index("--extra-model-paths-config") + 1] == str(paths)
    assert argv[argv.index("--listen") + 1] == "127.0.0.1"
    # the app's own requests to that engine pass the node pack's host check
    assert host_guard.host_allowed("127.0.0.1:8189")


def test_migrating_a_linked_install_keeps_its_folders_and_drops_only_a_network_listen(tmp_path):
    comfy, _models, paths = _outside(tmp_path)
    script = (f'Set-Location "{comfy}"\n'
              f'& ".\\ComfyUI\\.venv\\Scripts\\python.exe" -s ComfyUI\\main.py --port 8189 --listen 0.0.0.0 '
              f'--extra-model-paths-config "{paths}"\n')
    project = tmp_path / "Projects" / "VGAC"  # the project lives elsewhere; the install is outside it
    eng = machine_migrate.engine_from_script(machine_migrate.parse_start_script(script), {"url": "http://127.0.0.1:8189"},
                                             None, project_dir=project)
    assert Path(eng["comfy_dir"]) == comfy and Path(eng["extra_model_paths"]) == paths
    assert "listen" not in eng


def test_a_model_whose_textures_sit_in_a_local_folder_outside_the_project_is_kept(tmp_path):
    _comfy, models, _paths = _outside(tmp_path)
    tex = models / "textures" / "wood.png"
    mtl = tmp_path / "boxes.mtl"
    mtl.write_text(f"newmtl wood\nmap_Kd {tex}\n", encoding="utf-8")
    assert not safepath.model_names_share(mtl)
    mtl.write_text("newmtl wood\nmap_Kd \\\\nas\\textures\\wood.png\n", encoding="utf-8")
    assert safepath.model_names_share(mtl)
