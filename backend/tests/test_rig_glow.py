"""PL-209: a rig made from a clean-up with a glow map carries that map (the file and the GLB's emissive texture); a rig
made from a clean-up without one carries none."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from vgac.stages import rig


def _picture_glb(path: Path) -> Path:
    trimesh = pytest.importorskip("trimesh")
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1]], float)
    f = np.array([[0, 2, 1]])
    uv = np.array([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]])
    img = Image.fromarray(np.full((8, 8, 3), 128, np.uint8))
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=img)
    trimesh.Trimesh(v, f, visual=trimesh.visual.TextureVisuals(uv=uv, material=mat), process=False).export(path)
    return path


def _emissive(path: Path) -> bool:
    pytest.importorskip("trimesh")
    import trimesh

    mat = trimesh.load(str(path), force="mesh").visual.material
    return getattr(mat, "emissiveTexture", None) is not None


def _sc(tmp_path: Path, prep_glow: Path | None):
    prep_dir = tmp_path / "prep"
    prep_dir.mkdir()
    prep_files = {}
    if prep_glow is not None:
        prep_files["emission"] = str(prep_glow)
    prep = SimpleNamespace(id="prep", stage="prep", parent_version_id=None, files=prep_files, metrics={})
    rig_dir = tmp_path / "rig"
    rig_dir.mkdir()
    version = SimpleNamespace(id="rig", stage="rig", parent_version_id="prep", files={}, metrics={}, params={})
    sc = SimpleNamespace(version=version, dir=rig_dir, settings=None)
    sc.iter_lineage = lambda include_self=False: iter([prep])

    def copy_in(src, name):
        dest = rig_dir / name
        dest.write_bytes(Path(src).read_bytes())
        return dest

    sc.copy_in = copy_in
    sc.register = lambda key, p: version.files.__setitem__(key, str(p)) or str(p)
    return sc, version


@pytest.fixture
def version_file(monkeypatch):
    def fake(version, key, settings=None):
        rel = version.files.get(key)
        return Path(rel) if rel and Path(rel).is_file() else None

    monkeypatch.setattr(rig.library, "version_file", fake)


def test_rig_takes_the_clean_up_glow(tmp_path, version_file):
    glow = tmp_path / "glow.png"
    Image.new("RGB", (8, 8), (200, 90, 10)).save(glow)
    sc, version = _sc(tmp_path, glow)
    glb = _picture_glb(sc.dir / "rig.glb")
    version.files["glb"] = str(glb)
    rig._carry_glow(sc, [glb])
    assert version.files["emission"] and Path(version.files["emission"]).is_file()
    assert _emissive(glb)


def test_rig_from_a_clean_up_without_glow_has_none(tmp_path, version_file):
    sc, version = _sc(tmp_path, None)
    glb = _picture_glb(sc.dir / "rig.glb")
    stale = sc.dir / "emission.png"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(stale)  # a glow copied in from an earlier rig
    version.files["emission"] = str(stale)
    rig._carry_glow(sc, [glb])
    assert "emission" not in version.files
    assert not stale.exists()
    assert not _emissive(glb)
