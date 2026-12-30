"""Targeted tests for dark-cloth hold and smooth whole-region override in vgac/bodybake.py."""

from __future__ import annotations

import numpy as np
import pytest

from tests.test_srcproject import model
from vgac import bodybake, srcproject


def _patch_combine(monkeypatch) -> tuple[dict[str, np.ndarray], srcproject.Atlas, int]:
    monkeypatch.setattr(bodybake, "COMBINE_VIEWS", [(-35.0, 0.0), (0.0, 0.0), (35.0, 0.0)])
    monkeypatch.setattr(bodybake, "COMBINE_SIZE", 256)
    monkeypatch.setattr(bodybake, "TRUST_SIZE", 256)
    mesh = model()
    size = 128
    atlas = srcproject.Atlas(mesh, size)
    return mesh, atlas, size


def test_dark_cloth_where_a_is_trusted_holds_a_instead_of_navy_or_pale_drift(monkeypatch):
    mesh, atlas, size = _patch_combine(monkeypatch)
    x = atlas.pos[:, 0]
    head = np.zeros(len(atlas.idx))

    a = np.full((size, size, 3), 0.62)
    b = np.full((size, size, 3), 0.62)
    dark = x < 0.0
    # A has neutral dark cloth; B drifts toward navy on part and pale grey on the rest.
    a_flat = a.reshape(-1, 3)
    b_flat = b.reshape(-1, 3)
    a_flat[atlas.idx[dark]] = [0.06, 0.06, 0.06]
    navy = dark & (atlas.pos[:, 1] >= 0.0)
    pale = dark & (atlas.pos[:, 1] < 0.0)
    b_flat[atlas.idx[navy]] = [0.05, 0.07, 0.17]
    b_flat[atlas.idx[pale]] = [0.22, 0.22, 0.24]

    out, info = bodybake.combine(mesh, atlas, a, b, head)
    out_tex = out.reshape(-1, 3)[atlas.idx]
    assert info["dark_held_share"] > 0.2
    # Navy drift and pale wash are suppressed on the dark cloth interior (inside the eroded silhouette).
    y = atlas.pos[:, 1]
    navy_core = (x < -0.15) & (x > -0.45) & (np.abs(y) < 0.45) & ~atlas.is_gut
    assert (out_tex[navy_core & (y >= 0.05), 2] - out_tex[navy_core & (y >= 0.05), 0]).mean() < 0.025
    assert out_tex[navy_core & (y < -0.05)].mean() < 0.11
    # Adjacent bright metal stays neutral without picking up a blue haze.
    metal_near = (x > 0.06) & (x < 0.25) & (np.abs(y) < 0.45) & ~atlas.is_gut
    assert out_tex[metal_near] == pytest.approx(0.62, abs=0.04)


def test_narrow_single_strip_misfit_still_switches_to_b(monkeypatch):
    mesh, atlas, size = _patch_combine(monkeypatch)
    x = atlas.pos[:, 0]
    head = np.zeros(len(atlas.idx))

    a = np.full((size, size, 3), 0.62)
    b = np.full((size, size, 3), 0.62)
    # B has a narrow rim line at the centre that A fails to reproduce, while A paints a narrow dark bleed strip.
    b_strip = np.abs(x) < 0.025
    a_bleed = np.abs(x) < 0.035
    b.reshape(-1, 3)[atlas.idx[b_strip]] = [0.15, 0.15, 0.15]
    a.reshape(-1, 3)[atlas.idx[a_bleed]] = [0.04, 0.04, 0.04]
    # Add a contrasting bright band right next to the rim in B that A lacks so distrust fires strongly.
    a.reshape(-1, 3)[atlas.idx[(x >= 0.035) & (x < 0.08)]] = [0.55, 0.55, 0.55]

    out, info = bodybake.combine(mesh, atlas, a, b, head)
    out_tex = out.reshape(-1, 3)[atlas.idx]
    assert info["region_override_share"] == 0.0
    # At the centre rim where B has structure and A has a dark misfit bleed, output follows B, not A's 0.04 bleed.
    centre_rim = np.abs(x) < 0.015
    assert out_tex[centre_rim].mean() > 0.10


def test_whole_region_builder_error_shifts_smoothly_to_a_without_mottling(monkeypatch):
    mesh, atlas, size = _patch_combine(monkeypatch)
    x, y = atlas.pos[:, 0], atlas.pos[:, 1]
    head = np.zeros(len(atlas.idx))

    # Lower half agrees (warm skin/cloth tone); upper half has wrong pale-yellow builder colour in B vs dark brown in A.
    a = np.tile([0.65, 0.50, 0.42], (size, size, 1))
    b = np.tile([0.65, 0.50, 0.42], (size, size, 1))
    upper = y > 0.0
    a_flat = a.reshape(-1, 3)
    b_flat = b.reshape(-1, 3)

    strands = 0.015 * np.sin(x[upper] * 30.0)[:, None]
    a_flat[atlas.idx[upper]] = np.clip(np.array([0.09, 0.05, 0.03]) + strands, 0.0, 1.0)
    # Smoothly transition B across the boundary zone as region toning does.
    t = bodybake.face.smoothstep(0.0, 0.18, y[upper])[:, None]
    b_flat[atlas.idx[upper]] = (1.0 - t) * np.array([0.46, 0.39, 0.22]) + t * np.array([0.62, 0.52, 0.24])

    out, info = bodybake.combine(mesh, atlas, a, b, head)
    out_tex = out.reshape(-1, 3)[atlas.idx]
    assert info["region_override_share"] > 0.15

    upper_core = (y > 0.12) & (y < 0.30) & (np.abs(x) < 0.30) & ~atlas.is_gut
    err_upper = np.abs(out_tex[upper_core] - a_flat[atlas.idx[upper_core]]).max()
    assert err_upper < 0.08
    # Uniformity: no pale yellow patches left anywhere in the upper region (including the mid transition band).
    assert out_tex[upper_core].max() < 0.20
    # Lower half stays untouched.
    lower_core = (y < -0.10) & (y > -0.45) & (np.abs(x) < 0.45) & ~atlas.is_gut
    assert np.abs(out_tex[lower_core] - np.array([0.65, 0.50, 0.42])).max() < 0.02
