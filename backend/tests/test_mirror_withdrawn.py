"""Mirror the halves is offered only where a model is made of two matching halves, and prep measures shape loss before
the mirroring and the size after it."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from vgac import change_resolve, reference
from vgac.stages import prep

WITHDRAWN = ["environment", "foliage", "serpent", "quadruped", "winged", "prop_articulated"]
KEPT = ["humanoid", "multileg", "vehicle", "prop_rigid"]


@pytest.mark.parametrize("category", WITHDRAWN)
def test_the_switch_and_a_typed_request_are_refused(category):
    assert not change_resolve.has_setting("prep", category, "symmetric")
    facts = change_resolve.Facts(category, platform="pc_mid")
    item = change_resolve.resolve("prep", facts, {}, "symmetric", "on")
    assert not (item.get("params") or {}).get("symmetric")


@pytest.mark.parametrize("category", KEPT)
def test_other_categories_still_offer_it(category):
    assert change_resolve.has_setting("prep", category, "symmetric")


@pytest.mark.parametrize("category", WITHDRAWN)
def test_a_redo_carrying_the_old_value_does_not_mirror(category):
    assert prep.mirror_on(category, {"symmetric": True}) is False


@pytest.mark.parametrize("category", KEPT)
def test_a_redo_still_mirrors_where_offered(category):
    assert prep.mirror_on(category, {"symmetric": True}) is True
    assert prep.mirror_on(category, {}) is False


def test_blender_prep_copies_before_the_mirror_and_reads_the_size_after_it():
    src = (Path(reference.__file__).parent / "blender" / "prep.py").read_text(encoding="utf-8")
    copy = src.index('rebake.copy_object(mesh, "vgac_shape_source")')
    mirror = src.index("if symmetric:\n    # Only the model goes into edit mode")
    assert "mesh.select_set(True)" in src[mirror:src.index("symmetrize(direction")]
    reading = src.index("lo, hi = bounds()  # the size report", mirror)
    report = src.index('"size_extent_m"')
    assert copy < mirror < reading < report
    assert len(re.findall(r'copy_object\(mesh, "vgac_shape_source"\)', src)) == 1
