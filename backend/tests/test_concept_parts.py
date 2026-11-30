"""The step-1 picture is asked to draw the declared parts apart, but not a category's default parts (F: default-parts).

A sled made with the vehicle category's default (wheels) is not painted with wheels it was never asked to have.
The default rows carry "from": "category"; build_prompt names only the other rows. Rigging reads the same rows as before.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vgac import declared_parts as dp
from vgac import reference
from vgac.stages import concept

SEPARATE = "The following parts are clearly separate pieces:"


def _sc(prompt, parts, cat="vehicle"):
    return SimpleNamespace(project=SimpleNamespace(style_lock={}),
                           asset=SimpleNamespace(prompt=prompt, parts=parts, category=cat, equipment=None, held_item=None),
                           style=reference.style("cel"), category=reference.category(cat))


def test_a_category_default_is_not_asked_for_in_the_picture():
    parts = dp.item_defaults("vehicle", "Sled", "a wooden sled", ["wheels"])
    assert parts == [{"name": "wheels", "kind": "spin", "from": "category"}]
    p = concept.build_prompt(_sc("a wooden sled", parts), {})
    # The vehicle category's own pose_block still says "wheels straight, doors and hatches closed" for every vehicle;
    # that text is not the parts sentence and is not changed here.
    assert SEPARATE not in p


def test_a_keyword_part_is_still_asked_for_in_the_picture():
    parts = dp.item_defaults("vehicle", "Wheelbarrow", "A garden wheelbarrow", ["wheels"])
    assert parts == [{"name": "wheels", "kind": "spin"}]
    assert SEPARATE + " wheels." in concept.build_prompt(_sc("a garden wheelbarrow", parts), {})


def test_a_typed_part_is_asked_for_even_when_it_has_the_default_name():
    parts = dp.read_stored([{"name": "wheels", "kind": "spin"}])  # typed by the person: no mark
    assert SEPARATE + " wheels." in concept.build_prompt(_sc("a rowboat on wheels", parts), {})


def test_a_mix_names_only_the_unmarked_rows():
    parts = [{"name": "wheels", "kind": "spin", "from": "category"}, {"name": "sail", "kind": "stiff"}]
    assert SEPARATE + " sail." in concept.build_prompt(_sc("a sailing cart", parts), {})


def test_no_sentence_when_only_category_defaults_are_left():
    parts = [{"name": "wheels", "kind": "spin", "from": "category"}]
    assert SEPARATE not in concept.build_prompt(_sc("a sled", parts), {})


def test_read_stored_keeps_the_mark_and_leaves_other_rows_alone():
    rows = dp.read_stored([{"name": "wheels", "kind": "spin", "from": "category"},
                           {"name": "lid", "kind": "hinge", "from": "typed"}, {"name": "", "kind": "spin"}])
    assert rows == [{"name": "wheels", "kind": "spin", "from": "category"}, {"name": "lid", "kind": "hinge"}]


def test_the_vehicle_pose_block_names_no_particular_part():
    # Part words come only from the subject and its declared parts, never from the category's pose text.
    pose = reference.category("vehicle")["pose_block"].lower()
    assert "wheel" not in pose and "door" not in pose and "hatch" not in pose
    assert "moving parts in their resting positions" in pose


def test_rigging_reads_the_same_parts_with_or_without_the_mark():
    from vgac.stages import rig

    marked = SimpleNamespace(asset=SimpleNamespace(parts=[{"name": "wheels", "kind": "separate", "from": "category"}]))
    plain = SimpleNamespace(asset=SimpleNamespace(parts=[{"name": "wheels", "kind": "separate"}]))
    assert rig._moving_parts(marked) == rig._moving_parts(plain) == ["wheels"]


@pytest.mark.parametrize("prompt", ["A hovering noodle cart with no wheels", "A sled without any wheels"])
def test_a_description_that_says_no_wheels_adds_none(prompt):
    assert dp.item_defaults("vehicle", "Noodle Cart", prompt, ["wheels"]) == []


def test_said_none_needs_the_no_right_before_the_part():
    assert dp.said_none("wheels", "a truck with no wheels")
    assert not dp.said_none("wheel", "a cart with no handle, wheels at the back")
    assert not dp.said_none("door", "a truck with no wheels")


def test_a_floating_vehicle_gets_wheels_only_when_the_text_names_them():
    assert dp.item_defaults("vehicle", "Hover cart", "A hovering market cart", ["wheels"]) == []
    assert dp.item_defaults("vehicle", "Delivery drone", "A small drone", ["wheels"]) == []
    assert dp.item_defaults("vehicle", "Hover cart", "A hover cart with a spare wheel", ["wheels"]) == [{"name": "wheels", "kind": "spin"}]
    assert dp.item_defaults("vehicle", "Old van", "A van", ["wheels"])[0]["name"] == "wheels"


def test_the_mark_of_a_category_default_survives_saving_and_a_typed_part_has_none(settings):
    from vgac.db import Asset, Project, session_factory

    marked = {"name": "wheels", "kind": "spin", "from": "category"}
    for given, kept in (([marked], [marked]), ([{"name": "wheels", "kind": "spin"}], [{"name": "wheels", "kind": "spin"}])):
        with session_factory()() as db:
            p = Project(name="p", platform_target="pc_mid")
            db.add(p)
            db.commit()
            a = Asset(project_id=p.id, name="Machine", category="vehicle", style_preset="cel", platform_target="pc_mid", prompt="a red machine")
            a.parts = given
            db.add(a)
            db.commit()
            aid = a.id
        with session_factory()() as db:
            assert db.get(Asset, aid).parts == kept


def test_a_new_vehicle_that_names_no_wheels_is_not_asked_to_show_them(settings):
    from fastapi.testclient import TestClient

    from vgac.db import Asset, Project, session_factory
    from vgac.main import app

    with TestClient(app) as client, session_factory()() as db:
        p = Project(name="p", platform_target="pc_mid")
        db.add(p)
        db.commit()
        body = {"name": "Machine", "category": "vehicle", "style_preset": "cel", "prompt": "a red machine", "different_look": True}
        aid = client.post(f"/api/projects/{p.id}/assets", json=body).json()["id"]
        db.expire_all()
        asset = db.get(Asset, aid)
        sc = SimpleNamespace(project=SimpleNamespace(style_lock={}), asset=asset, style=reference.style("cel"),
                             category=reference.category("vehicle"))
        assert "separate pieces" not in concept.build_prompt(sc, {})
