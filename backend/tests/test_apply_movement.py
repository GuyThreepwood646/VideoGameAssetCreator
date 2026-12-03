"""declared_parts.apply_movement: a changed answer to "How does it move?" moves the wheels part, Make it move and Hover
with it (used by the asset page and by a drawing's answers when they reach the asset)."""

from __future__ import annotations

from types import SimpleNamespace as NS

from vgac import declared_parts


def car(**extra):
    base = dict(category="vehicle", name="car", prompt="a red car", movement=None, parts=[], make_it_move=True, hover=None)
    return NS(**{**base, **extra})


def test_wheels_answer_adds_the_wheels_part():
    a = car()
    declared_parts.apply_movement(a, ["wheels"], keep_parts=False, keep_hover=False)
    assert a.movement == ["wheels"]
    assert any(p["name"].lower() in ("wheel", "wheels") and p["kind"] == "spin" for p in a.parts)


def test_does_not_move_takes_moving_parts_and_hover_off():
    a = car(movement=["hover"], hover={"bob_z": 0.5})
    declared_parts.apply_movement(a, ["none"], keep_parts=False, keep_hover=False)
    assert a.movement == ["none"] and a.make_it_move is False and a.hover is None
    assert not any(p["kind"] in declared_parts.MOVING_KINDS for p in a.parts)


def test_hover_answer_turns_hover_on_and_back_off_again():
    a = car()
    declared_parts.apply_movement(a, ["hover"], keep_parts=False, keep_hover=False)
    assert declared_parts.hover_on(a.hover) and a.make_it_move is True
    declared_parts.apply_movement(a, ["wheels"], keep_parts=False, keep_hover=False)
    assert not declared_parts.hover_on(a.hover)


def test_the_same_answer_or_another_category_changes_nothing():
    a = car(movement=["wheels"], parts=[{"name": "door", "kind": "hinge"}])
    declared_parts.apply_movement(a, ["wheels"], keep_parts=False, keep_hover=False)
    assert a.parts == [{"name": "door", "kind": "hinge"}]
    b = car(category="prop_rigid")
    declared_parts.apply_movement(b, ["hover"], keep_parts=False, keep_hover=False)
    assert b.movement is None and b.hover is None


def test_kept_parts_and_hover_stay_when_asked():
    a = car(parts=[{"name": "door", "kind": "hinge"}], hover={"bob_z": 0.9})
    declared_parts.apply_movement(a, ["hover"], keep_parts=True, keep_hover=True)
    assert a.parts == [{"name": "door", "kind": "hinge"}] and a.hover == {"bob_z": 0.9}
