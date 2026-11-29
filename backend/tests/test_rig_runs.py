"""Choosing between SkinToken runs (stages/rig.py): the joint count read from a GLB, and the missing-parts rule."""

import json
import struct

from vgac.stages.rig import RIG_TRIES, glb_joint_count, pick_run


def _glb(path, doc):
    body = json.dumps(doc).encode("utf-8")
    body += b" " * (-len(body) % 4)
    chunk = struct.pack("<I4s", len(body), b"JSON") + body
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(chunk)) + chunk)
    return path


def test_joint_count_reads_the_largest_skin(tmp_path):
    doc = {"skins": [{"joints": [0, 1, 2]}, {"joints": [0, 1, 2, 3, 4]}]}
    assert glb_joint_count(_glb(tmp_path / "a.glb", doc)) == 5


def test_joint_count_without_skin_is_zero(tmp_path):
    assert glb_joint_count(_glb(tmp_path / "b.glb", {"asset": {"version": "2.0"}})) == 0


def test_unreadable_file_is_zero(tmp_path):
    bad = tmp_path / "c.glb"
    bad.write_bytes(b"not a glb at all, just text")
    assert glb_joint_count(bad) == 0
    assert glb_joint_count(tmp_path / "missing.glb") == 0


def test_two_runs_are_the_default():
    assert RIG_TRIES == 2


def _run(name, missing, joints):
    return {"name": name, "missing": missing, "joints": joints}


def test_fewer_missing_parts_wins_over_more_joints():
    runs = [_run("a", 1, 71), _run("b", 0, 64)]
    assert pick_run(runs)["name"] == "b"


def test_joints_break_a_tie_in_missing_parts():
    runs = [_run("a", 0, 68), _run("b", 0, 71)]
    assert pick_run(runs)["name"] == "b"


def test_equal_runs_keep_the_first():
    runs = [_run("a", 0, 71), _run("b", 0, 71)]
    assert pick_run(runs)["name"] == "a"


def test_unknown_check_loses_to_any_checked_run():
    runs = [_run("a", None, 90), _run("b", 3, 40)]
    assert pick_run(runs)["name"] == "b"
