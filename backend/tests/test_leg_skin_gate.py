"""Knee gate of the leg skin pass (blender/leg_skin.py): the knee re-split runs only on a rig whose own shin share is
under the gate, and a rig above it keeps its weights exactly. Pure numpy, no Blender needed."""
import numpy as np
import pytest

from vgac.blender import leg_skin

KNEE = 0.9
HEIGHT = 1.8
COLS = ["mixamorig:LeftUpLeg", "mixamorig:LeftLeg"]


def _leg(shin_share):
    """One column of vertices from foot (z 0) to hip (z 1.8). Below the knee the calf carries shin_share and the thigh
    the rest; above it the thigh carries everything. Edges join neighbours, so the smoothing has something to read."""
    z = np.linspace(0.0, HEIGHT, 37)
    W = np.zeros((len(z), 2))
    below = z < KNEE
    W[below, 1] = shin_share
    W[below, 0] = 1.0 - shin_share
    W[~below, 0] = 1.0
    edges = np.array([[i, i + 1] for i in range(len(z) - 1)], dtype=int)
    return W, edges, z


def _run(shin_share, gate, provider=None, hip_z=1.5):
    W, edges, z = _leg(shin_share)
    return leg_skin.run_numpy(W, edges, z, COLS, KNEE, HEIGHT, passes=0, half=0.0, gate=gate, hip_z=hip_z,
                              auto_provider=provider)


def _bone_heat(W):
    """Stand-in for Blender's automatic weights: the shin gets 0.9 of the leg, the thigh 0.1, on every row."""
    A = np.zeros_like(W)
    A[:, 0] = 0.1
    A[:, 1] = 0.9
    return A


def test_the_gate_sits_between_the_two_measured_cases():
    # The threshold sits between a shin weighted mostly to the thigh and a shin that has its own bone.
    assert 0.36 < leg_skin.GATE_SHIN_SHARE < 0.83


def test_a_shin_on_the_thigh_fires_the_gate_and_takes_the_automatic_leg_weights():
    provider_calls = []

    def provider():
        provider_calls.append(1)
        return _bone_heat(_leg(0.2)[0])

    W, rep = _run(0.2, gate=leg_skin.GATE_SHIN_SHARE, provider=provider)
    assert rep["gate_fired"] is True and provider_calls == [1]
    assert rep["auto_rows"] > 0 and rep["reason"] == "automatic leg weights"
    assert rep["shin_share"] == pytest.approx(0.2, abs=1e-3)
    W_raw, _ = _run(0.2, gate=0.0)
    below = _leg(0.2)[2] < 1.5
    assert np.all(W[below, 1] > W_raw[below, 1])  # the shin share rises below the hip
    assert np.allclose(W[~below], W_raw[~below])  # above the hip nothing changes
    assert np.allclose(W.sum(axis=1), 1.0)


def test_a_fired_gate_without_automatic_weights_leaves_the_weights_alone():
    W, rep = _run(0.2, gate=leg_skin.GATE_SHIN_SHARE, provider=lambda: None)
    assert rep["gate_fired"] is True and rep["reason"] == "automatic weights unavailable"
    assert np.array_equal(W, _run(0.2, gate=0.0)[0])


def test_a_shin_on_its_own_bone_keeps_its_weights_bit_for_bit_and_asks_for_no_automatic_weights():
    called = []
    W, rep = _run(0.9, gate=leg_skin.GATE_SHIN_SHARE, provider=lambda: called.append(1) or None)
    assert rep["gate_fired"] is False and called == []
    assert np.array_equal(W, _run(0.9, gate=0.0)[0])


def test_gate_off_is_the_old_path():
    W, rep = _run(0.2, gate=0.0)
    assert rep["gate_fired"] is False and rep["narrowed_vertices"] == 0


def test_automatic_weights_empty_on_the_leg_rows_below_the_hip_are_reported_and_leave_the_weights_alone():
    # The case that changed no rows: the hip is above the shin rows, and the automatic weights have nothing on the leg
    # columns (bone heat gives no weights on a mesh it cannot solve). The report says so, and the weights stay the same.
    W, rep = _run(0.2, gate=leg_skin.GATE_SHIN_SHARE, provider=lambda: np.zeros((len(_leg(0.2)[2]), 2)))
    assert rep["gate_fired"] is True and rep["auto_rows"] == 0 and rep["auto_empty_rows"] > 0
    assert rep["reason"] == "automatic weights empty on the leg rows below the hip"
    assert np.array_equal(W, _run(0.2, gate=0.0)[0])


def test_a_hip_above_every_leg_row_is_reported_as_no_leg_rows_below_the_hip():
    W, rep = _run(0.2, gate=leg_skin.GATE_SHIN_SHARE, provider=lambda: _bone_heat(_leg(0.2)[0]), hip_z=0.0)
    assert rep["auto_rows"] == 0 and rep["auto_empty_rows"] == 0
    assert rep["reason"] == "no leg rows below the hip"
