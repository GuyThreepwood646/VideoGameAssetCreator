# Ported from AssetFurnace (image-to-3dlab), https://github.com/Bingeljell/image-to-3dlab, Apache-2.0; changed for VGAC.
"""The soft-motion solver (vgac/softbody/solver.py): springs, loops, limits, spot reach and messages."""
from __future__ import annotations

import numpy as np
import pytest
from soft_fixtures import HALF, HEIGHT, animated_glb, column

from vgac.glb_compress import parse_glb
from vgac.softbody import glb_shapes as gs
from vgac.softbody import solver as sm

HAT = sm.Spot("hat", (0.0, HEIGHT, 0.0), 0.2, 0.6, "hanging")
BELLY = sm.Spot("belly", (0.0, 0.45, HALF), 0.12, 0.6)


def _bounce(seconds: float, fps: float, hz: float = 2.0) -> np.ndarray:
    t = np.arange(round(seconds * fps)) / fps
    return np.stack([0.03 * np.sin(2 * np.pi * hz * t), 0.04 * np.cos(2 * np.pi * hz * t), 0 * t], axis=1)


def _blended_loop(fps: float = 30, hz: float = 1.7, blend: float = 5 / 30) -> np.ndarray:
    """A one-second loop made the retargeter's way (`blend_loop`) at 30 frames a second: a cycle
    whose ends do not meet, its last `blend` seconds eased onto the first pose, the copy of the
    first pose dropped, so the last key stops a little short of it. A player shows that last key
    at the moment of the next round's first. The ease ends almost at rest, so the move stops dead
    at the seam and restarts at full speed. The ease is set in time, so every frame rate samples
    the same move."""
    path = _bounce(1 + 1 / fps, fps, hz)
    t = np.arange(len(path)) / fps
    share = np.clip((t - (1 - blend)) / (blend + 1 / 30), 0, 1)
    return path + (path[0] - path) * (share * share * (3 - 2 * share))[:, None]


def _seam_misses(added: np.ndarray) -> tuple[float, float]:
    """(seam step / largest step, wrap turn / largest turn) as a player shows the loop: it goes on
    from the first key at the moment of the last, so the step across the restart is from the key
    before the last to the first."""
    played = added[:-1]
    step = np.linalg.norm(np.diff(played, axis=0), axis=2).max()
    turn = np.linalg.norm(np.diff(played, 2, axis=0), axis=2).max()
    wrapped = np.concatenate([played[-2:], played[:2]])
    return (np.linalg.norm(played[0] - played[-1], axis=1).max() / step,
            np.linalg.norm(np.diff(wrapped, 2, axis=0), axis=2).max() / turn)


def _closed(path: np.ndarray) -> np.ndarray:
    """A loop as a player wants it: the last key back on the first pose."""
    return np.vstack([path, path[:1]])


def _rocking(frames: int = 30, fps: float = 30, degrees: float = 6) -> sm.Poses:
    """The whole column rocking side to side about its hips, once a second."""
    t = np.arange(frames) / fps
    angle = np.radians(degrees) * np.sin(2 * np.pi * t)
    turn = np.tile(np.eye(4), (frames, 1, 1))
    turn[:, 0, 0], turn[:, 0, 1], turn[:, 1, 0], turn[:, 1, 1] = np.cos(angle), -np.sin(angle), np.sin(angle), np.cos(angle)
    hips = np.eye(4)
    hips[1, 3] = 0.2
    rock = hips @ turn @ np.linalg.inv(hips)
    return sm.Poses(t, np.repeat(rock[:, None], 2, axis=1), np.array([[0, 0.2, 0], [0, 0.9, 0]]), [-1, 0])


def _lost_to_few_bends(spot: sm.Spot, poses: sm.Poses) -> float:
    """Share of the full repeating answer (the whole box grid, no bends) that the spot's bends miss,
    on its points. Both are solved one beat of the loop at a time, with the solver's damping rule:
    damping in proportion to stiffness, the slowest wobble at the spot's speed."""
    from scipy import sparse
    from scipy.sparse.linalg import eigsh, splu

    document, binary = parse_glb(animated_glb())
    mesh = gs.skinned_mesh(document, binary)
    segments = sm.bone_segments(sm.sample_poses(document, binary, 0, document["animations"][0]), mesh)
    area = sm.soft_area(mesh, segments, spot, HEIGHT)
    period, mass = len(poses.times), np.repeat(area.mass, 3)
    beats = np.fft.rfft(sm.shake(area, np.eye(len(mass)), poses, period, np.zeros(3))[0], axis=0)
    w = 2 * np.pi * spot.hertz
    slowest = eigsh(area.stiffness, k=1, M=sparse.diags(mass), sigma=0, which="LM")[0][0]
    stiffness = area.stiffness * (w * w / slowest)
    speeds, bends = sm.natural_bends(area, spot.hertz)
    full, few = np.zeros_like(beats), np.zeros_like(beats)
    strong = np.linalg.norm(beats, axis=1) > 1e-3 * np.linalg.norm(beats, axis=1).max()
    for k in np.flatnonzero(strong):
        beat = beats[k]
        rate = 2 * np.pi * k / (period * poses.dt)
        give = 1 + 2j * sm.DAMPING * rate / w
        full[k] = splu((stiffness * give - sparse.diags(rate * rate * mass)).tocsc()).solve(beat)
        few[k] = bends @ ((beat @ bends) / (speeds ** 2 * give - rate * rate))
    on_skin = [np.stack([area.spread @ row.reshape(-1, 3) for row in np.fft.irfft(x, period, axis=0)])
               for x in (full, few)]
    return float(np.linalg.norm(on_skin[1] - on_skin[0]) / np.linalg.norm(on_skin[0]))


def _movement(glb: bytes) -> np.ndarray:
    """(frames, points, 3): what the shape keys add, read back from the file."""
    document, binary = parse_glb(glb)
    primitive = document["meshes"][0]["primitives"][0]
    shapes = np.array([gs.read_accessor(document, binary, t["POSITION"]) for t in primitive["targets"]])
    animation = document["animations"][0]
    channel = next(c for c in animation["channels"] if c["target"]["path"] == "weights")
    track = gs.read_accessor(document, binary, animation["samplers"][channel["sampler"]]["output"])
    assert track.min() >= 0 and track.max() <= 1
    return np.tensordot(track.reshape(-1, len(shapes)), shapes, 1)


def test_30_and_60_frames_a_second_agree():
    results = [_movement(sm.add_soft_motion(animated_glb(_bounce(2, fps), fps), [HAT], settle=0)[0])
               for fps in (30, 60)]
    slow, fast = results[0], results[1][::2]
    assert np.abs(slow - fast).max() < 0.05 * np.abs(fast).max()


# ---- the whole file


def test_loop_by_name_loops_only_the_named_moves():
    glb = animated_glb(_closed(_bounce(1, 30)))
    looped, once = (_movement(sm.add_soft_motion(glb, [HAT], loop=flag)[0]) for flag in (True, False))
    named, other = (_movement(sm.add_soft_motion(glb, [HAT], loop=names)[0]) for names in ({"move"}, {"jump"}))
    assert not np.allclose(looped, once)
    assert np.allclose(named, looped) and np.allclose(other, once)


def test_the_top_lags_behind_and_the_rest_stays_put():
    glb = animated_glb(_bounce(1, 30))
    out, report = sm.add_soft_motion(glb, [HAT], loop=True)
    moved, points = np.linalg.norm(_movement(out), axis=2).max(0), column()[0]
    assert moved[points[:, 1] == HEIGHT].max() > 0.01 * HEIGHT
    far = np.linalg.norm(points - HAT.at, axis=1) > (1 + sm.SMOOTH) * HAT.size * HEIGHT
    assert far.sum() > 100 and (moved[far] == 0).all()
    assert report["spots"][0]["moves"][0]["peak_percent_of_height"] == pytest.approx(100 * moved.max() / HEIGHT, abs=0.02)


def test_movement_never_passes_the_limit_however_wild_the_move():
    out, _ = sm.add_soft_motion(animated_glb(30 * _bounce(1, 30, 3)), [HAT], loop=True, amount=2)
    peak = np.linalg.norm(_movement(out), axis=2).max()
    assert 0.5 < peak / (sm.LIMIT * HAT.size * HEIGHT) <= 1 + 1e-5


def test_a_loop_has_no_jump_at_the_seam():
    added = _movement(sm.add_soft_motion(animated_glb(_closed(_bounce(1, 30))), [HAT], loop=True)[0])
    seam, wrap = _seam_misses(added)
    assert seam <= 1.05 and wrap <= 1.05, (seam, wrap)


def test_the_soft_part_meets_itself_where_a_player_starts_the_loop_again():
    """The retargeter eases a loop's last key onto its first pose but stops a little short. A player
    shows that last key at the same moment as the next round's first, so the soft part must be the
    same on both, and the step on to the first key no bigger than an ordinary one."""
    for spot in (HAT, BELLY):
        added = _movement(sm.add_soft_motion(animated_glb(_blended_loop()), [spot], loop=True)[0])
        np.testing.assert_allclose(added[-1], added[0], atol=1e-6)
        assert _seam_misses(added)[0] <= 1.5, spot.name


def test_a_loop_whose_ends_differ_a_little_wobbles_like_one_whose_ends_meet():
    path = _closed(_bounce(1, 30))
    nudged = path.copy()
    nudged[-1] += [0.004, 0, 0]
    meet, differ = (_movement(sm.add_soft_motion(animated_glb(p), [HAT], loop=True)[0]) for p in (path, nudged))
    assert np.abs(meet - differ).max() < 0.05 * np.abs(meet).max()


def test_a_loop_eased_onto_its_first_pose_has_no_jolt_at_the_seam():
    """The stiff move stops dead at the seam and restarts at full speed; the flesh must not show it."""
    for spot in (HAT, BELLY):
        added = _movement(sm.add_soft_motion(animated_glb(_blended_loop()), [spot], loop=True)[0])
        seam, wrap = _seam_misses(added)
        assert seam <= 1.05 and wrap <= 1.05, (spot.name, seam, wrap)


@pytest.mark.parametrize(("fps", "every"), [(24, 4), (60, 2)])
def test_a_loop_wobbles_the_same_at_any_frame_rate(fps, every):
    """The retargeter's blend lasts a fixed time, so at 24 or 60 frames a second it spans fewer or
    more frames than at 30. The same loop must wobble the same, seam included, on the frames the
    two rates share (every 1/6 s at 24, every frame of 30 at 60)."""
    shared = 30 * every // fps
    for spot in (HAT, BELLY):
        moved = [_movement(sm.add_soft_motion(animated_glb(_blended_loop(rate), rate),
                                              [spot], loop=True)[0]) for rate in (30, fps)]
        slow, fast = moved[0][::shared], moved[1][::every]
        peak = np.linalg.norm(moved[0], axis=2).max()
        assert np.linalg.norm(slow - fast, axis=2).max() < 0.1 * peak, spot.name


def test_the_push_is_drawn_straight_across_a_seam_and_nowhere_else():
    angle = 2 * np.pi * np.arange(30) / 30
    smooth = np.stack([np.sin(angle), np.cos(angle)], axis=1)
    jolt = smooth.copy()
    jolt[[0, 29]] += [[3, 0], [-3, 0]]
    smoothed = sm.smooth_seam(jolt, 30, 1 / 30)
    assert np.abs(smoothed - smooth).max() < 0.35
    np.testing.assert_array_equal(smoothed[2:25], jolt[2:25])
    assert np.abs(smoothed[[29, 0]] - smooth[[29, 0]]).max() < 0.35 < np.abs(jolt[[29, 0]] - smooth[[29, 0]]).max()
    np.testing.assert_allclose(sm.smooth_seam(np.ones((30, 2)), 30, 1 / 30), 1, atol=1e-12)
    longer = sm.smooth_seam(np.vstack([jolt, jolt[:1]]), 30, 1 / 30)
    np.testing.assert_array_equal(longer[30], longer[0])


def test_a_one_off_move_is_never_smoothed_at_a_seam(monkeypatch):
    glb = animated_glb(_blended_loop())
    before = sm.add_soft_motion(glb, [HAT, BELLY])[0]
    monkeypatch.setattr(sm, "smooth_seam", lambda *_: 1 / 0)
    assert sm.add_soft_motion(glb, [HAT, BELLY])[0] == before


def test_the_bends_keep_most_of_a_rocking_move():
    """A body turning shakes a spot more the further it is from the turn; a few straight pushes
    cannot say that. The belly's bends must hold all but 15% of the full answer."""
    assert _lost_to_few_bends(BELLY, _rocking()) <= 0.15


def test_no_bend_wobbles_faster_than_a_move_can_draw():
    """At 30 frames a second a wobble faster than 10 a second cannot be drawn; it would flicker."""
    document, binary = parse_glb(animated_glb())
    mesh = gs.skinned_mesh(document, binary)
    segments = sm.bone_segments(sm.sample_poses(document, binary, 0, document["animations"][0]), mesh)
    area = sm.soft_area(mesh, segments, HAT, HEIGHT)
    every, _ = sm.natural_bends(area, HAT.hertz, fastest=None)
    kept, bends = sm.natural_bends(area, HAT.hertz)
    assert every.max() > 2 * np.pi * sm.FASTEST_HZ                  # there was one to leave out
    assert kept.max() <= 2 * np.pi * sm.FASTEST_HZ * (1 + 1e-9) and bends.shape[1] == len(kept) >= 3
    np.testing.assert_allclose(kept, every[:len(kept)])


def test_a_travelling_loop_wobbles_like_one_on_the_spot():
    """Walking off at a steady speed adds no jolt, not even where the loop starts again."""
    path = _closed(_bounce(1, 30))
    walk = path + np.outer(np.arange(31) / 30, [0, 0, 1.5])
    a, b = (_movement(sm.add_soft_motion(animated_glb(p), [HAT], loop=True)[0]) for p in (path, walk))
    assert np.abs(a - b).max() < 0.1 * np.abs(a).max()


def test_a_one_off_move_starts_and_ends_on_its_own_pose():
    out, report = sm.add_soft_motion(animated_glb(_bounce(1.13, 30)), [HAT])
    added = _movement(out)
    assert np.abs(added[0]).max() == 0 and np.abs(added[-1]).max() < 1e-7
    assert report["spots"][0]["moves"][0]["leftover_wobble_percent"] > 0


def _held(degrees: float, frames: int = 20, fps: float = 30, size: float = 1.0) -> sm.Poses:
    """The column held still, tipped over sideways by `degrees` about its feet, drawn `size` times as large."""
    angle = np.radians(degrees)
    turn = np.diag([size, size, size, 1.0])
    turn[:3, :3] = size * np.eye(3)
    turn[0, 0], turn[0, 1], turn[1, 0], turn[1, 1] = (size * v for v in (np.cos(angle), -np.sin(angle), np.sin(angle), np.cos(angle)))
    return sm.Poses(np.arange(frames) / fps, np.tile(turn, (frames, 2, 1, 1)), np.array([[0, 0.2, 0], [0, 0.9, 0]]), [-1, 0])


def _belly_area() -> tuple[sm.SoftArea, np.ndarray]:
    document, binary = parse_glb(animated_glb())
    mesh = gs.skinned_mesh(document, binary)
    segments = sm.bone_segments(sm.sample_poses(document, binary, 0, document["animations"][0]), mesh)
    area = sm.soft_area(mesh, segments, BELLY, HEIGHT)
    return area, np.eye(3 * len(area.mass))


def test_gravity_counts_only_as_far_as_the_body_tilts_from_its_rest_pose():
    """Standing as it was made, the flesh already hangs the way it hangs: no extra pull. Lying on its side, gravity
    pulls across the body, along its own sideways axis, with the weight of the area."""
    area, every = _belly_area()
    standing = sm.shake(area, every, _held(0), None, np.zeros(3))[1]
    lying = sm.shake(area, every, _held(90), None, np.zeros(3))[1][0].reshape(-1, 3)
    assert np.abs(standing).max() < 1e-9
    along = lying.sum(0) / (area.mass.sum() * sm.GRAVITY)
    assert np.allclose(along, [-1, 1, 0], atol=1e-6)      # the pull to the feet gone, one to the side instead
    # A rig drawn twice as large (an armature scale) feels the same metres of pull, half as many of its own units.
    assert np.abs(sm.shake(area, every, _held(0, size=2.0), None, np.zeros(3))[1]).max() < 1e-9
    doubled = sm.shake(area, every, _held(90, size=2.0), None, np.zeros(3))[1][0].reshape(-1, 3)
    assert np.allclose(doubled.sum(0) / (area.mass.sum() * sm.GRAVITY), [-0.5, 0.5, 0], atol=1e-6)


def test_a_body_lying_still_sags_and_stays_sagged():
    """Lying still from the first frame, the flesh holds the sag of that pose: no jolt, no drift back upright."""
    area, _ = _belly_area()
    speeds, bends = sm.natural_bends(area, BELLY.hertz)
    force, weight = sm.shake(area, bends, _held(90, 40), None, np.zeros(3))
    scale = np.full(len(speeds), 0.5 * speeds.min() ** 2 / np.linalg.norm(weight[0]))     # well inside the limit
    still = weight[0] * scale / speeds ** 2
    q = sm.bounded_spring_response(force, speeds, scale, 1 / 30, start=still)
    assert np.linalg.norm(still) > 0
    assert np.abs(q - still).max() < 1e-6 * np.abs(still).max()


def test_a_heavy_sag_holds_where_the_springs_come_to_rest():
    """A load past the spot's bound rests on the bound, exactly where the springs settle: no jump on the first frame."""
    speeds = np.array([10.0, 17.0])
    load = np.tile([2.5 * 100.0, 0.0], (30, 1))
    q = sm.bounded_spring_response(load, speeds, np.ones(2), 1 / 30, start=sm.settled(load[0] / speeds ** 2))
    assert np.allclose(q, sm.settled(load[0] / speeds ** 2), atol=1e-6)


def test_a_one_off_move_lying_down_keeps_its_sag_in_the_file(monkeypatch):
    """Through the whole bake: a move held lying on its side carries the same sag on its first and last frames,
    neither eased back to the upright shape nor jolted."""
    monkeypatch.setattr(sm, "sample_poses", lambda *a: _held(90, 30))
    out, _ = sm.add_soft_motion(animated_glb(np.zeros((30, 3))), [BELLY])
    added = _movement(out)
    assert np.abs(added[0]).max() > 1e-4
    assert np.abs(added - added[0]).max() < 1e-3 * np.abs(added[0]).max()


def test_a_still_character_does_not_wobble():
    out, _ = sm.add_soft_motion(animated_glb(np.zeros((20, 3))), [HAT, BELLY], loop=True)
    assert np.abs(_movement(out)).max() < 1e-9


def test_a_flesh_spot_moves_the_surface_but_not_the_core():
    glb = animated_glb(_bounce(1, 30))
    document, binary = parse_glb(glb)
    mesh = gs.skinned_mesh(document, binary)
    segments = sm.bone_segments(sm.sample_poses(document, binary, 0, document["animations"][0]), mesh)
    nodes = {kind: sm.soft_area(mesh, segments, sm.Spot("b", BELLY.at, 0.12, 0.6, kind), HEIGHT).nodes
             for kind in sm.KINDS}
    on_axis = {kind: np.hypot(n[:, 0], n[:, 2]).min() for kind, n in nodes.items()}
    assert on_axis["flesh"] > on_axis["hanging"] + 0.03
    assert np.linalg.norm(_movement(sm.add_soft_motion(glb, [BELLY], loop=True)[0]), axis=2).max() > 0.001


def test_an_end_bone_reaches_into_its_own_skin():
    document, binary = parse_glb(animated_glb())
    mesh = gs.skinned_mesh(document, binary)
    joint, start, end = sm.bone_segments(sm.sample_poses(document, binary, 0, document["animations"][0]), mesh)[-1]
    assert joint == 1 and start[1] == pytest.approx(0.9) and end[1] > 1.2


def test_nothing_soft_means_the_same_file():
    glb = animated_glb()
    stiff = sm.Spot("hat", HAT.at, 0.2, 0.0)
    for spots, amount in (([], 1), ([stiff], 1), ([HAT], 0)):
        assert sm.add_soft_motion(glb, spots, amount=amount)[0] == glb


def test_the_same_input_gives_the_same_file():
    glb = animated_glb(_bounce(1, 30))
    assert sm.add_soft_motion(glb, [HAT, BELLY])[0] == sm.add_soft_motion(glb, [HAT, BELLY])[0]


def test_every_move_of_a_character_gets_the_same_shapes():
    """So a game can put all the moves on one mesh."""
    def shapes(path):
        document, binary = parse_glb(sm.add_soft_motion(animated_glb(path), [HAT, BELLY])[0])
        return [gs.read_accessor(document, binary, t["POSITION"])
                for t in document["meshes"][0]["primitives"][0]["targets"]]
    np.testing.assert_array_equal(shapes(_bounce(1, 30)), shapes(_bounce(2, 30, 3)))


# ---- where a spot reaches


def test_a_spot_does_not_catch_something_only_near_through_the_air():
    """A hand hanging 6 cm from the belly is in reach by ruler, but not through the body."""
    points, faces = column()
    hand = points * [0.2, 0.1, 0.2] + [HALF + 0.10, 0.4, 0]
    both, tris = np.vstack([points, hand]), np.vstack([faces, faces + len(points)])
    spot = sm.Spot("side", (HALF, 0.45, 0.0), 0.12, 0.8, "hanging")
    out, _ = sm.add_soft_motion(animated_glb(_bounce(1, 30), points=both, faces=tris), [spot], loop=True)
    moved = np.linalg.norm(_movement(out), axis=2).max(0)
    assert moved[:len(points)].max() > 0.001
    assert (moved[len(points):] == 0).all()


def test_neighbouring_points_are_not_torn_apart():
    points, faces = column()
    out, _ = sm.add_soft_motion(animated_glb(_bounce(1, 30)), [HAT], loop=True, amount=2)
    ends = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    rest = np.linalg.norm(points[ends[:, 0]] - points[ends[:, 1]], axis=1)
    for added in _movement(out):
        now = np.linalg.norm((points + added)[ends[:, 0]] - (points + added)[ends[:, 1]], axis=1)
        assert (now / rest).max() < 1.6 and (now / rest).min() > 0.4


def test_the_floor_holds_a_soft_foot_up():
    """Shaken hard, a soft base would sink; with the floor it may only by the allowed sliver."""
    glb = animated_glb(np.stack([0 * np.arange(30), 0.1 * np.abs(np.sin(np.arange(30) / 30 * 2 * np.pi)),
                                 0 * np.arange(30)], axis=1))
    out, report = sm.add_soft_motion(glb, [sm.Spot("foot", (0, 0, 0), 0.1, 1.0, "hanging")], loop=True)
    document, binary = parse_glb(glb)
    rise = sm.sample_poses(document, binary, 0, document["animations"][0]).skin[:, 0, 1, 3]
    lowest = (column()[0][:, 1] + _movement(out)[:, :, 1]).min(1) + rise
    assert report["spots"][0]["moves"][0]["frames_eased_off_body"] > 0
    assert lowest.min() > -(sm.OVERLAP * HEIGHT) - 1e-6


def test_a_soft_part_is_kept_out_of_another_bone():
    rest, push = np.array([[0.0, 0.5, 0.3]]), np.array([[[0.0, 0.0, -0.3]]])
    mesh = gs.Skinned(rest, np.zeros((0, 3), int), np.array([[0]]), np.array([[1.0]]), 0)
    poses = sm.Poses(np.arange(20) / 30, np.tile(np.eye(4), (20, 2, 1, 1)), np.zeros((2, 3)), [-1, 0])
    capsule = (1, np.array([0, 0, 0.0]), np.array([0, 1.0, 0]), 0.2)
    strength = np.sin(np.linspace(0, np.pi, 20))[:, None]
    held, eased = sm.keep_clear(strength, push, mesh, np.array([0]), poses, [capsule], 0.0, 0.01, None)
    assert eased > 0
    assert (rest[0, 2] + held[:, 0] * push[0, 0, 2]).min() >= 0.19 - 1e-9
    free, none = sm.keep_clear(strength, push, mesh, np.array([0]), poses, [], 0.0, 0.01, None)
    assert none == 0 and free is strength


def test_a_very_soft_small_spot_does_not_slam_between_limits():
    """A tiny, softest spot shaken hard must swing across its range smoothly, not snap from one
    limit to the other in a single frame."""
    tiny = sm.Spot("tip", (0.0, HEIGHT, 0.0), 0.05, 1.0, "hanging")
    limit = sm.LIMIT * tiny.size * HEIGHT
    out, _ = sm.add_soft_motion(animated_glb(15 * _bounce(1, 30, 2.0)), [tiny], loop=True)
    added = _movement(out)
    step = np.linalg.norm(np.diff(added, axis=0), axis=2).max()
    assert step < 0.75 * limit


def test_a_sudden_jolt_does_not_kick_a_spot_across_its_whole_range_in_one_frame():
    """A single-frame jump in the stiff move must not hurl a soft spot from one limit to the other."""
    path = _bounce(1, 30, 1.0)
    path[15:] += [0.22, 0.0, 0.0]
    limit = sm.LIMIT * HAT.size * HEIGHT
    out, _ = sm.add_soft_motion(animated_glb(path), [HAT])
    added = _movement(out)
    step = np.linalg.norm(np.diff(added, axis=0), axis=2).max()
    assert step < 0.85 * limit


def test_hold_to_limit_prevents_mesh_creasing_without_damping_calm_frames():
    """A steep local shear that would crease an edge is eased under STRAIN_LIMIT; calm frames stay
    untouched."""
    shapes = np.array([[[0.02, 0.0, 0.0], [0.0, 0.0, 0.0]]])    # strain 2.0 at strength 1
    edges = np.array([[0, 1]])
    lengths = np.array([0.01])
    calm = np.array([[0.2]])                                     # strain 0.4, well below knee
    hard = np.array([[0.8]])                                     # strain 1.6, would crease
    got_calm = sm.hold_to_limit(calm, shapes, 0.1, edges=edges, edge_lengths=lengths)
    got_hard = sm.hold_to_limit(hard, shapes, 0.1, edges=edges, edge_lengths=lengths)
    # Calm frame matches displacement-only hold_to_limit exactly
    np.testing.assert_allclose(got_calm, sm.hold_to_limit(calm, shapes, 0.1), atol=1e-12)
    # Hard frame is held under STRAIN_LIMIT
    hard_strain = np.linalg.norm(got_hard[0, 0] * (shapes[0, 0] - shapes[0, 1])) / lengths[0]
    assert hard_strain < sm.STRAIN_LIMIT


def test_keep_clear_recovers_between_brief_contacts_and_matches_across_frame_rates():
    """Brief arm-like contacts must ease out quickly once clear, and last the same time at 30 and
    60 frames a second."""
    rest, push = np.array([[0.0, 0.5, 0.3]]), np.array([[[0.0, 0.0, -0.3]]])
    mesh = gs.Skinned(rest, np.zeros((0, 3), int), np.array([[0]]), np.array([[1.0]]), 0)
    capsule = (1, np.array([0, 0, 0.0]), np.array([0, 1.0, 0]), 0.2)

    def run(fps: int) -> np.ndarray:
        n = fps                                                  # 1 second loop
        t = np.arange(n + 1) / fps
        # Two brief contacts 0.30 s apart (like arm swings in a run), clear in between
        skin = np.tile(np.eye(4), (n + 1, 2, 1, 1))
        away = np.where((np.abs(t - 0.20) < 0.04) | (np.abs(t - 0.50) < 0.04), 0.0, 1.0)
        skin[:, 1, 0, 3] = away
        poses = sm.Poses(t, skin, np.zeros((2, 3)), [-1, 0])
        strength = np.ones((n + 1, 1))
        held, _ = sm.keep_clear(strength, push, mesh, np.array([0]), poses, [capsule], 0.0, 0.01, n)
        return held[:, 0]

    at30, at60 = run(30), run(60)
    # Fully recovered in the middle of the 0.22 s clear gap (t = 0.35 s -> frame 10..11 at 30 fps)
    assert at30[10:12].max() > 0.95
    # 30 fps and 60 fps agree closely on shared frames
    assert np.abs(at30 - at60[::2]).max() < 0.12


# ---- messages


@pytest.mark.parametrize(("row", "message"), [
    ({"at": [0, 0], "size": 0.2}, "must be a point"),
    ({"at": [0, 0, float("nan")], "size": 0.2}, "must be a point"),
    ({"at": [0, 0, 0], "size": 0.9}, "size"),
    ({"at": [0, 0, 0], "size": 0.2, "softness": 2}, "softness"),
    ({"at": [0, 0, 0], "size": 0.2, "kind": "jelly"}, "flesh or hanging"),
    ({"at": [0, 0, 0], "size": 0.2, "colour": 1}, "colour"),
])
def test_bad_spots_are_explained(row, message):
    with pytest.raises(ValueError, match=message):
        sm.parse_spots({"spots": [row]})


def test_spots_that_cannot_work_are_explained():
    glb = animated_glb()
    for spot, message in ((sm.Spot("far", (5, 5, 5), 0.1), "not on the model"),
                          (sm.Spot("all", (0, 0.9, 0), 5.0, kind="hanging"), "whole separate piece")):
        with pytest.raises(ValueError, match=message):
            sm.add_soft_motion(glb, [spot])
    with pytest.raises(ValueError, match="animate it first"):
        sm.add_soft_motion(animated_glb(animated=False), [HAT])


def test_evening_out_fades_into_what_is_held_and_carries_a_trim_along():
    """Movement stops over a distance, not at one edge; a layer lying on the area moves with it; another bone does not."""
    line = np.array([[x, 0.0, 0.0] for x in np.arange(0, 2.01, 0.1)])      # 21 points; the first 10 move
    trim, hand = [[0.3, 0.001, 0.0]], [[0.3, 0.0, 0.002]]
    points = np.vstack([line, trim, hand])
    bone = np.r_[np.zeros(len(line) + 1, int), 1]
    vertices = np.arange(10)
    radius = 0.3 / sm.SMOOTH
    away = np.linalg.norm(points - [0.45, 0, 0], axis=1)
    moved = np.tile([0.0, 0.0, 1.0], (1, len(vertices), 1))
    out, at = sm.even_out(points, np.array([[i, i + 1, i + 1] for i in range(len(line) - 1)]), moved, vertices, bone[:, None], np.ones((len(points), 1)), away, radius)
    z = np.zeros(len(points))
    z[at] = out[0, :, 2]
    assert z[0] > 0.7
    assert np.abs(np.diff(z[:len(line)])).max() < 0.3           # was a step of 1
    assert z[len(line)] == pytest.approx(z[3], abs=0.01)        # the trim
    assert z[len(line) + 1] == 0                                # the hand beside it
    assert z[len(line) - 1] == 0                                # far from the area


def test_a_held_pose_beside_a_move_stays_still():
    """A one-key clip (the neutral pose humanoids get) is left still; the move beside it still wobbles."""
    out, report = sm.add_soft_motion(animated_glb(held_pose=True), [HAT])
    document, binary = parse_glb(out)
    assert [a["name"] for a in document["animations"]] == ["move", "neutral_pose"]
    assert report["spots"][0]["moves"][0]["peak_percent_of_height"] > 0
    held = [c for c in document["animations"][1]["channels"] if c["target"]["path"] == "weights"]
    assert held, "the held pose needs its shape keys set too"
    for channel in held:
        values = gs.read_accessor(document, binary, document["animations"][1]["samplers"][channel["sampler"]]["output"])
        assert np.allclose(values, 0)


def test_only_held_poses_is_refused():
    with pytest.raises(ValueError, match="no move to follow"):
        sm.add_soft_motion(animated_glb(np.zeros((2, 3))), [HAT])
