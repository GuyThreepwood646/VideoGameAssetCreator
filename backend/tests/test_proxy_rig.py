"""Dense models are rigged through a light copy: the weights and soft-motion shapes come across to the full mesh."""

import numpy as np
from soft_fixtures import animated_glb, column

from vgac import proxyrig
from vgac.blender import densemesh
from vgac.glb_compress import parse_glb
from vgac.softbody import glb_shapes


def _files(tmp_path):
    proxy = tmp_path / "proxy.glb"
    proxy.write_bytes(animated_glb(points=column(25, 6)[0], faces=column(25, 6)[1]))
    points, faces = column(73, 16)
    full = tmp_path / "full.glb"
    full.write_bytes(animated_glb(points=points, faces=faces, parts=2))
    return proxy, full


def test_graft_gives_the_full_mesh_the_proxys_weights(tmp_path):
    proxy, full = _files(tmp_path)
    out = tmp_path / "out.glb"
    report = proxyrig.graft(full, proxy, out)
    body, before = proxyrig.read_body(out), proxyrig.read_body(full)
    assert report["triangles"] == len(before.faces) and len(body.pos) == len(before.pos)
    assert np.allclose(body.weights.sum(axis=1), 1, atol=1e-5) and body.weights.shape[1] == 4
    head = (body.weights * (body.joints == 1)).sum(axis=1)
    expected = (before.weights * (before.joints == 1)).sum(axis=1)
    assert np.abs(head - expected).max() < 0.1
    # points at one place (the split between the two parts) move as one
    _, place = np.unique(body.pos.round(6), axis=0, return_inverse=True)
    for value in range(2):
        high = np.full(place.max() + 1, -np.inf)
        low = np.full(place.max() + 1, np.inf)
        here = (body.weights * (body.joints == value)).sum(axis=1)
        np.maximum.at(high, place.ravel(), here)
        np.minimum.at(low, place.ravel(), here)
        assert (high - low).max() < 1e-5


def test_soft_shapes_are_carried_to_the_full_mesh(tmp_path):
    proxy, full = _files(tmp_path)
    mesh = glb_shapes.skinned_mesh(*parse_glb(proxy.read_bytes()))
    x, y, z = mesh.points.T
    bend = np.zeros((1, len(mesh.points), 3), np.float32)
    bend[0, :, 2] = 0.05 * np.clip(1 - np.abs(y - 0.9) / 0.3, 0, 1) * (z > 0.19)
    soft = tmp_path / "soft.glb"
    soft.write_bytes(glb_shapes.add_shapes(proxy.read_bytes(), ["a"], bend, [(np.array([0.0]), np.ones((1, 1)))]))
    out = tmp_path / "out.glb"
    assert proxyrig.carry_shapes(full, soft, out) == 1
    document, binary = parse_glb(out.read_bytes())
    moved = np.concatenate([glb_shapes.read_accessor(document, binary, p["targets"][0]["POSITION"])
                            for p in document["meshes"][0]["primitives"]])
    points = proxyrig.read_body(out).pos
    front = (points[:, 2] > 0.19) & (np.abs(points[:, 0]) < 0.1)
    expected = 0.05 * np.clip(1 - np.abs(points[:, 1] - 0.9) / 0.3, 0, 1)
    assert np.abs(moved[front, 2] - expected[front]).max() < 0.005
    assert not moved[points[:, 2] < 0].any()


def test_outward_pieces_tells_a_closed_box_from_an_inside_out_one():
    points = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]  # wound outward
    faces = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    both = np.concatenate([faces, faces[:, ::-1] + len(points)])
    co = np.concatenate([points, points + [2, 0, 0]])
    edges = np.sort(np.stack([both, np.roll(both, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
    unique, loop_edge = np.unique(edges, axis=0, return_inverse=True)
    start = np.arange(len(both)) * 3
    total = np.full(len(both), 3)
    labels, outward = densemesh.outward_pieces(co, both.ravel(), loop_edge.ravel(), start, total, len(unique))
    assert len(np.unique(labels)) == 2
    volume = densemesh.signed_volumes(co, both.ravel(), start, total, labels)[np.unique(labels)]
    assert volume[0] * volume[1] < 0 and len(outward) == 1
