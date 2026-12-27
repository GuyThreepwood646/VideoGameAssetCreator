"""NumPy forms of prep.py's per-face loops, used above DENSE_TRIANGLES (Python objects for millions of faces take
gigabytes and minutes). No bpy, so the backend tests run them.

A mesh is given by its loops: `loop_vertex` and `loop_edge` (the vertex and edge of every corner, faces in order) and
`face_start` and `face_total` (each face's run of corners), as Blender's foreach_get reads them.
"""
import numpy as np

DENSE_TRIANGLES = 1_000_000


def face_of_loop(face_total):
    return np.repeat(np.arange(len(face_total)), face_total)


def shells(loop_edge, face_total):
    """A label per face: faces joined across edges share the smallest face number of their piece."""
    face = face_of_loop(face_total)
    order = np.argsort(loop_edge, kind="stable")
    e, f = loop_edge[order], face[order]
    same = e[1:] == e[:-1]
    a, b = f[1:][same], f[:-1][same]
    labels = np.arange(len(face_total))
    while True:
        low = np.minimum(labels[a], labels[b])
        before = labels.copy()
        np.minimum.at(labels, labels[a], low)
        np.minimum.at(labels, labels[b], low)
        while True:
            jumped = labels[labels]
            if np.array_equal(jumped, labels):
                break
            labels = jumped
        if np.array_equal(before, labels):
            return labels


def signed_volumes(co, loop_vertex, face_start, face_total, labels):
    """Six times nothing: the signed volume of every piece (indexed by its label), each about its own first point, so a
    piece far from the origin loses no precision."""
    face = face_of_loop(face_total)
    origin = np.zeros((len(face_total), 3))
    origin[labels] = co[loop_vertex[face_start]]  # any point of the piece will do
    origin = origin[labels][face]
    first = co[loop_vertex[face_start]][face] - origin
    corner = co[loop_vertex] - origin
    step = np.arange(len(loop_vertex)) - face_start[face]
    following = np.roll(corner, -1, axis=0)
    fan = (step >= 1) & (step <= face_total[face] - 2)
    part = np.einsum("ij,ij->i", first[fan], np.cross(corner[fan], following[fan])) / 6.0
    return np.bincount(labels[face[fan]], weights=part, minlength=len(face_total))


def closed(loop_edge, face_total, labels, edge_count):
    """True per label when every edge of the piece has two or more faces."""
    used = np.bincount(loop_edge, minlength=edge_count)
    open_face = np.bincount(labels[face_of_loop(face_total)], weights=(used[loop_edge] < 2), minlength=len(face_total))
    return open_face == 0


def outward_pieces(co, loop_vertex, loop_edge, face_start, face_total, edge_count):
    """(labels, the labels of the closed pieces that face outward)."""
    labels = shells(loop_edge, face_total)
    volume = signed_volumes(co, loop_vertex, face_start, face_total, labels)
    shut = closed(loop_edge, face_total, labels, edge_count)
    roots = np.unique(labels)
    return labels, roots[shut[roots] & (volume[roots] > 0)]


def face_keys(loop_vertex, face_start, face_total):
    """One value per face from its set of corners, for telling which faces a fill added."""
    face = face_of_loop(face_total)
    mixed = (loop_vertex.astype(np.uint64) + 1) * np.uint64(0x9E3779B97F4A7C15)
    mixed ^= mixed >> np.uint64(29)
    mixed *= np.uint64(0xBF58476D1CE4E5B9)
    return np.add.reduceat(mixed, face_start) + face_total.astype(np.uint64) if len(face) else np.zeros(0, np.uint64)


def edge_counts(loop_edge, edge_count):
    """(edges that are not between exactly two faces, edges of one face), as bmesh's is_manifold and is_boundary."""
    used = np.bincount(loop_edge, minlength=edge_count)
    return int((used != 2).sum()), int((used == 1).sum())
