"""Vector operations for freehand texture selections."""

import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

from .core import point_membership


def _triangulate(edges):
    vertices, inverse = np.unique(edges.reshape(-1, 2), axis=0, return_inverse=True)
    indices = inverse.reshape(-1, 2)
    constraints = [tuple(pair) for pair in indices.tolist() if pair[0] != pair[1]]
    vertices, _, faces, *_ = delaunay_2d_cdt(
        [Vector(point) for point in vertices], constraints, [], 0, 0.0001, False)
    points = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int).reshape(-1, 3)
    return points, faces, points[faces].mean(axis=1) if len(faces) else np.empty((0, 2))


def combine(current, stroke, mode):
    if current is None or mode == 'REPLACE':
        return stroke
    points, faces, centers = _triangulate(np.concatenate((current, stroke)))
    original = point_membership(centers, current)[0]
    drawn = point_membership(centers, stroke)[0]
    if mode == 'ADD':
        keep = original | drawn
    elif mode == 'SUBTRACT':
        keep = original & ~drawn
    else:
        keep = original & drawn
    return _boundary(points, faces[keep])


def include_faces(current, additions):
    outlines = [current, *additions] if current is not None else additions
    if not outlines:
        return np.empty((0, 2, 2))
    points, faces, centers = _triangulate(np.concatenate(outlines))
    keep = point_membership(centers, current)[0] if current is not None else np.zeros(len(faces), dtype=bool)
    for edges in additions:
        bounds = edges[:, 0]
        candidates = np.flatnonzero(~keep & np.all(centers >= bounds.min(axis=0), axis=1)
                                   & np.all(centers <= bounds.max(axis=0), axis=1))
        keep[candidates] = point_membership(centers[candidates], edges)[0]
    return _boundary(points, faces[keep])


def intersects_face(edges, face):
    # Boundary contact alone must not pull in a neighboring UV island.
    for segments, outline in ((face, edges), (edges, face)):
        samples = np.concatenate((segments[:, 0], segments.mean(axis=1)))
        inside, boundary = point_membership(samples, outline)
        if np.any(inside & ~boundary):
            return True
    for start, end in face:
        delta = end - start
        sides = delta[0] * (edges[:, :, 1] - start[1]) - delta[1] * (edges[:, :, 0] - start[0])
        other = edges[:, 1] - edges[:, 0]
        a = other[:, 0] * (start[1] - edges[:, 0, 1]) - other[:, 1] * (start[0] - edges[:, 0, 0])
        b = other[:, 0] * (end[1] - edges[:, 0, 1]) - other[:, 1] * (end[0] - edges[:, 0, 0])
        if np.any((sides[:, 0] * sides[:, 1] < -1e-10) & (a * b < -1e-10)):
            return True
    return False


def face_coverage(face, outlines):
    """Measure each lasso's share of a UV face in continuous coordinates."""
    points, faces, centers = _triangulate(np.concatenate([face, *outlines]))
    within = point_membership(centers, face)[0]
    triangles = points[faces[within]]
    centers = centers[within]
    a, b = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    areas = np.abs(a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0])
    total = areas.sum()
    if total < 1e-9:
        return np.zeros(len(outlines))
    return np.array([areas[point_membership(centers, outline)[0]].sum() / total
                     for outline in outlines])


def _boundary(points, faces):
    borders = set()
    for a, b, c in faces:
        for start, end in ((a, b), (b, c), (c, a)):
            edge = (min(start, end), max(start, end))
            if edge in borders:
                borders.remove(edge)
            else:
                borders.add(edge)
    return points[np.array(sorted(borders), dtype=int)].reshape(-1, 2, 2)


def fill_triangles(edges):
    points, faces, centers = _triangulate(edges)
    return points[faces[point_membership(centers, edges)[0]]].reshape(-1, 2)
