"""Geometry on plain arrays: rigid transforms, rays, point sets. No knowledge of cameras, blobs or LEDs.

Poses are kept as rotation matrix and translation, X_world = R @ x + t, because the pose search handles thousands of
them per frame in stacked arrays. `rigid_transforms` converts to bbo.geometry.RigidTransform for code that works
with those.

Relation to bbo.geometry (see also the review document in the bbo repository, docs/geometry_review.md):
 * rotation_vectors, rotation_matrices and lines_meeting_point use bbo.geometry (rot_from_nanmatrix,
   from_rotvec_rot, intersect, point_line_distance).
 * kabsch is bbo.geometry.align_points for stacks of point sets, with arrays as result. This needs a bbo with the
   extended align_points (branch geometry-extensions of bbo at the time of writing).
 * closest_points_of_rays and line_fit have counterparts on that branch as well (closest_points_between_lines,
   best_fit_line) and can become calls of them.
"""
import warnings

import numpy as np
from bbo import geometry as bbo_geometry
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


# ---------------------------------------------------------------------------------------------------------------------
# Rotations and rigid transforms
# ---------------------------------------------------------------------------------------------------------------------
def rotvec_to_matrix(w):
    """Rotation matrix of one rotation vector (3,). For the small steps of an optimization: the first order term is
    kept for tiny angles."""
    theta = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if theta < 1e-8:
        return np.eye(3) + K
    return np.eye(3) + np.sin(theta) / theta * K + (1 - np.cos(theta)) / theta ** 2 * (K @ K)


def rotation_vectors(R):
    """Rotation matrices (n, 3, 3) -> rotation vectors (n, 3). NaN stays NaN."""
    return bbo_geometry.rot_from_nanmatrix(np.asarray(R, dtype=float).reshape(-1, 3, 3)).as_rotvec()


def rotation_matrices(rvec):
    """Rotation vectors (n, 3) -> rotation matrices (n, 3, 3). NaN stays NaN."""
    return bbo_geometry.from_rotvec_rot(np.asarray(rvec, dtype=float).reshape(-1, 3)).as_matrix()


def rigid_transforms(R, t):
    """Poses (n, 3, 3), (n, 3) (or a single one) as bbo.geometry.RigidTransform; NaN poses stay NaN."""
    R, t = np.asarray(R, dtype=float), np.asarray(t, dtype=float)
    return bbo_geometry.RigidTransform(rotation=bbo_geometry.rot_from_nanmatrix(R), translation=t)


def kabsch(A, B):
    """Rigid transforms mapping point sets A (..., n, 3) onto B (..., n, 3): B ~ A @ R.T + t.

    bbo.geometry.align_points, with the result as arrays (R (..., 3, 3), t (..., 3)) instead of RigidTransform
    objects. Point sets on a line have no unique rotation; they are part of the pose search (the caller rejects
    what does not fit), so the warning of align_points for them is not shown.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Optimal rotation is not uniquely', category=UserWarning)
        return bbo_geometry.align_points(B, A, return_rssd=False, return_class='tuple')


def max_displacement(points, R1, t1, R2, t2):
    """Largest distance that one of the points (n, 3) moves between the poses (R1, t1) and (R2, t2)."""
    return float(np.linalg.norm((points @ R1.T + t1) - (points @ R2.T + t2), axis=1).max())


# ---------------------------------------------------------------------------------------------------------------------
# Points
# ---------------------------------------------------------------------------------------------------------------------
def pairwise_dist(A, B=None):
    """Distances between all points of A (n, d) and B (m, d) (default: A), (n, m)."""
    B = A if B is None else B
    return np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)


def cluster_points(points, max_dist):
    """Groups points (n, d) that are connected by chains of neighbors closer than max_dist.

    Returns (number of clusters, cluster index of each point)."""
    if len(points) < 2:
        return len(points), np.zeros(len(points), dtype=int)
    return connected_components(csr_matrix(pairwise_dist(points) < max_dist), directed=False)


def line_fit(points):
    """Best fit line through points (n, 3). Returns (point on line, unit direction, rms distance)."""
    c = points.mean(axis=0)
    _, s, vt = np.linalg.svd(points - c)
    rms = np.sqrt(np.sum(s[1:] ** 2) / len(points))
    return c, vt[0], float(rms)


# ---------------------------------------------------------------------------------------------------------------------
# Rays
# ---------------------------------------------------------------------------------------------------------------------
def closest_points_of_rays(origin_a, directions_a, origin_b, directions_b):
    """Closest approach of every ray of bundle a to every ray of bundle b.

    origin_a, origin_b: (3,) common origin of each bundle. directions_a (na, 3), directions_b (nb, 3): unit vectors.
    Returns (points on a (na, nb, 3), points on b (na, nb, 3), position along a (na, nb), position along b (na, nb)).
    Parallel rays give NaN. Negative positions are behind the origin.
    """
    w0 = origin_a - origin_b
    b = directions_a @ directions_b.T
    d, e = directions_a @ w0, directions_b @ w0
    denom = 1 - b ** 2
    denom[denom < 1e-12] = np.nan
    s = (b * e[None, :] - d[:, None]) / denom
    u = (e[None, :] - b * d[:, None]) / denom
    p_a = origin_a + s[:, :, None] * directions_a[:, None, :]
    p_b = origin_b + u[:, :, None] * directions_b[None, :, :]
    return p_a, p_b, s, u


def lines_meeting_point(origins, directions):
    """Point closest to all lines (least squares), and its distance from each line.

    origins (n, 3), directions (n, 3) unit vectors. Returns (point (3,), distances (n,)); NaN if the lines are
    parallel."""
    X = bbo_geometry.intersect(origins, directions)
    return X, bbo_geometry.point_line_distance(origins, directions, X)
