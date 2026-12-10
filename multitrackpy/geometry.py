"""Geometry on plain arrays: rigid transforms, rays, point sets. No knowledge of cameras, blobs or LEDs.

Poses are kept as rotation matrix and translation, X_world = R @ x + t, because the pose search handles thousands of
them per frame in stacked arrays. `rigid_transforms` converts to bbo.geometry.RigidTransform for code that works
with those.

Relation to bbo.geometry (see also the review document in the bbo repository, docs/geometry_review.md):
 * rotation_vectors, rotation_matrices are bbo.geometry.rot_from_nanmatrix / from_rotvec_rot.
 * kabsch, closest_points_of_rays, line_fit and lines_meeting_point are proposed as additions to bbo.geometry
   (align_points_stack, closest_points_between_lines, best_fit_line, intersect(..., return_distances)). Once these
   are released, the functions here can become imports.
"""
import numpy as np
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
    from scipy.spatial.transform import Rotation
    R = np.asarray(R, dtype=float).reshape(-1, 3, 3)
    rvec = np.full((R.shape[0], 3), np.nan)
    ok = np.all(np.isfinite(R), axis=(1, 2))
    if np.any(ok):
        rvec[ok] = Rotation.from_matrix(R[ok]).as_rotvec()
    return rvec


def rotation_matrices(rvec):
    """Rotation vectors (n, 3) -> rotation matrices (n, 3, 3). NaN stays NaN."""
    from scipy.spatial.transform import Rotation
    rvec = np.asarray(rvec, dtype=float).reshape(-1, 3)
    R = np.full((rvec.shape[0], 3, 3), np.nan)
    ok = np.all(np.isfinite(rvec), axis=1)
    if np.any(ok):
        R[ok] = Rotation.from_rotvec(rvec[ok]).as_matrix()
    return R


def rigid_transforms(R, t):
    """Poses (n, 3, 3), (n, 3) (or a single one) as bbo.geometry.RigidTransform; NaN poses stay NaN."""
    from bbo import geometry as bbo_geometry
    R, t = np.asarray(R, dtype=float), np.asarray(t, dtype=float)
    return bbo_geometry.RigidTransform(rotation=bbo_geometry.rot_from_nanmatrix(R), translation=t)


def kabsch(A, B):
    """Rigid transforms mapping point sets A (..., n, 3) onto B (..., n, 3): B ~ A @ R.T + t."""
    ca, cb = A.mean(axis=-2, keepdims=True), B.mean(axis=-2, keepdims=True)
    H = np.swapaxes(A - ca, -1, -2) @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.swapaxes(Vt, -1, -2) @ np.swapaxes(U, -1, -2)))
    D = np.zeros(H.shape)
    D[..., 0, 0] = 1
    D[..., 1, 1] = 1
    D[..., 2, 2] = d
    R = np.swapaxes(Vt, -1, -2) @ D @ np.swapaxes(U, -1, -2)
    t = cb[..., 0, :] - np.einsum('...ij,...j->...i', R, ca[..., 0, :])
    return R, t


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

    origins (n, 3), directions (n, 3) unit vectors. Returns (point (3,), distances (n,))."""
    Pm = np.eye(3)[None] - directions[:, :, None] * directions[:, None, :]
    X = np.linalg.solve(Pm.sum(axis=0), np.einsum('nij,nj->i', Pm, origins))
    return X, np.linalg.norm(np.einsum('nij,nj->ni', Pm, X - origins), axis=1)
