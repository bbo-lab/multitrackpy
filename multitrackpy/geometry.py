"""Geometry on plain arrays: rigid transforms, rays, point sets. No knowledge of cameras, blobs or LEDs.

Poses are kept as rotation matrix and translation, X_world = R @ x + t, because the pose search handles thousands of
them per frame in stacked arrays. `rigid_transforms` converts to bbo.geometry.RigidTransform for code that works
with those.

Relation to bbo.geometry:
 * quaternions, matrices_from_rotation_vectors and lines_meeting_point use bbo.geometry (rot_from_nanmatrix,
   from_rotvec_rot, intersect, point_line_distance).
 * kabsch is bbo.geometry.align_points for stacks of point sets, with arrays as result.
 * closest_points_between_line_pairs is the function of this name of bbo.geometry for unit directions, line_fit
   is bbo.geometry.best_fit_line.
 The functions of the last two points need bbo 0.9.0.
"""
import warnings

import numpy as np
from bbo import geometry as bbo_geometry
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation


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


def quaternions(R):
    """Rotation matrices (n, 3, 3) -> quaternions (n, 4) as x, y, z, w with w >= 0. NaN stays NaN."""
    q = bbo_geometry.rot_from_nanmatrix(np.asarray(R, dtype=float).reshape(-1, 3, 3)).as_quat()
    return np.where(q[:, 3:] < 0, -q, q)


def matrices_from_quaternions(q):
    """Quaternions (n, 4) as x, y, z, w, of any length and sign -> rotation matrices (n, 3, 3). NaN stays NaN."""
    q = np.asarray(q, dtype=float).reshape(-1, 4)
    R, ok = np.full((len(q), 3, 3), np.nan), np.all(np.isfinite(q), axis=1)
    if np.any(ok):
        R[ok] = Rotation.from_quat(q[ok]).as_matrix()
    return R


def matrices_from_rotation_vectors(rvec):
    """Rotation vectors (n, 3) -> rotation matrices (n, 3, 3). NaN stays NaN."""
    return bbo_geometry.from_rotvec_rot(np.asarray(rvec, dtype=float).reshape(-1, 3)).as_matrix()


def yaw_pitch_roll(R):
    """Angles (n, 3) in degrees of rotation matrices (n, 3, 3) that map a body with x forward, y left, z up into a
    system with z up: yaw around z, then pitch around the new y, then roll around the new x. Yaw is positive to the
    left, pitch with the nose up (as the pitch offset of anat), roll with the right side down. NaN stays NaN."""
    R = np.asarray(R, dtype=float)
    return np.rad2deg(np.stack((np.arctan2(R[:, 1, 0], R[:, 0, 0]), np.arcsin(np.clip(R[:, 2, 0], -1, 1)),
                                np.arctan2(R[:, 2, 1], R[:, 2, 2])), axis=1))


# Euler angles of the MATLAB tool multitrack (pitchrollyaw2rotmat_dg): ea = (pitch, roll, yaw) in rad, for the legacy
# method and MTT files
def ea_to_matrix(ea):
    pitch, roll, yaw = ea
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    B = np.array([[1, 0, 0], [0, cr, sr], [0, -sr, cr]])
    C = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
    D = np.array([[cy, sy, 0], [-sy, cy, 0], [0, 0, 1]])
    return D @ C @ B


def matrix_to_ea(A):
    """The two Euler angle solutions of a rotation matrix, (2, 3) with rows (pitch, roll, yaw)."""
    out = np.zeros((2, 3))
    theta = np.arcsin(np.clip(A[2, 0], -1, 1))
    for i, th in enumerate((theta, np.pi - theta)):
        c = np.cos(th)
        out[i] = (th, np.arctan2(-A[2, 1] / c, A[2, 2] / c), np.arctan2(-A[1, 0] / c, A[0, 0] / c))
    return out


def eas_to_matrices(ea):
    R = np.full((len(ea), 3, 3), np.nan)
    for i in np.flatnonzero(np.all(np.isfinite(ea), axis=1)):
        R[i] = ea_to_matrix(ea[i])
    return R


def matrices_to_eas(R):
    """Euler angles for a sequence of rotations: of the two solutions, the one closer to the frame before (as
    multitrack.import.pytracking)."""
    ea = np.full((len(R), 3), np.nan)
    prev = np.zeros(3)
    for i in np.flatnonzero(np.all(np.isfinite(R), axis=(1, 2))):
        a = matrix_to_ea(R[i])
        ea[i] = prev = a[np.argmin(np.sum(np.abs(a - prev), axis=1))]
    return ea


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
def rms(values):
    """Root mean square of the values that are not NaN, NaN if there are none."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(values ** 2))) if len(values) else np.nan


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
    """Best fit line through points (n, 3). Returns (point on line, unit direction, rms distance).

    bbo.geometry.best_fit_line."""
    centroid, direction, rms = bbo_geometry.best_fit_line(points)
    return centroid, direction, float(rms)


# ---------------------------------------------------------------------------------------------------------------------
# Rays
# ---------------------------------------------------------------------------------------------------------------------
def closest_points_between_line_pairs(origin_a, direction_a, origin_b, direction_b):
    """Closest approach of two rays, a and b, for any number of such pairs: bbo.geometry's function of this name
    for unit directions.

    All arguments are (..., 3) and are broadcast against each other; for every ray of one camera against every
    ray of another: direction_a[:, None], direction_b[None]. Directions are unit vectors.
    Returns (points on a (..., 3), points on b (..., 3), position along a (...), position along b (...)).
    Parallel rays give NaN. Negative positions are behind the origin.
    """
    return bbo_geometry.closest_points_between_line_pairs(origin_a, direction_a, origin_b, direction_b,
                                                          normalized=True)


def lines_meeting_point(origins, directions):
    """Point closest to all lines (least squares), and its distance from each line.

    origins (n, 3), directions (n, 3) unit vectors. Returns (point (3,), distances (n,)); NaN if the lines are
    parallel."""
    X = bbo_geometry.intersect(origins, directions)
    return X, bbo_geometry.point_line_distance(origins, directions, X)
