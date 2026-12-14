"""Coordinate systems from marked points (see docs/gui_plan.md).

Tracking gives poses of the object model in calibration coordinates: X_cal = R_pose @ x_model + t_pose. Both
coordinate systems are technical: the calibration one is that of camera 0, the model one is defined by the LEDs.
This module derives the two that analyses want, each as a rigid transformation (Frame):

 * world: calibration coordinates -> a system with z along gravity, from points on a horizontal plane
   (world_from_plane),
 * anatomy: model coordinates -> a system of the head, from anatomical points in model coordinates
   (anatomy_from_eyes_nose, frame_from_three_points),

and applies them to poses (apply). The points come from triangulate.py.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Frame:
    """Rigid transformation into a coordinate system: x_new = R @ x_old + t."""
    R: np.ndarray  # (3, 3)
    t: np.ndarray  # (3,)

    def __post_init__(self):
        self.R = np.asarray(self.R, dtype=float).reshape(3, 3)
        self.t = np.asarray(self.t, dtype=float).reshape(3)

    def apply(self, points):
        """Points (..., 3) in the old system -> in the new system."""
        return np.asarray(points, dtype=float) @ self.R.T + self.t

    def inverse(self):
        return Frame(self.R.T, -self.R.T @ self.t)

    @staticmethod
    def from_axes(origin, x, y, z):
        """The system with this origin and these (orthonormal) axes, all given in the old system."""
        R = np.stack((x, y, z))
        return Frame(R, -R @ np.asarray(origin, dtype=float))


def _unit(v, what):
    v = np.asarray(v, dtype=float)
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError(f"{what} is not defined by the points (they coincide, are in line, or are not solved)")
    return v / norm


@dataclass
class Plane:
    point: np.ndarray  # (3,) centroid of the fitted points
    normal: np.ndarray  # (3,) unit vector
    distance: np.ndarray  # (n,) signed distance of each fitted point from the plane (along normal)

    @property
    def rms(self):
        return float(np.sqrt(np.mean(np.square(self.distance))))

    def project(self, points):
        """Points (..., 3) -> their closest points on the plane."""
        points = np.asarray(points, dtype=float)
        return points - ((points - self.point) @ self.normal)[..., None] * self.normal


def fit_plane(points):
    """Least squares plane through points (n, 3), n >= 3 and not on a line. The sign of the normal is arbitrary."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) < 3:
        raise ValueError(f"A plane needs at least 3 solved points, got {len(points)}")
    centroid = points.mean(axis=0)
    _, s, vt = np.linalg.svd(points - centroid)
    if s[1] < 1e-9 * max(s[0], 1e-300) or s[1] < 1e-12:
        raise ValueError("The points are on a line and define no plane")
    normal = vt[2]
    return Plane(centroid, normal, (points - centroid) @ normal)


def world_from_plane(plane_points, up, origin=None, x_point=None, x_direction=(1.0, 0.0, 0.0), z_up=True):
    """World system with z along gravity, from points on a horizontal plane.

    plane_points (n, 3): points on the plane, in calibration coordinates.
    up: a point on the upper side of the plane, e.g. a camera position for cameras above the arena (the plane fit
        itself cannot tell up from down).
    origin: point that becomes the origin after projection onto the plane (i.e. the plane is z = 0 and the origin is
        below or above this point). Default: centroid of the plane points.
    x_point: +x points from the origin towards this point (projected onto the plane). Default: x_direction.
    x_direction: direction in calibration coordinates whose projection onto the plane is +x, if there is no x_point
        (default: x axis of camera 0).
    z_up: z points up (True) or down (False). y completes the right handed system.

    Returns (Frame calibration -> world, Plane with its normal pointing up).
    """
    plane = fit_plane(plane_points)
    if (np.asarray(up, dtype=float) - plane.point) @ plane.normal < 0:
        plane = Plane(plane.point, -plane.normal, -plane.distance)
    z = plane.normal if z_up else -plane.normal
    o = plane.project(plane.point if origin is None else origin)
    x = np.asarray(x_direction, dtype=float) if x_point is None else np.asarray(x_point, dtype=float) - o
    x = _unit(x - (x @ z) * z, "The x axis")
    return Frame.from_axes(o, x, np.cross(z, x), z), plane


def frame_from_three_points(origin, towards, third, first='x', second='y'):
    """System from three points: origin at `origin`, axis `first` towards `towards`, and `third` in the half plane
    of positive `second` (i.e. `second` is the direction to `third`, made perpendicular to `first`). The remaining
    axis completes the right handed system. first, second: two different ones of 'x', 'y', 'z'."""
    names = 'xyz'
    if first not in names or second not in names or first == second:
        raise ValueError("first and second have to be two different ones of 'x', 'y', 'z'")
    origin = np.asarray(origin, dtype=float)
    a = _unit(np.asarray(towards, dtype=float) - origin, f"The {first} axis")
    b = np.asarray(third, dtype=float) - origin
    b = _unit(b - (b @ a) * a, f"The {second} axis")
    i, j = names.index(first), names.index(second)
    k = 3 - i - j
    axes = [None, None, None]
    axes[i], axes[j] = a, b
    # right handed: e_k = e_i x e_j for cyclic (i, j, k), else the negative
    axes[k] = np.cross(a, b) if (j - i) % 3 == 1 else -np.cross(a, b)
    return Frame.from_axes(origin, *axes)


def anatomy_from_eyes_nose(eye_left, eye_right, nose):
    """Anatomical system of the head from the two eyes and the nose (in model coordinates): origin at the midpoint
    of the eyes, y from the left to the right eye, x towards the nose (perpendicular to y), z = x cross y, which
    points down. Returns the Frame model -> anatomy."""
    eye_left, eye_right = np.asarray(eye_left, dtype=float), np.asarray(eye_right, dtype=float)
    return frame_from_three_points(0.5 * (eye_left + eye_right), eye_right, nose, first='y', second='x')


def apply(R, t, world=None, anatomy=None):
    """Poses model -> calibration, (n, 3, 3) and (n, 3), as poses anatomy -> world: X_world = R' @ x_anatomy + t'.

    world: Frame calibration -> world, anatomy: Frame model -> anatomy; None leaves that side as it is. NaN poses
    stay NaN. Returns (R', t').
    """
    R, t = np.asarray(R, dtype=float), np.asarray(t, dtype=float)
    if anatomy is not None:  # x_model = Ra.T @ (x_anatomy - ta)
        t = t - np.einsum('...ij,j->...i', R, anatomy.R.T @ anatomy.t)
        R = R @ anatomy.R.T
    if world is not None:
        t = t @ world.R.T + world.t
        R = world.R @ R
    return R, t
