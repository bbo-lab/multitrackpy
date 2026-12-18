"""Coordinate systems from marked points (see docs/gui_plan.md).

Tracking gives poses of the object model in calibration coordinates: X_cal = R_pose @ x_model + t_pose, i.e. the
transformation tracking_leds -> camera_system. Both coordinate systems are technical: camera_system is that of camera 0,
tracking_leds is defined by the LEDs. This module derives the two that analyses want, each as a rigid transformation
(Frame):

 * xyplane: camera_system -> the system of a marked plane, with z as its normal: up, if the plane is horizontal and marked
   counterclockwise (xyplane_from_points),
 * anat: tracking_leds -> a system of the head (x forward, y left, z up), from anatomical points in tracking_leds
   (anatomy_from_eyes_nose; frame_from_three_points for other rules),

and applies them to poses (apply). The points come from triangulate.py; markedobjects.py connects both with the
clicks and the files.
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


def right_hand_plane(points):
    """fit_plane() with the direction of the normal by the right-hand rule: seen from its tip, the points (n, 3) go
    counterclockwise around the area that they enclose in their order. Raises ValueError if that outline crosses itself."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    points = points[np.all(np.isfinite(points), axis=1)]
    plane = fit_plane(points)
    u = _unit(np.cross(plane.normal, np.eye(3)[np.argmin(np.abs(plane.normal))]), "The plane")
    xy = (points - plane.point) @ np.stack((u, np.cross(plane.normal, u)), axis=1)

    def side(a, b, p):
        """> 0: p is left of the line from a to b."""
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

    edges = list(zip(xy, np.roll(xy, -1, axis=0)))
    for i, (a, b) in enumerate(edges):
        for c, d in edges[i + 1:]:
            if side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0:
                raise ValueError("The outline through the points in their order crosses itself, so the direction of the "
                                 "normal is not defined. They have to go around the area one after the other")
    area = sum(a[0] * b[1] - a[1] * b[0] for a, b in edges) / 2
    if abs(area) < 1e-9 * np.max(np.ptp(xy, axis=0)) ** 2:
        raise ValueError("The points enclose no area in their order, so the direction of the normal is not defined")
    return plane if area > 0 else Plane(plane.point, -plane.normal, -plane.distance)


def xyplane_from_points(plane_points, origin=None, x_point=None):
    """The coordinate system xyplane, from points on a plane: z is its normal, along gravity if the plane is horizontal.

    plane_points (n, 3): points on the plane, in calibration coordinates, one after the other around an area and
        counterclockwise as seen from above: z follows from their order by the right-hand rule (right_hand_plane).
        The plane is fitted to all of them.
    origin: point that becomes the origin after projection onto the plane. Default: the first plane point.
    x_point: +x points from the origin towards this point (projected onto the plane). Default: the second plane
        point.

    y = z cross x. Returns (Frame calibration -> xyplane, Plane with z as its normal).
    """
    plane_points = np.asarray(plane_points, dtype=float).reshape(-1, 3)
    plane = right_hand_plane(plane_points)
    z = plane.normal
    o = plane.project(plane_points[0] if origin is None else origin)
    x = np.asarray(plane_points[1] if x_point is None else x_point, dtype=float) - o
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


def anatomy_from_eyes_nose(eye_left, eye_right, nose, pitch_offset=0.0):
    """Anatomical system of the head (FLU: x forward, y left, z up) from the two eyes and the nose, given in model
    coordinates. Origin: the point between the eyes.

     * pre-forward: from the point between the eyes to the nose,
     * pre-up: perpendicular to pre-forward and to the line between the eyes,
     * left: perpendicular to pre-forward and pre-up,
     * forward and up: pre-forward and pre-up, turned around the left axis by pitch_offset (rad; species specific:
       the line from the eyes to the nose is not what is called forward). A positive value pitches the anatomical
       axes up: forward then points above the line from the eyes to the nose.

    Returns the Frame model -> anatomy.
    """
    eye_left, eye_right = np.asarray(eye_left, dtype=float), np.asarray(eye_right, dtype=float)
    origin = 0.5 * (eye_left + eye_right)
    pre_forward = _unit(np.asarray(nose, dtype=float) - origin, "The forward direction")
    pre_up = _unit(np.cross(pre_forward, eye_left - eye_right), "The up direction")
    left = np.cross(pre_up, pre_forward)
    c, s = np.cos(pitch_offset), np.sin(pitch_offset)
    return Frame.from_axes(origin, c * pre_forward + s * pre_up, left, c * pre_up - s * pre_forward)


@dataclass
class Rectangle:
    corners: np.ndarray  # (4, 3) in the order of the points it was fitted to, one after the other around it
    width: float  # from corner 0 to corner 1
    height: float  # from corner 1 to corner 2
    distance: np.ndarray  # (4,) of each point from its corner, NaN for a point that is not solved

    @property
    def center(self):
        return self.corners.mean(axis=0)


def fit_rectangle(points):
    """Least squares rectangle through its four corners (4, 3), given one after the other around it. One of them may
    be missing (NaN): it follows from the other three. Raises ValueError if the points define no rectangle."""
    points = np.array(points, dtype=float).reshape(4, 3)
    solved = np.all(np.isfinite(points), axis=1)
    if np.count_nonzero(solved) < 3:
        raise ValueError(f"A rectangle needs at least 3 solved corners, got {np.count_nonzero(solved)}")
    c = points.copy()
    if not np.all(solved):
        k = int(np.flatnonzero(~solved)[0])
        c[k] = c[k - 1] + c[(k + 1) % 4] - c[(k + 2) % 4]
    # Corners are center -+ a -+ b, with a and b half the sides. The best a and b that are perpendicular to each other
    # are in the plane of the fitted ones, where only the angle of a is left to find.
    center, a, b = c.mean(axis=0), (-c[0] + c[1] + c[2] - c[3]) / 4, (-c[0] - c[1] + c[2] + c[3]) / 4
    what = "A side of the rectangle (its corners have to be given one after the other around it)"
    e1 = _unit(a, what)
    off = b - (b @ e1) * e1
    if np.linalg.norm(off) < 1e-6 * np.linalg.norm(a):
        raise ValueError(f"{what} is not defined: the corners are in line")
    e2 = _unit(off, what)
    a0, b1, b2 = a @ e1, b @ e1, b @ e2
    angle = 0.5 * np.arctan2(-2 * b1 * b2, a0 ** 2 + b2 ** 2 - b1 ** 2)
    u, v = np.cos(angle) * e1 + np.sin(angle) * e2, np.cos(angle) * e2 - np.sin(angle) * e1
    a, b = (a @ u) * u, (b @ v) * v
    corners = center + np.array([-a - b, a - b, a + b, -a + b])
    return Rectangle(corners, float(2 * np.linalg.norm(a)), float(2 * np.linalg.norm(b)),
                     np.linalg.norm(points - corners, axis=1))


def apply(R, t, xyplane=None, anatomy=None):
    """Poses model -> calibration, (n, 3, 3) and (n, 3), as poses anatomy -> xyplane: X_xyplane = R' @ x_anatomy + t'.

    xyplane: Frame calibration -> xyplane, anatomy: Frame model -> anatomy; None leaves that side as it is. NaN poses
    stay NaN. Returns (R', t').
    """
    R, t = np.asarray(R, dtype=float), np.asarray(t, dtype=float)
    if anatomy is not None:  # x_model = Ra.T @ (x_anatomy - ta)
        t = t - np.einsum('...ij,j->...i', R, anatomy.R.T @ anatomy.t)
        R = R @ anatomy.R.T
    if xyplane is not None:
        t = t @ xyplane.R.T + xyplane.t
        R = xyplane.R @ R
    return R, t
