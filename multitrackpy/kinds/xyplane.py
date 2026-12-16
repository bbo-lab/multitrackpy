"""Points on a horizontal plane: they define world, with z up along gravity."""
import numpy as np

from multitrackpy import frames
from multitrackpy.kinds import Kind
from multitrackpy.naming import CAMERA_SYSTEM, WORLD

ORDER = 20


class XYPlane(Kind):
    TEXT = "xy plane (defines world)"
    LIVES_IN, DEFINES = CAMERA_SYSTEM, WORLD

    def system(self, names, points, rig, number):
        """The plane is fitted to all solved points; z is its normal and points up, i.e. to the side of the cameras; the
        origin is the first point, x points from the first to the second point (both projected onto the plane)."""
        solved = np.all(np.isfinite(points), axis=1)
        if len(points) < 2 or not np.all(solved[:2]):
            raise ValueError("The first two points of the xy plane (origin, and direction of x) have to be solved")
        frame, plane = frames.world_from_plane(points[solved], up=rig.centers.mean(axis=0))
        rule = {'plane': 'fitted to all solved points', 'z': 'normal of the plane, up (towards the cameras)',
                'origin': names[0], 'x_towards': names[1]}
        distance = {n: round(float(d), 4) for n, d in zip(np.array(names)[solved], plane.distance)}
        return frame, rule, {'plane_distance': distance, 'plane_rms': round(plane.rms, 4)}

    def polygon(self, points):
        return plane_rectangle(points[np.all(np.isfinite(points), axis=1)])


def plane_rectangle(points, margin=0.15):
    """Corners (4, 3) of a rectangle in the plane fitted to points (n, 3), around all of them with a margin (part of
    its size). The first two points give the direction of its sides. None if the points are on a line."""
    points = np.asarray(points, dtype=float)
    if len(points) < 3:
        return None
    center = points.mean(axis=0)
    _, s, vt = np.linalg.svd(points - center)
    if s[1] < 1e-9 * max(s[0], 1e-300):
        return None
    normal = vt[2]
    u = points[1] - points[0]
    u = u - (u @ normal) * normal
    if np.linalg.norm(u) < 1e-12:
        u = vt[0]
    u = u / np.linalg.norm(u)
    v = np.cross(normal, u)
    a, b = (points - center) @ u, (points - center) @ v
    pad = margin * max(np.ptp(a), np.ptp(b))
    return np.array([center + x * u + y * v for x, y in ((a.min() - pad, b.min() - pad), (a.max() + pad, b.min() - pad),
                                                         (a.max() + pad, b.max() + pad), (a.min() - pad, b.max() + pad))])
