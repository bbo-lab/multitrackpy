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
        return plane_outline(points[np.all(np.isfinite(points), axis=1)])


def plane_outline(points):
    """Corners (k, 3), one after the other around it, of the area that is marked by points (n, 3), in whatever order: the
    points themselves, projected onto the plane fitted to them. Three points are completed to a parallelogram; their
    longest distance is its diagonal. None if there are fewer, or if they are on a line."""
    try:
        plane = frames.fit_plane(points)
    except ValueError:
        return None
    corners = plane.project(points)
    if len(corners) == 3:
        sides = [np.linalg.norm(corners[k - 1] - corners[k - 2]) for k in range(3)]  # opposite of each corner
        k = int(np.argmax(sides))
        a, b, c = corners[k], corners[k - 2], corners[k - 1]
        return np.array([a, b, b + c - a, c])
    _, _, (u, v, _) = np.linalg.svd(corners - plane.point)
    angles = np.arctan2((corners - plane.point) @ v, (corners - plane.point) @ u)
    return corners[np.argsort(angles)]
