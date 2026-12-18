"""Points around an area on a horizontal plane: they define the coordinate system xyplane. The normal (z) is determined using
the right-hand rule."""
import numpy as np

from multitrackpy import frames
from multitrackpy.kinds import Kind
from multitrackpy.naming import CAMERA_SYSTEM, XYPLANE

ORDER = 20


class XYPlane(Kind):
    TEXT = "xy plane (defines xyplane)"
    LIVES_IN, DEFINES, AXES = CAMERA_SYSTEM, XYPLANE, 'enu'

    def system(self, names, points, rig, number):
        """The plane is fitted to all solved points; z is its normal, by the right-hand rule over the points in their order;
        the origin is the first point, x points from the first to the second point (both projected onto the plane)."""
        solved = np.all(np.isfinite(points), axis=1)
        if len(points) < 2 or not np.all(solved[:2]):
            raise ValueError("The first two points of the xy plane (origin, and direction of x) have to be solved")
        frame, plane = frames.xyplane_from_points(points[solved])
        rule = {'method': 'plane_fit', 'normal': 'right_hand', 'origin': names[0], 'up': 'normal',
                'east': [names[0], names[1]], 'north': 'orthogonal', 'steps': ['up', 'east', 'north']}
        distance = {n: round(float(d), 4) for n, d in zip(np.array(names)[solved], plane.distance)}
        return frame, rule, {'plane_distance': distance}

    def polygon(self, points):
        return plane_outline(points[np.all(np.isfinite(points), axis=1)])

    def warning(self, points, rig):
        try:
            plane = frames.right_hand_plane(points)
        except ValueError:
            return ''  # then there is no xyplane, and system() says why
        if (rig.centers.mean(axis=0) - plane.point) @ plane.normal > 0:
            return ''
        return "z points away from the cameras"

    def describe(self, points, unit):
        return "The normal is determined using the right-hand rule"


def plane_outline(points):
    """Corners (k, 3), one after the other around it, of the area that is marked by points (n, 3): the points in their
    order, projected onto the plane fitted to them. Three points are completed to a parallelogram; their longest distance is
    its diagonal. None if there are fewer, or if they are on a line."""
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
    return corners
