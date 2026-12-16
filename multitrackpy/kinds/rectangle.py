"""Something rectangular, e.g. a screen: its corners one after the other, from the upper left one clockwise as seen from its
front. Complete with three of them."""
import numpy as np

from multitrackpy.frames import fit_rectangle
from multitrackpy.kinds import Kind

ORDER = 40
HINT = "Corners one after the other around it; for a screen from its upper left corner clockwise."


class Rectangle(Kind):
    TEXT = "rectangle, e.g. a screen"
    POINTS = ('corner0', 'corner1', 'corner2', 'corner3')

    def polygon(self, points):
        """A clicked corner that is off shows next to it."""
        try:
            return fit_rectangle(points[:4]).corners
        except ValueError:
            return None

    def describe(self, points, unit):
        if points is None:
            return HINT
        try:
            r = fit_rectangle(points[:4])
        except ValueError as e:
            return f"{HINT}\n{e}"
        return (f"{r.width:.2f} × {r.height:.2f} {unit}, corners off by up to {np.nanmax(r.distance):.2f} {unit}"
                + ("" if np.all(np.isfinite(r.distance)) else "; the missing corner follows from the others"))

    def info(self, points):
        """What is fitted to the corners: exactly rectangular, and complete if one is missing."""
        try:
            r = fit_rectangle(points[:4])
        except ValueError:
            return {'rectangle': None}
        return {'rectangle': {'corners': [[round(float(v), 4) for v in xyz] for xyz in r.corners],
                              'width': round(r.width, 4), 'height': round(r.height, 4),
                              'max_distance': round(float(np.nanmax(r.distance)), 4)}}
