"""Coordinate systems: three axes from the origin, x y z in red green blue."""
import numpy as np

from multitrackpy.naming import CAMERA_SYSTEM
from multitrackpy.things import Item, Thing

ORDER = 30


class Systems(Thing):
    def items(self, scene):
        for system in scene.all_systems():
            yield Item((self.name, system), system, 'Coordinate systems', shown=('3d',) if system == CAMERA_SYSTEM else ())

    def available(self, scene, name, base):
        return scene.transformation(name, base) is not None

    def still(self, scene, name, base, window):
        return not scene.moves(name, base)

    def geometry(self, scene, name, base, fridx, window, axis_length=None):
        """axis_length: default: scene.size()."""
        R, t = scene.pose(name, base, fridx)
        if np.all(np.isfinite(t[0])):
            ends = t[0] + (scene.size() if axis_length is None else axis_length) * R[0].T  # rows: the axes in base
            yield {'kind': 'segments', 'xyz': np.stack((np.broadcast_to(t[0], (3, 3)), ends), axis=1),
                   'colors': ['x', 'y', 'z']}
            yield {'kind': 'points', 'xyz': t[:1], 'labels': [name]}
