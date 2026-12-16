"""The paths of the points of an object over a range of frames."""
import numpy as np

from multitrackpy.scene import OBJECT
from multitrackpy.things import Item, Thing

ORDER = 20


class ObjectTrajectories(Thing):
    def items(self, scene):
        for name in scene.objects:
            yield Item((self.name, name), 'trajectory', 'Objects', parent=(OBJECT, name))

    def available(self, scene, name, base):
        data = scene.objects.get(name)
        if data is None or scene.transformation(data['coordinate_system'], base) is None:
            return False
        return data['dynamic'] or scene.moves(data['coordinate_system'], base)

    def still(self, scene, name, base, window):
        return window is None

    def color(self, scene, name):
        return list(scene.objects).index(name) if name in scene.objects else None

    def geometry(self, scene, name, base, fridx, window, max_points=4000):
        """max_points: a path is decimated to this number of positions."""
        data = scene.objects[name]
        frames = scene.frames_around(fridx, window, max_points, np.asarray(data['fridx']) if data['dynamic'] else None)
        if len(frames) == 0:
            return
        xyz = scene.points_in(name, base, frames)
        for i, label in enumerate(data['point_names']):
            if np.any(np.isfinite(xyz[:, i, 0])):
                yield {'kind': 'polyline', 'xyz': xyz[:, i], 'fridx': frames, 'label': label}
