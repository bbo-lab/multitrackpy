"""The points of the objects at a frame: the LEDs with struts, marked objects with the area of their kind."""
import numpy as np

from multitrackpy import kinds, plugins
from multitrackpy.things import Item, Thing

ORDER = 10


class Objects(Thing):
    def items(self, scene):
        for name in scene.objects:
            yield Item((self.name, name), name, 'Objects', shown=('3d', 'video'))

    def available(self, scene, name, base):
        return name in scene.objects and scene.transformation(scene.objects[name]['coordinate_system'], base) is not None

    def still(self, scene, name, base, window):
        data = scene.objects.get(name)
        return data is None or not (data['dynamic'] or scene.moves(data['coordinate_system'], base))

    def color(self, scene, name):
        return list(scene.objects).index(name) if name in scene.objects else None

    def geometry(self, scene, name, base, fridx, window):
        data = scene.objects[name]
        xyz = scene.points_in(name, base, fridx)[0]
        ok = np.all(np.isfinite(xyz), axis=1)
        if not np.any(ok):
            return
        yield {'kind': 'points', 'xyz': xyz[ok], 'labels': [n for n, o in zip(data['point_names'], ok) if o]}
        pairs = [(a, b) for strut in data.get('struts') or [] for a, b in zip(strut[:-1], strut[1:]) if ok[a] and ok[b]]
        if pairs:
            yield {'kind': 'segments', 'xyz': xyz[np.array(pairs)], 'colors': None}
        corners = plugins.call(f"Kind {data['kind']}", kinds.of(data['kind']).polygon, xyz)
        if corners is not None:
            yield {'kind': 'polygon', 'xyz': corners}
