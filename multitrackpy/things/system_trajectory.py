"""The path of the origin of a coordinate system that moves with the LEDs."""
from multitrackpy.scene import SYSTEM
from multitrackpy.things import Item, Thing

ORDER = 40


class SystemTrajectories(Thing):
    def items(self, scene):
        for system in scene.all_systems():
            if scene.on_head(system):
                yield Item((self.name, system), 'origin trajectory', 'Coordinate systems', parent=(SYSTEM, system))

    def available(self, scene, name, base):
        return scene.moves(name, base)

    def still(self, scene, name, base, window):
        return window is None

    def color(self, scene, name):
        return 3 + scene.all_systems().index(name)  # not the colours of the first objects

    def geometry(self, scene, name, base, fridx, window, max_points=4000):
        """max_points: the path is decimated to this number of positions."""
        frames = scene.frames_around(fridx, window, max_points)
        if len(frames):
            yield {'kind': 'polyline', 'xyz': scene.pose(name, base, frames)[1], 'fridx': frames, 'label': name}
