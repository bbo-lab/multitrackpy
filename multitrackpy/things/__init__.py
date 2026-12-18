"""What can be shown of a result, as geometry in any of its coordinate systems. Every file in this folder is one kind of
things (see multitrackpy/plugins.py), for example plumb.py:

    import numpy as np
    from multitrackpy.naming import LEDS, XYPLANE
    from multitrackpy.things import Item, Thing

    class Plumb(Thing):
        def items(self, scene):
            yield Item((self.name, LEDS), 'line down to the xy plane', 'Objects', shown=('3d',))

        def available(self, scene, name, base):
            return scene.transformation(XYPLANE, base) is not None

        def geometry(self, scene, name, base, fridx, window):
            R, t = scene.pose(XYPLANE, base, fridx)
            center = scene.points_in(name, XYPLANE, fridx)[0].mean(axis=0)
            if np.all(np.isfinite(center)) and np.all(np.isfinite(t)):
                line = np.array([center, center * [1, 1, 0]]) @ R[0].T + t[0]
                yield {'kind': 'segments', 'xyz': line[None], 'colors': None}

No drawing happens here: the 3d view draws what geometry() returns, the videos project it with the calibration first (base:
camera_system). These are primitives, dicts with 'kind' and:

 * points: xyz (n, 3), labels (n)
 * segments: xyz (m, 2, 3), colors: None or (m) of 'x' / 'y' / 'z' (axes)
 * polyline: xyz (k, 3), NaN rows are gaps; fridx (k)
 * polygon: xyz (k, 3), a flat, filled area
"""
from dataclasses import dataclass

import numpy as np

from multitrackpy import plugins

PLACES = {'3d', 'video'}
PRIMITIVES = {'points': (2, 'labels'), 'segments': (3, 'colors'), 'polyline': (2, 'fridx'), 'polygon': (2, None)}
#             kind -> dimensions of xyz, what there is for each of its rows


@dataclass
class Item:
    """One thing: a row in the scene list."""
    key: tuple  # (Thing.name, its name): what it is called everywhere, e.g. ('object', 'leds')
    label: str
    group: str  # heading in the list; files can share one
    parent: tuple = None  # key of the row that this one is a child of
    in_videos: bool = True  # can be projected into the videos
    shown: tuple = ()  # where it is shown at first: '3d', 'video'

    def __post_init__(self):
        if not PLACES.issuperset(self.shown):
            raise ValueError(f"shown has to be of {sorted(PLACES)}, not {self.shown}")


class Thing:
    """scene is always the scene.Scene, name the second part of the key of an item."""
    name = None  # that of its file
    FAR = False  # around everything else: not considered when the 3d view is fitted to what it shows

    def items(self, scene):
        """Yields the Items that there can be in this scene, whether or not they are available."""
        raise NotImplementedError

    def available(self, scene, name, base):
        """Whether there is something to show in this coordinate system."""
        return True

    def still(self, scene, name, base, window):
        """Whether it looks the same at all frames: it is then not calculated again for each of them."""
        return False

    def color(self, scene, name):
        """A number in the palette of the display, or (red, green, blue), or None: grey."""

    def geometry(self, scene, name, base, fridx, window):
        """Primitives (see above) at frame fridx, none if there is nothing to show at this frame.

        window: for trajectories: frames before and after fridx (None: the whole recording). Further arguments of
        scene.Scene.geometry() are passed on, they need a default.
        """
        raise NotImplementedError


def available():
    """The things of all files: name -> Thing."""
    return plugins.objects(__name__, Thing)


def checked(primitives):
    """A list of these primitives. ValueError or KeyError if one of them cannot be drawn."""
    primitives = list(primitives)
    for prim in primitives:
        n_dims, per_row = PRIMITIVES[prim['kind']]
        shape, values = np.shape(prim['xyz']), None if per_row is None else prim[per_row]
        if len(shape) != n_dims or shape[-1] != 3 or (values is not None and len(values) != shape[0]):
            raise ValueError(f"{prim['kind']} with xyz {shape}" + ("" if values is None else f" and {len(values)} {per_row}"))
    return primitives
