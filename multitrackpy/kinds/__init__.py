"""Kinds of marked objects (markedobjects.py): what an object is meant for. Every file in this folder is one (see
multitrackpy/plugins.py); its name is the `kind` in the files of the objects. A kind gives an object its first points, can
draw an area and say something about it, and can define a coordinate system. For example box.py:

    import numpy as np
    from multitrackpy.frames import frame_from_three_points
    from multitrackpy.kinds import Kind
    from multitrackpy.naming import CAMERA_SYSTEM

    class Box(Kind):
        TEXT, POINTS = "edges of a box (defines box_corner)", ('corner', 'along_x', 'along_y')
        LIVES_IN, DEFINES = CAMERA_SYSTEM, 'box_corner'

        def system(self, names, points, rig, number):
            rule = {'method': 'three_points', 'origin': 'corner', 'x': ['corner', 'along_x'], 'y': ['corner', 'along_y'],
                    'z': 'orthogonal', 'steps': ['x', 'y', 'z']}
            return frame_from_three_points(*points[:3]), rule, {}

        def describe(self, points, unit):
            return f"{np.linalg.norm(points[1] - points[0]):.2f} {unit} along x"

Points are always arrays (n, 3) in the coordinate system of the object: first those in POINTS, then the others; NaN for
those that are not solved. Objects of a kind that is not here (any more) are shown as points, and nothing follows from them.
"""
from dataclasses import dataclass

import numpy as np

from multitrackpy import naming, plugins
from multitrackpy.naming import CAMERA_SYSTEM, TRACKING_LEDS

CUSTOM = 'custom'


@dataclass(frozen=True)
class Option:
    """A number that the rule of a kind needs. It is chosen by name, or CUSTOM and given: (name, number)."""
    label: str
    choices: dict  # name -> number. The first one is the default
    keys: tuple  # of the name and of the number, in the rule in the transformation file
    limits: tuple  # lowest and highest number that can be given
    unit: str = ''
    tip: str = ''

    def value(self, name=None, number=None):
        """(name, number), completed and checked. Raises ValueError if they cannot be used."""
        name = next(iter(self.choices)) if name is None else name
        if name == CUSTOM:
            if number is None or not np.isfinite(number):
                raise ValueError(f"{self.label}: '{CUSTOM}' needs a number")
        elif name not in self.choices:
            raise ValueError(f"{self.label} is one of {', '.join(self.choices)}, {CUSTOM}; not {name!r}")
        elif number is not None and float(number) != self.choices[name]:
            raise ValueError(f"{self.label} '{name}' is {self.choices[name]}{self.unit}; use '{CUSTOM}' for {number}")
        return name, float(number if name == CUSTOM else self.choices[name])

    def to_rule(self, value):
        return dict(zip(self.keys, value))

    def from_rule(self, rule):
        """The value that is in a rule, None if there is none."""
        return tuple(rule[key] for key in self.keys) if all(key in rule for key in self.keys) else None


class Kind:
    name = None  # that of its file
    TEXT = None  # for the user, default: the name
    PROPOSED = None  # name for a new object, default: the name of the kind
    POINTS = ()  # names of the points that every object of this kind has
    LIVES_IN = None  # CAMERA_SYSTEM or TRACKING_LEDS, if the objects have to be fixed there. None: anywhere, also dynamic
    DEFINES = None  # name of the coordinate system that follows from such an object, see system(). Needs LIVES_IN
    AXES = None  # what x, y and z of it are, by their initials: 'enu' (east, north, up), 'flu' (forward, left, up)
    OPTION = None  # an Option for that

    def __init_subclass__(cls):
        if cls.LIVES_IN not in (None, CAMERA_SYSTEM, TRACKING_LEDS):
            raise ValueError(f"LIVES_IN is {CAMERA_SYSTEM} or {TRACKING_LEDS}, not {cls.LIVES_IN!r}")
        if cls.DEFINES is not None:
            if cls.LIVES_IN is None or cls.DEFINES in (CAMERA_SYSTEM, TRACKING_LEDS):
                raise ValueError(f"DEFINES needs LIVES_IN, and a name that is not {CAMERA_SYSTEM} or {TRACKING_LEDS}")
            naming.transformation_file('x', cls.LIVES_IN, cls.DEFINES)  # checks the name

    def system(self, names, points, rig, number):
        """The coordinate system DEFINES. names: of the points. rig: cameras.CameraRig. number: of the OPTION.

        Returns (frames.Frame from LIVES_IN into it, rule, quality); the last two are dicts that are written into the file of
        the transformation: how it was made, and how good it is. Raises ValueError with the reason if it is not defined (yet).

        The rule is for programs, so it has keywords instead of sentences: `method`, `origin`, for every axis where it comes
        from, and `steps`, the keys of the rule that set or turn the axes, in this order. An axis is `[a, b]` (from point a to
        point b), `orthogonal` (by the right-hand rule from the other two) or the name of another direction. It is made
        perpendicular to those of the steps before. The keys of the OPTION are added.
        """
        raise NotImplementedError

    def warning(self, points, rig):
        """Text for the user if the coordinate system is defined, but probably not as it was meant; else ''."""
        return ''

    def polygon(self, points):
        """Corners (k, 3) of a flat area to draw, None if there is none."""

    def describe(self, points, unit):
        """Text for the user about an object. points: None for dynamic objects. unit: of the calibration, or ''."""
        return ''

    def info(self, points):
        """Further entries for the file of a fixed object."""
        return {}


def available():
    """The kinds of all files: name -> Kind."""
    found, start = {}, {}
    for name, kind in plugins.objects(__name__, Kind).items():
        if kind.DEFINES is not None and start.setdefault(kind.DEFINES, kind.LIVES_IN) != kind.LIVES_IN:
            plugins.report(f"Kind {name}", ValueError(f"{kind.DEFINES} follows from {start[kind.DEFINES]} already"))
        else:
            found[name] = kind
    return found


_UNKNOWN = Kind()


def of(name):
    """The Kind of that name. One that is not known has just points."""
    return available().get(name, _UNKNOWN)


def sources():
    """The coordinate systems that kinds define, with the one that each is made from."""
    return {kind.DEFINES: kind.LIVES_IN for kind in available().values() if kind.DEFINES is not None}


def systems():
    """All coordinate systems: each of the two that tracking knows, followed by those that are made from it."""
    made = sources()
    return [system for base in (CAMERA_SYSTEM, TRACKING_LEDS)
            for system in (base, *(name for name, source in made.items() if source == base))]
