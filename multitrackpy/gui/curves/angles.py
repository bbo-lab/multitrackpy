"""Pitch, roll and yaw of the head: of anat, or of tracking_leds as long as anat is not defined."""
from functools import partial

from multitrackpy.geometry import yaw_pitch_roll
from multitrackpy.gui.curves import Curve
from multitrackpy.naming import ANAT, CAMERA_SYSTEM, TRACKING_LEDS

# Name, column of yaw_pitch_roll, colour, tip
ANGLES = (('pitch', 1, (235, 70, 70), "Positive: nose up"), ('roll', 2, (60, 170, 60), "Positive: right side down"),
          ('yaw', 0, (80, 130, 250), "Positive: turned to the left, seen from above"))


def curves(session):
    angles = _Angles()
    for name, column, color, tip in ANGLES:
        yield Curve(name, partial(angles.values, column), group='Head', plot='angles', text='{:.1f}°', color=color,
                    tip=tip, period=360, zero_line=True, note=note)


def head(session, base):
    """(name, transformation into base or None if it does not move there) of the system that the angles are of."""
    scene = session.scene
    name = ANAT if scene.transformation(ANAT, CAMERA_SYSTEM) is not None else TRACKING_LEDS
    tr = scene.transformation(name, base)
    return name, tr if tr is not None and tr.dynamic else None


def note(session, base):
    name, tr = head(session, base)
    return f"{name} in {base}" if tr is not None else f"{name} does not move in {base}"


class _Angles:
    """Keeps the angles of the last transformation: all curves are from it, and it does not change with every click."""

    def __init__(self):
        self._tr, self._angles = None, None

    def values(self, column, session, base):
        tr = head(session, base)[1]
        if tr is None:
            return None
        if tr is not self._tr:
            self._tr, self._angles = tr, yaw_pitch_roll(tr.R)
        return self._angles[:, column]
