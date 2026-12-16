"""Position of the head: of the point between the eyes, or of the one where the struts of the LEDs meet as long as anat is
not defined."""
from functools import partial

import numpy as np

from multitrackpy.gui.curves import Curve
from multitrackpy.gui.curves._head import head
from multitrackpy.naming import ANAT

COLORS = (235, 70, 70), (60, 170, 60), (80, 130, 250)


def curves(session):
    unit = session.result.model.unit or ''
    for axis, name in enumerate('xyz'):
        yield Curve(name, partial(values, axis), group='Head', plot='position', text=f'{{:.2f}} {unit}'.rstrip(),
                    color=COLORS[axis], note=note, tip="Position of the point between the eyes; without anatomy, of the "
                                                       "point where the struts of the LEDs meet")


def point(session, name):
    """(what it is, its position in the coordinate system of this name)"""
    if name == ANAT:
        return "between the eyes", np.zeros(3)  # the origin of anat
    hub = session.result.model.hub()
    return ("origin of tracking_leds", np.zeros(3)) if hub is None else ("where the struts meet", hub)


def values(axis, session, base):
    name, tr = head(session, base)
    return None if tr is None else tr.R[:, axis] @ point(session, name)[1] + tr.t[:, axis]


def note(session, base):
    name, tr = head(session, base)
    return f"{point(session, name)[0]}, in {base}" if tr is not None else f"{name} does not move in {base}"
