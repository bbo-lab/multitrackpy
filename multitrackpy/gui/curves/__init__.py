"""What the timeline can plot. Every file in this folder adds curves (see multitrackpy/plugins.py), for example speed.py:

    import numpy as np
    from multitrackpy.gui.curves import Curve

    def curves(session):
        yield Curve('speed', speed, group='Head', text='{:.1f} cm/frame', worst='high')

    def speed(session, base):
        return np.append(np.nan, np.linalg.norm(np.diff(session.result.t, axis=0), axis=1))

curves(session) is asked once for each result that is opened, and can leave out what this result does not have. The
function with the values is called again after every change of poses, objects or coordinate system.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np

from multitrackpy import plugins


@dataclass(frozen=True)
class Curve:
    name: str  # unique; in the menu, in the plot, and to remember what was shown
    values: Callable  # values(session, base): one per frame of session.result (NaN: none), or None if there are none.
    # base: name of the coordinate system that is chosen in the 3d view
    group: str = 'Other'  # heading in the menu; files can share one
    plot: str = None  # curves with the same name here are drawn into one plot (default: one of its own)
    text: str = '{:.4g}'  # format of the value at the current frame, with unit
    color: tuple = None  # (red, green, blue), default: grey
    tip: str = ''
    start: bool = False  # shown if the user has not chosen anything yet
    worst: str = None  # if there are more frames than can be drawn, show the 'high'est or 'low'est value of neighbors
    # (default: some of the frames)
    period: float = None  # of values that start again, such as angles: no line from one end to the other
    zero_line: bool = False
    note: Callable = None  # note(session, base): text after the values

    def __post_init__(self):
        self.text.format(0.0)  # what cannot be used fails here, and not while the timeline is drawn
        if self.worst not in (None, 'high', 'low'):
            raise ValueError(f"worst is 'high', 'low' or None, not {self.worst!r}")

    def calculate(self, session, base):
        """The values (n,), NaN where there are none."""
        n = len(session.result.fridx)

        def values():
            found = self.values(session, base)
            return np.full(n, np.nan) if found is None else np.array(found, dtype=float).reshape(n)

        return plugins.call(f"Curve {self.name}", values, default=np.full(n, np.nan))

    def describe(self, session, base):
        return '' if self.note is None else plugins.call(f"Curve {self.name}", self.note, session, base, default='')


def available(session):
    """The curves of all files for a result: name -> Curve."""
    found = {}
    for module in plugins.modules(__name__):
        for curve in plugins.call(module.__name__, lambda: list(module.curves(session)), default=[]):
            if curve.name in found:
                plugins.report(f"Curve {curve.name} in {module.__name__}", ValueError("there is another one of this name"))
            else:
                found[curve.name] = curve
    return found
