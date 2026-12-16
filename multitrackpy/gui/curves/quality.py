"""The quality measures of the poses, as far as the tracking method of the result has them."""
from functools import partial

import numpy as np

from multitrackpy import results
from multitrackpy.gui.curves import Curve


def curves(session):
    names = [name for name, values in session.result.quality.items() if np.any(np.isfinite(values))]
    for name in names:
        column = results.QUALITY_COLUMNS.get(name, results.QualityColumn(3, ''))
        yield Curve(name, partial(quality, name), group='Quality', tip=column.description, start=name == names[0],
                    worst='high' if column.high_is_bad else 'low')


def quality(name, session, base):
    return session.result.quality.get(name)
