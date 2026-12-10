"""Tracking methods: different ways to get from a recording and an object model to poses (see base.py)."""
from multitrackpy.methods.base import Recording, TrackingMethod
from multitrackpy.methods.blobs import BlobMethod
from multitrackpy.methods.legacy import LegacyMethod

__all__ = ['METHODS', 'Recording', 'TrackingMethod', 'get']

METHODS ={method.name: method for method in (BlobMethod(), LegacyMethod())}


def get(name):
    """The tracking method of that name (or the method itself, if one is given)."""
    if isinstance(name, TrackingMethod):
        return name
    if name not in METHODS:
        raise ValueError(f"Unknown method {name}. Known: {', '.join(METHODS)}")
    return METHODS[name]
