"""Tracking methods: different ways to get from a recording and an object model to poses. Every file in this folder is one
method (see multitrackpy/plugins.py), for example still.py:

    import numpy as np
    from multitrackpy import options
    from multitrackpy.methods import TrackingMethod
    from multitrackpy.results import STATUS_OK, TrackingResult

    def get_default_still_opts():
        return {'height': 0.0}  # z of the LEDs (calibration units)

    class StillMethod(TrackingMethod):
        description = "For LEDs that do not move: the same pose for all frames"
        option_groups = {'still_opts': options.Group('options for still LEDs', 'still_', get_default_still_opts)}

        def track(self, recording, model, fridxs, opts=None, n_cpu=1, progress=True, meta=None, init=None):
            o = options.merge(get_default_still_opts(), (opts or {}).get('still_opts'), name='options for still LEDs')
            n = len(fridxs)
            return TrackingResult(
                fridx=fridxs, R=np.tile(np.eye(3), (n, 1, 1)), t=np.tile([0, 0, o['height']], (n, 1)),
                status=np.full(n, STATUS_OK, dtype=np.int8), flags=np.zeros(n, dtype=np.uint8), quality={}, match=None,
                n_cams=np.full(n, recording.rig.n_cams), model=model, meta={'still_opts': o, **(meta or {})})

It can then be chosen with pipeline.run(method='still', still_opts={'height': 1.5}), or on the command line with --method
still --still_height 1.5. Columns that its quality brings along are described with results.describe_quality_column().
"""
from dataclasses import dataclass
from pathlib import Path

from multitrackpy import options, plugins
from multitrackpy.cameras import CameraRig
from multitrackpy.timing import FrameMap


@dataclass
class Recording:
    """Everything about a recording that a tracking method may use."""
    videos: list  # one file per camera
    n_frames: list  # number of frames of each video
    rig: CameraRig
    framemap: FrameMap  # which camera frames belong to a frame index
    source: object = None  # observations.ObservationSource: blobs per frame index. None if nothing was detected
    cache_dir: Path = None  # where a method may keep files that are expensive to compute (None: nowhere)
    name: str = 'multitrackpy'  # prefix for the names of such files


class TrackingMethod:
    """Finds the poses of an object model in the frames of a recording."""
    name = None  # as given to pipeline.run(method=...), and kept in the results (default: that of the file)
    description = ''
    uses_blobs = True  # False: the method works on the videos itself; frames are then not detected for tracking
    option_groups = {}  # its option arguments of pipeline.run (e.g. 'pose_opts') -> options.Group

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if not all(isinstance(group, options.Group) for group in cls.option_groups.values()):
            raise TypeError(f"option_groups of {cls.__name__} have to be options.Group")

    def track(self, recording, model, fridxs, opts=None, n_cpu=1, progress=True, meta=None, init=None):
        """Returns a results.TrackingResult for the frame indices fridxs (increasing).

        opts: {name of option group: changes to its defaults (or None)}; groups of other methods may be in there.
        meta: goes into the meta data of the result, next to what the method adds.
        init: results.KnownPoses with poses that are known beforehand, or None.
        """
        raise NotImplementedError

    def summary(self, result):
        """Lines of text about a result, in addition to TrackingResult.summary()."""
        return []


def available():
    """The methods of all files: name -> TrackingMethod."""
    return plugins.objects(__name__, TrackingMethod)


def get(name):
    """The tracking method of that name (or the method itself, if one is given)."""
    if isinstance(name, TrackingMethod):
        return name
    if name not in available():
        raise ValueError(f"Unknown method {name}. Known: {', '.join(available())}")
    return available()[name]
