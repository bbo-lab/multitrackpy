"""What a tracking method is given, and what it has to provide."""
from dataclasses import dataclass
from pathlib import Path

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
    """Finds the poses of an object model in the frames of a recording.

    To add a method: derive from this class in a module of this package and add an instance to METHODS in
    __init__.py. Nothing else in the package depends on which method is used.
    """
    name = None  # as given to pipeline.run(method=...)
    description = ''
    uses_blobs = True  # False: the method works on the videos itself; frames are then not detected for tracking
    option_groups = {}  # name of an option argument of pipeline.run (e.g. 'pose_opts') -> function giving defaults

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
