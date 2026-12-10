"""Method 'new': poses from the blobs of all cameras (pose.py), ambiguous frames decided by neighbors (tracker.py)."""
from multitrackpy import tracker
from multitrackpy.methods.base import TrackingMethod
from multitrackpy.pose import get_default_pose_opts


class BlobMethod(TrackingMethod):
    name = 'new'
    description = "Fit of the projected model to the detected blobs of all cameras"
    uses_blobs = True
    option_groups = {'pose_opts': get_default_pose_opts, 'tracking_opts': tracker.get_default_tracking_opts}

    def track(self, recording, model, fridxs, opts=None, n_cpu=1, progress=True, meta=None, init=None):
        opts = opts or {}
        return tracker.track(recording.source, model, fridxs, opts.get('pose_opts'), opts.get('tracking_opts'),
                             n_cpu=n_cpu, progress=progress, meta=meta, init=init)
