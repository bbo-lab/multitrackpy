"""Method 'new': poses from the blobs of all cameras (pose.py), ambiguous frames decided by neighbors (tracker.py)."""
from multitrackpy import pose, tracker
from multitrackpy.methods import TrackingMethod

ORDER = 10


class BlobMethod(TrackingMethod):
    name = 'new'
    description = "Fit of the projected model to the detected blobs of all cameras"
    uses_blobs = True
    option_groups = {'pose_opts': pose.OPTIONS, 'tracking_opts': tracker.OPTIONS}

    def track(self, recording, model, fridxs, opts=None, n_cpu=1, progress=True, meta=None, init=None):
        opts = opts or {}
        return tracker.track(recording.source, model, fridxs, opts.get('pose_opts'), opts.get('tracking_opts'),
                             n_cpu=n_cpu, progress=progress, meta=meta, init=init)
