"""What the cameras saw at a frame index: the link between detection and everything that works with poses.

Detection produces blobs per camera video frame, in the pixels of that video. Model building and pose estimation
need, per common frame index (fridx), the blobs of all cameras as undistorted virtual pixels (see cameras.py). The
ObservationSource does this conversion, and is the only place that knows about all three of detections, camera rig
and frame map:

 * lens distortion and sensor offset are removed once for all blobs (this takes minutes for a long recording),
 * the camera frame of each fridx is looked up, or blobs are interpolated between two camera frames,
 * of a blob, only position, area and the number of blobs in its connected bright region are passed on.

Using another detector therefore only needs something that offers what is read here from detection.Detections:
n_cams, n_frames, status (per camera, FRAME_OK for usable frames), opts and packed(i_cam).
"""
from typing import NamedTuple

import numpy as np

from multitrackpy import detection, parallel
from multitrackpy.pose import FrameObservations
from multitrackpy.progress import Progress


class CameraBlobs(NamedTuple):
    """Blobs of one camera at one frame index."""
    uv: np.ndarray  # (n, 2) undistorted virtual pixels
    area: np.ndarray  # (n,) number of pixels
    n_in_component: np.ndarray  # (n,) number of blobs in the connected bright region of the blob (1: on its own)

    @property
    def radius(self):
        return np.sqrt(self.area / np.pi)

    def __len__(self):
        return len(self.uv)


def _pixels_to_virtual(args):
    rig, i_cam, xy = args
    return rig.pixels_to_virtual(i_cam, xy)


class ObservationSource:
    def __init__(self, detections, rig, framemap, n_cpu=1, progress=False, max_shift=12.0):
        """max_shift: blobs of two consecutive camera frames that are further apart than this are not interpolated
        (virtual pixels)."""
        if detections.n_cams != rig.n_cams or framemap.n_cams != rig.n_cams:
            raise ValueError(f"Detections, calibration and frame map are for {detections.n_cams}, {rig.n_cams} and "
                             f"{framemap.n_cams} cameras")
        self.rig, self.framemap, self.max_shift = rig, framemap, max_shift
        self.n_cams = rig.n_cams
        self.n_frames = [int(n) for n in detections.n_frames]  # of each camera video
        self.detection_opts = getattr(detections, 'opts', None)
        self._usable = [np.asarray(s) == detection.FRAME_OK for s in detections.status]
        packed = [detections.packed(i_cam) for i_cam in range(self.n_cams)]
        self._start = [start for _, start in packed]
        self._area = [blobs[:, detection.AREA] for blobs, _ in packed]
        self._n_in_component = [blobs[:, detection.N_COMP] for blobs, _ in packed]

        chunk = 100000
        tasks = [(rig, i_cam, blobs[i:i + chunk, (detection.X, detection.Y)].astype(float))
                 for i_cam, (blobs, _) in enumerate(packed) for i in range(0, len(blobs), chunk)]
        parts = [[] for _ in range(self.n_cams)]
        with Progress(sum(len(t[2]) for t in tasks), "Undistorting LED positions", progress, unit='blobs') as bar:
            for (_, i_cam, xy), uv in zip(tasks, parallel.imap(_pixels_to_virtual, tasks, n_cpu)):
                parts[i_cam].append(uv)
                bar.update(len(xy))
        self._uv = [np.concatenate(p) if p else np.zeros((0, 2)) for p in parts]

    def camera_frame(self, i_cam, frame):
        """Blobs of camera i_cam at frame `frame` of its video. None if that frame is not usable (not processed,
        overexposed, read error, out of range)."""
        if frame < 0 or frame >= self.n_frames[i_cam] or not self._usable[i_cam][frame]:
            return None
        sl = slice(self._start[i_cam][frame], self._start[i_cam][frame + 1])
        return CameraBlobs(self._uv[i_cam][sl], self._area[i_cam][sl], self._n_in_component[i_cam][sl])

    def blobs(self, fridx):
        """Blobs of all cameras for one fridx: a list with a CameraBlobs per camera, None for an unusable camera."""
        fm = self.framemap
        out = []
        for i_cam in range(self.n_cams):
            f0, frac = int(fm.frame0[fridx, i_cam]), float(fm.frac[fridx, i_cam])
            if f0 < 0:
                out.append(None)
            elif frac == 0:
                out.append(self.camera_frame(i_cam, f0))
            elif not fm.interpolate:
                out.append(self.camera_frame(i_cam, f0 + 1 if frac >= 0.5 else f0))
            else:
                out.append(interpolate_blobs(self.camera_frame(i_cam, f0), self.camera_frame(i_cam, f0 + 1), frac,
                                             self.max_shift))
        return out

    def observations(self, fridx):
        """The blobs of a fridx as the pose solver takes them (pose.FrameObservations)."""
        blobs = self.blobs(fridx)
        return FrameObservations(self.rig, [None if b is None else b.uv for b in blobs],
                                 [None if b is None else b.radius for b in blobs])

    def usable_fridxs(self, min_cams=2):
        """Frame indices for which at least min_cams cameras have a usable frame."""
        fm = self.framemap
        n_ok = np.zeros(fm.n_frames, dtype=int)
        for i_cam in range(self.n_cams):
            f0 = fm.frame0[:, i_cam]
            ok = f0 >= 0
            ok[ok] = self._usable[i_cam][f0[ok]]
            n_ok += ok
        return np.flatnonzero(n_ok >= min_cams)


def interpolate_blobs(a, b, frac, max_shift):
    """Blobs at the fraction `frac` between two consecutive frames of a camera. a, b: CameraBlobs or None.

    Blobs that are each other's nearest neighbor in the two frames are interpolated in position; all others are
    taken from the nearer frame. Without a usable nearer frame there are no blobs (no extrapolation).
    """
    near = a if frac < 0.5 else b
    if a is None or b is None or len(a) == 0 or len(b) == 0:
        return near
    d = np.linalg.norm(a.uv[:, None, :] - b.uv[None, :, :], axis=-1)
    ia = np.arange(len(a))
    ib = d.argmin(axis=1)
    mutual = (d.argmin(axis=0)[ib] == ia) & (d[ia, ib] < max_shift)
    ia, ib = ia[mutual], ib[mutual]
    matched = ia if frac < 0.5 else ib
    rest = np.setdiff1d(np.arange(len(near)), matched)
    uv = (1 - frac) * a.uv[ia] + frac * b.uv[ib]
    return CameraBlobs(np.concatenate((uv, near.uv[rest])),
                       np.concatenate((near.area[matched], near.area[rest])),
                       np.concatenate((near.n_in_component[matched], near.n_in_component[rest])))
