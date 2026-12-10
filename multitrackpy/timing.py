"""Mapping between the common frame index of a recording ("fridx", 0-based) and the frames of each camera video.

Three situations are supported:
 * Synchronized cameras (default): frame i of every video belongs to fridx i.
 * Frame offsets: camera c started `offsets[c]` frames late, so its frame i belongs to fridx i + offsets[c].
 * Frame times: every camera has a list of times (one per video frame). fridx then counts the entries of a time base
   (by default the times of the first camera), and each camera contributes the frame closest in time. As work is done
   on LED coordinates, these can also be interpolated between the two neighboring camera frames (subframe
   interpolation), which removes the timing jitter between cameras.
"""
from pathlib import Path

import numpy as np

from multitrackpy import detection


def load_times(filename):
    """Loads a list of frame times from a .npy file or a text file (one time per line, or comma separated)."""
    filename = Path(filename)
    if filename.suffix == '.npy':
        times = np.load(filename)
    else:
        with open(filename, 'r') as f:
            times = np.array(f.read().replace(',', ' ').replace(';', ' ').split(), dtype=float)
    times = np.asarray(times, dtype=float).ravel()
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError(f"{filename}: frame times have to be strictly increasing")
    return times


class FrameMap:
    """For each fridx and camera: the camera frame before it, and the fraction towards the next camera frame.

    frame0 (n, n_cams) int: camera frame at or before fridx, -1 if the camera has no frame for this fridx.
    frac (n, n_cams) float in [0, 1): position between frame0 and frame0 + 1 (always 0 without time lists).
    """

    def __init__(self, frame0, frac=None, times=None, interpolate=False):
        self.frame0 = np.asarray(frame0, dtype=np.int64)
        self.frac = np.zeros(self.frame0.shape) if frac is None else np.asarray(frac, dtype=float)
        self.times = None if times is None else np.asarray(times, dtype=float)
        self.interpolate = bool(interpolate)
        self.n_frames, self.n_cams = self.frame0.shape

    @staticmethod
    def synchronized(n_frames):
        return FrameMap.from_offsets(n_frames, np.zeros(len(n_frames), dtype=int))

    @staticmethod
    def from_offsets(n_frames, offsets):
        n_frames, offsets = np.asarray(n_frames, dtype=np.int64), np.asarray(offsets, dtype=np.int64)
        if len(offsets) != len(n_frames):
            raise ValueError(f"Got {len(offsets)} offsets for {len(n_frames)} cameras")
        n = int(np.max(n_frames + offsets))
        frame0 = np.arange(n)[:, None] - offsets[None, :]
        frame0[(frame0 < 0) | (frame0 >= n_frames[None, :])] = -1
        return FrameMap(frame0)

    @staticmethod
    def from_times(times, n_frames=None, time_base=None, interpolate=True, max_gap_factor=1.5):
        """times: per camera, the times of its video frames. time_base: times of fridx (default: times[0]).

        A camera has no frame for a fridx if the fridx lies in a gap of the camera's times (more than max_gap_factor
        times its usual frame distance), or more than half a frame distance outside its recording.
        """
        times = [np.asarray(t, dtype=float).ravel() for t in times]
        if n_frames is not None:
            for i_cam, (t, n) in enumerate(zip(times, n_frames)):
                if len(t) != n:
                    raise ValueError(f"Camera {i_cam}: {len(t)} frame times for {n} video frames")
        time_base = times[0] if time_base is None else np.asarray(time_base, dtype=float).ravel()
        frame0 = np.full((len(time_base), len(times)), -1, dtype=np.int64)
        frac = np.zeros(frame0.shape)
        for i_cam, t in enumerate(times):
            dt = np.median(np.diff(t))
            i0 = np.clip(np.searchsorted(t, time_base, side='right') - 1, 0, len(t) - 2)
            step = t[i0 + 1] - t[i0]
            f = (time_base - t[i0]) / step
            ok = (f > -0.5 * dt / step) & (f < 1 + 0.5 * dt / step)
            gap = step > max_gap_factor * dt
            # In a gap, only the half frame distance next to either end is usable
            near_start, near_end = (time_base - t[i0]) <= 0.5 * dt, (t[i0 + 1] - time_base) <= 0.5 * dt
            ok &= ~gap | near_start | near_end
            f = np.where(gap, np.where(near_end, 1.0, 0.0), np.clip(f, 0, 1))
            # Represent f == 1 as the next frame
            nxt = f >= 1
            frame0[:, i_cam] = np.where(ok, i0 + nxt, -1)
            frac[:, i_cam] = np.where(ok & ~nxt, f, 0)
        return FrameMap(frame0, frac, times=time_base, interpolate=interpolate)

    def cam_frames(self, fridxs=None):
        """Per camera, all camera frames that are needed for the given fridxs (default: all)."""
        frame0 = self.frame0 if fridxs is None else self.frame0[np.asarray(fridxs, dtype=int)]
        frac = self.frac if fridxs is None else self.frac[np.asarray(fridxs, dtype=int)]
        out = []
        for i_cam in range(self.n_cams):
            f0, fr = frame0[:, i_cam], frac[:, i_cam]
            valid = f0 >= 0
            if self.interpolate:
                need = np.concatenate((f0[valid], f0[valid & (fr > 0)] + 1))
            else:
                need = np.where(fr >= 0.5, f0 + 1, f0)[valid]
            out.append(np.unique(need))
        return out

    def get_blobs(self, detections, fridx, max_shift=12.0):
        """Blobs of all cameras for one fridx: list (per camera) of (blobs, uv), or None for an unusable camera."""
        out = []
        for i_cam in range(self.n_cams):
            f0, frac = int(self.frame0[fridx, i_cam]), float(self.frac[fridx, i_cam])
            if f0 < 0:
                out.append(None)
                continue
            if frac == 0:
                out.append(detections.get(i_cam, f0))
            elif not self.interpolate:
                out.append(detections.get(i_cam, f0 + 1 if frac >= 0.5 else f0))
            else:
                out.append(_interpolate_blobs(detections.get(i_cam, f0), detections.get(i_cam, f0 + 1), frac,
                                              max_shift))
        return out


def _interpolate_blobs(a, b, frac, max_shift):
    """Interpolates blobs between two consecutive frames of a camera. a, b: (blobs, uv) or None."""
    if a is None or b is None:
        near = a if frac < 0.5 else b
        return near  # None if the nearer frame is not usable: no extrapolation
    (blobs_a, uv_a), (blobs_b, uv_b) = a, b
    near_blobs, near_uv = (blobs_a, uv_a) if frac < 0.5 else (blobs_b, uv_b)
    if len(blobs_a) == 0 or len(blobs_b) == 0:
        return near_blobs, near_uv
    d = np.linalg.norm(uv_a[:, None, :] - uv_b[None, :, :], axis=-1)
    ia = np.arange(len(uv_a))
    ib = d.argmin(axis=1)
    mutual = (d.argmin(axis=0)[ib] == ia) & (d[ia, ib] < max_shift)
    ia, ib = ia[mutual], ib[mutual]
    # Matched blobs are interpolated, unmatched ones are kept from the nearer frame
    blobs = np.where(frac < 0.5, blobs_a[ia], blobs_b[ib]).astype(np.float32)
    for col in (detection.X, detection.Y):
        blobs[:, col] = (1 - frac) * blobs_a[ia, col] + frac * blobs_b[ib, col]
    uv = (1 - frac) * uv_a[ia] + frac * uv_b[ib]
    rest = np.setdiff1d(np.arange(len(near_blobs)), ia if frac < 0.5 else ib)
    return np.concatenate((blobs, near_blobs[rest])), np.concatenate((uv, near_uv[rest]))
