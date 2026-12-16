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


def find_frames(frames, wanted):
    """Positions (k,) of the frame indices `wanted` (one or several) in `frames` (increasing), -1 for those that are not
    in there."""
    frames, wanted = np.asarray(frames), np.atleast_1d(np.asarray(wanted))
    if len(frames) == 0:
        return np.full(len(wanted), -1)
    pos = np.minimum(np.searchsorted(frames, wanted), len(frames) - 1)
    return np.where(frames[pos] == wanted, pos, -1)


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


def make_framemap(n_frames, frame_offsets=None, time_files=None, time_base_file=None, interpolate=True):
    """The FrameMap for videos with n_frames frames each: synchronized, with frame offsets, or from files with frame
    times (see module documentation). Paths may contain bbo.path_management placeholders."""
    from multitrackpy.paths import decode_path
    if frame_offsets is not None and time_files is not None:
        raise ValueError("Give either frame offsets or frame time files, not both")
    if time_files is not None:
        if len(time_files) != len(n_frames):
            raise ValueError(f"Got {len(time_files)} time files for {len(n_frames)} videos")
        times = [load_times(decode_path(f)) for f in time_files]
        time_base = None if time_base_file is None else load_times(decode_path(time_base_file))
        return FrameMap.from_times(times, n_frames, time_base, interpolate=interpolate)
    if frame_offsets is not None:
        return FrameMap.from_offsets(n_frames, frame_offsets)
    return FrameMap.synchronized(n_frames)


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

    def nearest_frame(self, fridx, i_cam):
        """The camera frame closest to a fridx, -1 if the camera has none."""
        f0 = int(self.frame0[fridx, i_cam])
        return f0 + 1 if f0 >= 0 and self.frac[fridx, i_cam] >= 0.5 else f0
