"""When the frames of a recording are, and which frames of the camera videos belong to them.

Everything is based on times: every camera has a list with the time of each video frame, and the time base lists the times
that poses are computed for. The frame index of a recording ("fridx", 0-based) is the position in the time base. Each camera
contributes the frame closest in time. As work is done on LED coordinates, these can also be interpolated between the two
neighboring camera frames (subframe interpolation), which removes the timing jitter between cameras.

The times come from files, for cameras that have gaps or are not synchronized, and are used in whole microseconds. If the
files do not share their zero, each camera has an offset that is added to its times. The time base is that of a file of its
own, or the times of the first camera (with its offset).

Without files, the cameras are synchronized, and times are generated here, counted in frames. Cameras can have started at
different times: a camera that started `offset` frames late has its frame i at the time i + offset. The time base covers all
cameras. It starts at 0, or at the smallest offset if that is negative.
"""
from pathlib import Path

import numpy as np

US, FRAMES = 'us', 'frames'  # units of times here (bbo.units)


def find_frames(frames, wanted):
    """Positions (k,) of the frame indices `wanted` (one or several) in `frames` (increasing), -1 for those that are not
    in there."""
    frames, wanted = np.asarray(frames), np.atleast_1d(np.asarray(wanted))
    if len(frames) == 0:
        return np.full(len(wanted), -1)
    pos = np.minimum(np.searchsorted(frames, wanted), len(frames) - 1)
    return np.where(frames[pos] == wanted, pos, -1)


def load_times(filename, unit=None):
    """Loads a list of frame times: (times, their unit). They are in whole microseconds (US), or as in the file, with None,
    if their unit is not known.

    The file is .npy or text, with one time per line (or comma separated), or a table with a column that is named after its
    unit, like t_us or time_s. unit: of the numbers in files that do not name it. Lines that start with # are comments."""
    filename, named = Path(filename), None
    if filename.suffix == '.npy':
        times = np.load(filename)
    else:
        with open(filename, 'r') as f:
            lines = [line for line in f.read().splitlines() if line.strip() and not line.startswith('#')]
        if lines and any(c.isalpha() for c in lines[0].replace('e', '').replace('E', '')):
            times, named = _time_column(filename, lines)
        else:
            times = ' '.join(lines).replace(',', ' ').replace(';', ' ').split()
    times = np.asarray(times)
    times = (times if times.dtype.kind in 'iu' else times.astype(float)).ravel()
    if None not in (unit, named) and unit != named:
        raise ValueError(f"{filename}: the times are in {named}, not in {unit}")
    unit = named or unit
    if unit is not None:
        from bbo import units  # only needed here: newer than what else is used of bbo
        times, unit = units.to_us(times, unit), US
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError(f"{filename}: frame times have to be strictly increasing")
    return times, unit


def _time_column(filename, lines):
    """(values, unit) of the column of a table that holds the times: t_UNIT or time_UNIT."""
    separator = next((s for s in '\t;,' if s in lines[0]), None)
    names = [name.strip().strip('"') for name in lines[0].split(separator)]
    found = [(i, name.rpartition('_')) for i, name in enumerate(names) if name.rpartition('_')[0] in ('t', 'time')]
    if len(found) != 1:
        raise ValueError(f"{filename}: needs one column with times that is named after its unit, like t_us, it has "
                         f"{', '.join(names)}")
    (i, (_, _, unit)), = found
    return [float(line.split(separator)[i]) for line in lines[1:]], unit


def generated_start(offsets=None):
    """The generated time of fridx 0: that of the first frame of any camera, at the latest 0."""
    return 0 if offsets is None else int(min(0, *offsets))


def generate_times(n_frames, offsets=None, start=None):
    """(times of each camera, time base) of synchronized cameras, see module documentation. start: time of fridx 0."""
    offsets = np.zeros(len(n_frames), dtype=np.int64) if offsets is None else np.asarray(offsets, dtype=np.int64)
    if len(offsets) != len(n_frames):
        raise ValueError(f"Got {len(offsets)} offsets for {len(n_frames)} cameras")
    times = [np.arange(int(n)) + int(offset) for n, offset in zip(n_frames, offsets)]
    stop = max((int(t[-1]) + 1 for t in times if len(t)), default=0)
    return times, np.arange(generated_start(offsets) if start is None else start, stop)


def make_framemap(n_frames, frame_offsets=None, time_files=None, time_base_file=None, interpolate=True, start=None,
                  time_unit=None, time_offsets_us=None):
    """The FrameMap for videos with n_frames frames each: from files with frame times, or with generated times, for
    synchronized cameras (see module documentation). Paths may contain bbo.path_management placeholders.

    n_frames: with files, None if it is not known (it is only compared to them). frame_offsets: per camera, without files.
    start: see generate_times. time_unit: of files that do not name it, see load_times. time_offsets_us: per camera, added
    to the times of its file. The time base is not moved by them if it has a file."""
    from multitrackpy.paths import decode_path
    if time_files is None:
        if time_offsets_us is not None:
            raise ValueError("Time offsets need files with frame times. Synchronized cameras have frame offsets")
        return FrameMap.from_offsets(n_frames, frame_offsets, start, interpolate)
    if frame_offsets is not None:
        raise ValueError("Frame offsets are for synchronized cameras without time files. Give time offsets with time files")
    for what, values in (('time files', time_files), ('time offsets', time_offsets_us)):
        if None not in (n_frames, values) and len(values) != len(n_frames):
            raise ValueError(f"Got {len(values)} {what} for {len(n_frames)} videos")
    files = list(time_files) + ([] if time_base_file is None else [time_base_file])
    loaded = [load_times(decode_path(f), time_unit) for f in files]
    times, units = [t for t, _ in loaded], {unit for _, unit in loaded}
    if len(units) > 1 or (None in units and time_offsets_us is not None):
        raise ValueError("There are time files that do not name their unit: it has to be given")
    time_base = None if time_base_file is None else times.pop()
    if time_offsets_us is not None:
        times = [t + int(offset) for t, offset in zip(times, time_offsets_us, strict=True)]
    return FrameMap.from_times(times, n_frames, time_base, interpolate=interpolate, unit=units.pop())


def elapsed_frames(times, fridx=None):
    """When frames are, counted in frames (n,) int: as fridx, but where more time has passed than usual (a gap of all
    cameras), the frames that are missing there are counted, too. For everything that depends on how far the animal can have
    moved from one frame to another. fridx: frame indices of the times (default: 0, 1, 2, ...)."""
    times = np.asarray(times, dtype=float)
    fridx = np.arange(len(times)) if fridx is None else np.asarray(fridx, dtype=np.int64)
    steps, passed = np.diff(fridx), np.diff(times)
    if len(times) < 2 or not np.all(steps > 0) or not np.all(passed > 0):  # one frame, or times that are not known
        return fridx.copy()
    usual = np.sort(passed / steps)[(len(steps) - 1) // 2]  # the median, the lower one of two
    return fridx[0] + np.concatenate(([0], np.cumsum(np.maximum(steps, np.rint(passed / usual).astype(np.int64)))))


class FrameMap:
    """For each fridx and camera: the camera frame before it, and the fraction towards the next camera frame.

    times (n,): the time base. time_unit: US or FRAMES, None if it is not known.
    elapsed (n,) int: when the frames are, counted in frames, see elapsed_frames().
    frame0 (n, n_cams) int: camera frame at or before fridx, -1 if the camera has no frame for this fridx.
    frac (n, n_cams) float in [0, 1): position between frame0 and frame0 + 1.
    """

    def __init__(self, times, frame0, frac=None, interpolate=False, unit=None):
        self.times, self.time_unit = np.asarray(times, dtype=float), unit
        self.elapsed = elapsed_frames(self.times)
        self.frame0 = np.asarray(frame0, dtype=np.int64)
        self.frac = np.zeros(self.frame0.shape) if frac is None else np.asarray(frac, dtype=float)
        self.interpolate = bool(interpolate)
        self.n_frames, self.n_cams = self.frame0.shape

    def has_videos(self):
        """Whether any camera has a frame for any fridx, see without_videos()."""
        return bool(np.any(self.frame0 >= 0))

    @staticmethod
    def synchronized(n_frames):
        return FrameMap.from_offsets(n_frames)

    @staticmethod
    def from_offsets(n_frames, offsets=None, start=None, interpolate=True):
        times, time_base = generate_times(n_frames, offsets, start)
        return FrameMap.from_times(times, time_base=time_base, interpolate=interpolate, unit=FRAMES)

    @staticmethod
    def without_videos(times, n_cams, unit=None):
        """If it is not known which camera frames belong to the times: there are none."""
        return FrameMap(times, np.full((len(times), n_cams), -1), unit=unit)

    @staticmethod
    def from_times(times, n_frames=None, time_base=None, interpolate=True, max_gap_factor=1.5, unit=None):
        """times: per camera, the times of its video frames. time_base: times of fridx (default: times[0]). unit: of both.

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
            if len(t) < 2:  # no frame distance of its own
                if len(t):
                    dt = np.median(np.diff(time_base)) if len(time_base) > 1 else 1.0
                    frame0[np.abs(time_base - t[0]) < 0.5 * dt, i_cam] = 0
                continue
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
        return FrameMap(time_base, frame0, frac, interpolate, unit)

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
