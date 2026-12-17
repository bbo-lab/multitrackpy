"""What an existing result was made from: the files that it names, where they are on this computer, and what is in them.
The videos are only located, not opened."""
from functools import cached_property

import numpy as np
from bbo import header as bbo_header

from multitrackpy import detection, locations, provenance, timing
from multitrackpy.cameras import CameraRig
from multitrackpy.paths import decode_path


class Sources:
    """Attributes:

    calibration, rig              file, and cameras.CameraRig
    detections_file, detections   file, and detection.Detections. None if the result was made without, or if they are
                                  not found
    videos, video_found           per camera: path, and whether there is a file
    framemap                      timing.FrameMap: which frame of each video belongs to a frame index
    missing                       paths of the files that were not found
    notes                         what could not be used, as texts for the user
    """

    def __init__(self, result, file, moves=(), calibration=None, detections=None, strict=False, need_detections=True):
        """result: results.TrackingResult. file: its main file. moves: where to look for files that are not at their
        recorded place, see locations.py. calibration, detections: files to use instead of those that the result
        names. strict: detections and frame times that cannot be used are an error, not only a note. need_detections:
        with strict, whether this is also so for detections that are not there.

        Raises locations.FilesMissing if the calibration is not found."""
        self._meta, self._header = result.meta, result.header or {}
        self._fridx, self._times, self._time_unit = np.asarray(result.fridx), np.asarray(result.times), result.time_unit
        self._file, self._moves, self._strict, self._need_detections = file, list(moves), strict, need_detections
        self.missing, self.notes = [], []
        self.calibration = self._find_calibration() if calibration is None else decode_path(calibration)
        self.detections_file = self.detections = None
        if detections is not None or self._meta.get('detections'):
            self._load_detections(detections)
        offsets = self._meta.get('sensor_offsets')
        if offsets is None and self.detections is not None:
            offsets = self.detections.sensor_offsets
        self.rig = CameraRig.load(self.calibration, None if offsets is None else np.asarray(offsets, dtype=float))
        if result.model.unit is None:  # older results
            result.model.unit = self.rig.unit

    def _path(self, entry):
        """The recorded path of a file that the result names."""
        return decode_path(entry, self._file.parent)

    def _find(self, entry, sha256):
        """Path of a file that the result names, with the recorded hash if it is not at its recorded place. Raises
        FileNotFoundError."""
        try:
            return provenance.find(self._file, entry, sha256)
        except FileNotFoundError:
            found = locations.moved(self._path(entry), self._moves,
                                    lambda f: not sha256 or bbo_header.calculate_sha256(str(f)) == sha256)
            if found is None:
                raise
            return found

    def _locate(self, entry, size=None):
        """As _find, for files without recorded hash (videos: with the recorded size in bytes). The recorded path if
        there is no file."""
        path = self._path(entry)
        if path.is_file():
            return path
        return locations.moved(path, self._moves, lambda f: size is None or f.stat().st_size == int(size)) or path

    def _time_file(self, entry, name):
        """As _find, with the hash of the header entry `name` (older results have none). The recorded path if there is no
        file."""
        try:
            return self._find(entry, self._header.get(f'dep-hash_{name}'))
        except FileNotFoundError:
            return self._path(entry)

    def _find_calibration(self):
        try:
            return self._find(self._meta['calibration'], self._meta.get('calibration_sha256')
                              or self._header.get('dep-hash_calibration'))
        except FileNotFoundError as e:
            raise locations.FilesMissing([self._path(self._meta['calibration'])], str(e)) from None

    def _load_detections(self, file):
        try:
            file = decode_path(file) if file is not None else self._find(
                self._meta['detections'], self._header.get('dep-hash_detections'))
            self.detections = detection.Detections.load(file)
            self.detections_file = file
        except OSError as e:
            if self._strict and (self._need_detections or not isinstance(e, FileNotFoundError)):
                raise
            if isinstance(e, FileNotFoundError):
                self.missing.append(self._path(self._meta['detections']))
            self.notes.append(f"Detections not found, no blobs are shown ({e})")

    # Looked for when they are needed first: not everything that works with a result needs them
    @cached_property
    def videos(self):
        videos = [self._locate(v, self._header.get(f'dep-size_video{i}'))
                  for i, v in enumerate(self._meta.get('videos') or [])]
        missing = [v for v in videos if not v.is_file()]
        if missing:
            self.missing += missing
            self.notes.append("Videos not found, their views are black: " +", ".join(str(v) for v in missing))
        return videos

    @cached_property
    def video_found(self):
        return [v not in self.missing for v in self.videos]

    @cached_property
    def framemap(self):
        meta = self._meta
        if not meta.get('time_files'):
            return self._generated_framemap()
        try:
            time_files = [self._time_file(f, f'time{i}') for i, f in enumerate(meta['time_files'])]
            base = self._time_file(meta['time_base_file'], 'time_base') if meta.get('time_base_file') else None
            self.missing += [f for f in time_files + ([base] if base else []) if not f.is_file()]
            n_frames = self.detections.n_frames if self._strict and self.detections is not None else None
            return timing.make_framemap(n_frames, None, time_files, base, meta.get('interpolate', True),
                                        time_unit=meta.get('time_unit'), time_offsets_us=meta.get('time_offsets_us'))
        except (OSError, ValueError) as e:
            if self._strict:
                raise
            self.notes.append(f"Frame times not usable: it is not known which frames of the videos belong to the poses, "
                              f"all views are black ({e})")
            times = np.full(int(self._fridx.max()) + 1 if len(self._fridx) else 1, np.nan)  # known for what was tracked
            times[self._fridx] = self._times
            return timing.FrameMap.without_videos(times, self.rig.n_cams, self._time_unit)

    def _generated_framemap(self):
        """The FrameMap of a recording without files with frame times."""
        offsets = [int(o) for o in self._meta.get('frame_offsets') or [0] * self.rig.n_cams]
        # As in the result: up to version 4.0.1, they began at 0 even if cameras had started earlier
        start = int(round(self._times[0] - self._fridx[0])) if len(self._fridx) else timing.generated_start(offsets)
        if self.detections is not None:
            n_frames = self.detections.n_frames
        else:  # the videos are not opened: as many as the result needs
            stop = start + (int(self._fridx.max()) + 1 if len(self._fridx) else 1)
            n_frames = [max(0, stop - o) for o in offsets]
        return timing.make_framemap(n_frames, offsets, start=start)
