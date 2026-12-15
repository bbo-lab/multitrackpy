"""The open result: its files, and what the views show of it. No Qt in here."""
import logging
from pathlib import Path

import numpy as np

from multitrackpy import detection, markedobjects, naming, provenance, results, timing, transformations
from multitrackpy.cameras import CameraRig
from multitrackpy.naming import ANAT, CAMERA_SYSTEM, TRACKING_LEDS, WORLD
from multitrackpy.paths import decode_path
from multitrackpy.scene import Scene

logger = logging.getLogger(__name__)


class Session:
    """Everything that belongs to a result with a given prefix. Attributes:

    tracking_file, prefix   main file of the result, and its prefix (with folder)
    result                  results.TrackingResult
    rig                     cameras.CameraRig
    videos                  one path per camera (the files need not exist: see video_found)
    detections              detection.Detections, None if the file is not found
    framemap                timing.FrameMap: which frame of each video belongs to a frame index
    objects                 name -> markedobjects.MarkedObject (solved), without the LEDs
    scene                   scene.Scene with the LEDs, the objects and the transformations
    notes                   what was not found, for the user
    """

    def __init__(self, tracking_file):
        file = decode_path(tracking_file)
        self.prefix = naming.prefix_of(file)
        self.tracking_file = naming.tracking_file(self.prefix)
        if not self.tracking_file.is_file():
            raise FileNotFoundError(f"{self.tracking_file} not found: {file} does not belong to a tracking result")
        self.notes = []
        folder = self.tracking_file.parent
        self.result = results.TrackingResult.load(self.tracking_file)
        meta, header = self.result.meta, self.result.header or {}

        calibration = provenance.find(self.tracking_file, meta['calibration'], meta.get('calibration_sha256'))
        offsets = meta.get('sensor_offsets')
        self.rig = CameraRig.load(calibration, None if offsets is None else np.asarray(offsets, dtype=float))
        self.videos = [decode_path(v, folder) for v in meta.get('videos') or []]
        self.video_found = [v.is_file() for v in self.videos]
        if not all(self.video_found):
            self.notes.append("Videos not found: " + ", ".join(str(v) for v, f in zip(self.videos, self.video_found)
                                                                if not f))

        self.detections = None
        if meta.get('detections'):
            try:
                self.detections = detection.Detections.load(
                    provenance.find(self.tracking_file, meta['detections'], header.get('dep-hash_detections')))
            except (FileNotFoundError, OSError) as e:
                self.notes.append(f"Detections not found, no blobs are shown ({e})")

        self.framemap = self._framemap(meta, folder)
        self.objects = {}
        for file in sorted(folder.glob(f"{self.prefix.name}_object_*.yml")):
            if naming.prefix_of(file) != self.prefix or naming.object_name(file) == naming.LEDS:
                continue
            try:
                obj = markedobjects.MarkedObject.load(file)
                obj.solve(self.rig, self.result)
                self.objects[obj.name] = obj
            except Exception as e:  # a broken object file should not keep the result from opening
                self.notes.append(f"{file.name} could not be read: {e}")
        fixed = []
        for source, target in ((CAMERA_SYSTEM, WORLD), (TRACKING_LEDS, ANAT)):
            file = naming.transformation_file(self.prefix, source, target)
            if file.is_file():
                try:
                    fixed.append(transformations.read(file))
                except Exception as e:
                    self.notes.append(f"{file.name} could not be read: {e}")
        self.image_sizes = None  # (n_cams, 2) width, height: known once the videos were opened (set_image_size)
        self.scene = Scene(self.rig, self.result, list(self.objects.values()), fixed)

    def _framemap(self, meta, folder):
        last = int(self.result.fridx.max()) + 1 if len(self.result.fridx) else 1
        if self.detections is not None:
            n_frames = self.detections.n_frames
        else:  # without detections the number of frames of the videos is not known without opening them
            n_frames = [last + max(0, int(o)) for o in (meta.get('frame_offsets') or [0] * self.rig.n_cams)]
        try:
            time_files = [decode_path(f, folder) for f in meta['time_files']] if meta.get('time_files') else None
            base = decode_path(meta['time_base_file'], folder) if meta.get('time_base_file') else None
            return timing.make_framemap(n_frames, meta.get('frame_offsets') if time_files is None else None,
                                        time_files, base, meta.get('interpolate', True))
        except (OSError, ValueError) as e:
            self.notes.append(f"Frame times not usable, cameras are taken as synchronized ({e})")
            return timing.FrameMap.synchronized(n_frames)

    # -----------------------------------------------------------------------------------------------------------------
    @property
    def n_cams(self):
        return self.rig.n_cams

    def frame_range(self):
        """(first, last) frame index that can be shown."""
        first, last = self.scene.frame_range()
        return 0, max(last, self.framemap.n_frames - 1)

    def index(self, fridx):
        """Position of a frame in the result, None if the result does not have it."""
        frames = self.result.fridx
        pos = int(np.searchsorted(frames, fridx))
        return pos if pos < len(frames) and frames[pos] == fridx else None

    def camera_frame(self, fridx, i_cam):
        """The frame of the video of camera i_cam that belongs to a frame index, -1 if it has none."""
        if fridx < 0 or fridx >= self.framemap.n_frames:
            return -1
        return int(self.framemap.nearest_frame(fridx, i_cam))

    def blobs(self, fridx, i_cam):
        """Detected blobs (n, 2) in pixels of the video; None if there are no detections for this frame."""
        frame = self.camera_frame(fridx, i_cam)
        if self.detections is None or frame < 0:
            return None
        blobs = self.detections.get(i_cam, frame)
        return None if blobs is None else np.asarray(blobs)[:, :2]

    def set_image_size(self, i_cam, width, height):
        if self.image_sizes is None:
            self.image_sizes = np.full((self.n_cams, 2), np.nan)
        if not np.array_equal(self.image_sizes[i_cam], (width, height)):
            self.image_sizes[i_cam] = (width, height)
            if np.all(np.isfinite(self.image_sizes)):
                self.scene.image_sizes = self.image_sizes.copy()

    def frame_text(self, fridx):
        """Lines that describe the pose of a frame."""
        i = self.index(fridx)
        if i is None:
            return [f"frame {fridx}", "not tracked"]
        r = self.result
        flags = [name for bit, name in ((results.FLAG_AMBIGUOUS, 'ambiguous'), (results.FLAG_JUMP, 'jump'))
                 if r.flags[i] & bit]
        lines = [f"frame {fridx}", f"status: {results.STATUS_NAMES.get(int(r.status[i]), r.status[i])}",
                 f"flags: {', '.join(flags) or '-'}", f"cameras: {int(r.n_cams[i])}"]
        if r.times is not None:
            lines.insert(1, f"time: {r.times[i]:.4f}")
        for name, values in r.quality.items():
            if np.isfinite(values[i]):
                decimals = results.QUALITY_COLUMNS[name].decimals if name in results.QUALITY_COLUMNS else 3
                lines.append(f"{name}: {values[i]:.{decimals}f}")
        if np.isfinite(r.t[i, 0]):
            lines.append("position: " + ", ".join(f"{v:.3f}" for v in r.t[i]))
        if r.candidates is not None and len(r.candidates):
            k = np.flatnonzero(r.candidates.fridx == fridx)
            if len(k):
                scores = r.candidates.score[k[0]]
                lines.append("candidates: " + ", ".join(f"{s:.1f}" for s in scores[np.isfinite(scores)]))
        return lines

    def problem_frames(self):
        """Frame indices that deserve a look: failed, undecided, or flagged as jump."""
        r = self.result
        bad = (r.status == results.STATUS_FAILED) | (r.status == results.STATUS_AMBIGUOUS) | (
            (r.flags & results.FLAG_JUMP) > 0)
        return np.asarray(r.fridx)[bad]
