"""An open result and the changes to it. The GUI works with it, but it needs no Qt and can be used from scripts, too:

    from multitrackpy.session import Session
    session = Session('run_transformation_tracking_leds_to_camera_system.yml')
    session.marking.set_click('anatomy', 'nose', 40, 0, (812.5, 430.0))
    session.correcting.reject(50)
    session.undo()
    session.save()

The parts are marking.py (objects, xyplane and anat), correcting.py (poses) and retracking.py (other LEDs). They change the
session only; save() writes the files.
"""
import numpy as np

from multitrackpy import corrections as corr, naming, results
from multitrackpy.paths import decode_path
from multitrackpy.scene import Scene
from multitrackpy.session.correcting import Correcting
from multitrackpy.session.history import CORRECTED, RETRACKED, History
from multitrackpy.session.marking import Marking
from multitrackpy.session.retracking import Retracking
from multitrackpy.sources import Sources
from multitrackpy.timing import US

__all__ = ['CORRECTED', 'RETRACKED', 'Session']


class Session:
    """Everything that belongs to a result with a given prefix. Attributes:

    tracking_file, prefix   main file of the result, and its prefix (with folder)
    result                  results.TrackingResult
    sources                 sources.Sources: what it was made from. Of these, directly: rig, videos, video_found,
                            detections, framemap, missing, notes
    scene                   scene.Scene with the LEDs, the objects and the transformations
    marking, correcting, retracking   the parts that change something
    history                 history.History of these changes
    modified                what is not saved yet: names of objects and coordinate systems, CORRECTED, 'leds'
    deleted                 files that the last save() removed
    """

    def __init__(self, tracking_file, moves=()):
        """moves: where to look for files that are not at their recorded place, see locations.py. Raises
        locations.FilesMissing if the calibration is not found."""
        file = decode_path(tracking_file)
        self.prefix = naming.prefix_of(file)
        self.tracking_file = naming.tracking_file(self.prefix)
        if not self.tracking_file.is_file():
            if not file.parent.is_dir():
                raise FileNotFoundError(f"There is no folder {file.parent}. Is its drive connected?")
            if not file.exists():
                raise FileNotFoundError("There is no such file")
            raise FileNotFoundError(f"{self.tracking_file} not found: {file} does not belong to a tracking result")
        self.result = results.TrackingResult.load(self.tracking_file)
        self.sources = s = Sources(self.result, self.tracking_file, moves)
        self.rig, self.videos, self.video_found = s.rig, s.videos, s.video_found
        self.detections, self.framemap = s.detections, s.framemap
        self.missing, self.notes = s.missing, s.notes
        self._shown_times = self.framemap.times / (1e6 if self.framemap.time_unit == US else 1)  # in s
        known = self._shown_times[np.isfinite(self._shown_times)]
        self._time_decimals = 0 if len(known) < 2 or np.all(known == np.rint(known)) else int(
            np.clip(np.ceil(-np.log10(np.median(np.diff(known)))) + 1, 0, 9))
        self.image_sizes = None  # (n_cams, 2) width, height: known once the videos were opened (set_image_size)
        self.scene = Scene(self.rig, self.result)
        self.history = History()
        self.modified, self.deleted = set(), []
        self.correcting, self.marking, self.retracking = Correcting(self), Marking(self), Retracking(self)

    # -----------------------------------------------------------------------------------------------------------------
    # Frames
    @property
    def n_cams(self):
        return self.rig.n_cams

    def frame_range(self):
        """(first, last) frame index that can be shown."""
        first, last = self.scene.frame_range()
        return 0, max(last, self.framemap.n_frames - 1)

    def index(self, fridx):
        """Position of a frame in the result, None if the result does not have it."""
        return self.result.index(fridx)

    def time(self, fridx):
        """The time of a frame index (see timing.py) as it is shown: in seconds, or counted in frames if there are no files
        with frame times. NaN if it is not known."""
        return float(self._shown_times[fridx]) if 0 <= fridx < self.framemap.n_frames else np.nan

    def time_text(self, fridx):
        """The time of a frame index with as many digits as needed to tell it from others."""
        time = self.time(fridx)
        return f"{time:.{self._time_decimals}f}" if np.isfinite(time) else '?'

    def fridx_at(self, time):
        """The frame index that is closest to a time, given as it is shown."""
        distance = np.abs(self._shown_times - time)
        return int(np.nanargmin(distance)) if np.any(np.isfinite(distance)) else 0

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

    def has_video(self, i_cam):
        """Whether the video of a camera is there. They are optional: without, its view is black."""
        return i_cam < len(self.video_found) and self.video_found[i_cam]

    def expected_image_size(self, i_cam):
        """(width, height) that the images of a camera have about, for views without video: symmetric around the optical
        axis, and large enough for all blobs."""
        size = 2 * np.abs(self.rig.virtual_to_pixels(i_cam, np.zeros((1, 2)))[0]) + 1
        if self.detections is not None and len(blobs := self.detections.packed(i_cam)[0]):
            size = np.maximum(size, np.max(blobs[:, :2], axis=0) + 1)
        return float(size[0]), float(size[1])

    def set_image_size(self, i_cam, width, height):
        if self.image_sizes is None:
            self.image_sizes = np.full((self.n_cams, 2), np.nan)
        if not np.array_equal(self.image_sizes[i_cam], (width, height)):
            self.image_sizes[i_cam] = (width, height)
            if np.all(np.isfinite(self.image_sizes)):
                self.scene.image_sizes = self.image_sizes.copy()

    def camera_view(self, i_cam, base, fridx, aspect):
        """Scene.camera_view with the image size of the video, if it is known already."""
        size = None if self.image_sizes is None else self.image_sizes[i_cam]
        return self.scene.camera_view(i_cam, base, fridx, aspect,
                                      size if size is not None and np.all(np.isfinite(size)) else None)

    def frame_text(self, fridx):
        """Lines that describe the pose of a frame."""
        i, when = self.index(fridx), [f"time {self.time_text(fridx)}", f"frame index: {fridx}"]
        if i is None:
            return when + ["not tracked"]
        r = self.result
        flags = [name for bit, name in ((results.FLAG_AMBIGUOUS, 'ambiguous'), (results.FLAG_JUMP, 'jump'))
                 if r.flags[i] & bit]
        lines = when + [f"status: {results.STATUS_NAMES.get(int(r.status[i]), r.status[i])}",
                        f"flags: {', '.join(flags) or '-'}", f"cameras: {int(r.n_cams[i])}"]
        for name, values in r.quality.items():
            if np.isfinite(values[i]):
                decimals = results.QUALITY_COLUMNS[name].decimals if name in results.QUALITY_COLUMNS else 3
                lines.append(f"{name}: {values[i]:.{decimals}f}")
        if np.isfinite(r.t[i, 0]):
            lines.append("position: " + ", ".join(f"{v:.3f}" for v in r.t[i]))
        candidates = self.correcting.candidates(fridx)
        if candidates:
            lines.append("candidates: " + ", ".join(f"{score:.1f}" for _, _, score, _ in candidates))
        if fridx in self.correcting.corrections:
            lines.append("correction: " + self.correcting.correction_text(fridx))
        return lines

    def problem_frames(self):
        """Frame indices that deserve a look: failed, undecided, or flagged as jump. Not those rejected by hand."""
        r = self.result
        bad = (r.status == results.STATUS_FAILED) | (r.status == results.STATUS_AMBIGUOUS) | (
            (r.flags & results.FLAG_JUMP) > 0)
        rejected = [fridx for fridx, c in self.correcting.corrections.items() if c.action == corr.REJECT]
        return np.setdiff1d(np.asarray(r.fridx)[bad], rejected)

    # -----------------------------------------------------------------------------------------------------------------
    # Changes
    def undo(self):
        """Takes back the last change. Returns the name of the object that was changed, CORRECTED or RETRACKED for
        poses, None if there is nothing to take back."""
        return self.history.undo()

    def redo(self):
        """Makes the last change again that undo() took back. Returns the same as undo()."""
        return self.history.redo()

    def poses_changed(self):
        """For the parts: poses were changed, and with them the scene and what was marked on the moving head."""
        self.modified.add(CORRECTED)
        self.scene.poses_changed()
        self.marking.poses_changed()

    def save(self):
        """Writes what was changed: corrections and poses, objects, transformations. Returns the files written. The
        files of objects that were removed, and a transformation made from one, are deleted: see self.deleted."""
        self.deleted = []
        written = []
        for part in (self.retracking, self.correcting, self.marking):  # each needs the hashes of the files before it
            written += part.save()
        self.modified.clear()
        return written

    def delete(self, file):
        """For the parts, when they save."""
        if file.is_file():
            file.unlink()
            self.deleted.append(file)
