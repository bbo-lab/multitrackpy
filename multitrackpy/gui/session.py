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
        # Marking: which object world and anat are made from, the pitch offset of anat, what is not saved yet
        self.made_from = {tr.target: tr.made_from for tr in fixed if tr.made_from in self.objects}
        anat = self.scene.fixed.get(ANAT)
        self.pitch = (anat.rule.get('pitch_offset', 'none'), anat.rule.get('pitch_offset_deg', 0.0)) if anat else (
            'none', 0.0)
        self.modified = set()  # names of objects, and of coordinate systems (their transformation)
        self._undo = []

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

    # -----------------------------------------------------------------------------------------------------------------
    # Marking. Everything here changes the session only; save() writes the files.
    def add_object(self, name, coordinate_system=CAMERA_SYSTEM, dynamic=False, kind=markedobjects.KIND_POINTS,
                   point_names=()):
        """A new marked object without clicks. Raises ValueError for names that cannot be used."""
        if name in self.scene.objects:
            raise ValueError(f"There is an object '{name}' already")
        obj = markedobjects.MarkedObject(name, coordinate_system, dynamic, kind, list(point_names))
        self._remember(name)
        self.objects[name] = obj
        self._resolve(name)
        return obj

    def add_point(self, name, point):
        """A further point of an object (it gets its position with its clicks)."""
        obj = self.objects[name]
        if not point or any(c.isspace() for c in point):
            raise ValueError(f"Point names are written into tables: no spaces ({point!r})")
        if point in obj.point_names:
            raise ValueError(f"'{name}' has a point '{point}' already")
        self._remember(name)
        obj.point_names.append(point)
        self._resolve(name)

    def set_click(self, name, point, fridx, i_cam, xy, replace_camera=False):
        """Sets the click of a point in a camera at a frame. replace_camera: the clicks of the point in this camera
        at other frames are removed (for something that does not move, one click per camera says it all)."""
        self._remember(name)
        if replace_camera:
            self.objects[name].remove_click(point, camera=i_cam)
        self.objects[name].set_click(point, fridx, i_cam, xy)
        self._resolve(name)

    def remove_click(self, name, point, fridx=None, i_cam=None):
        self._remember(name)
        self.objects[name].remove_click(point, fridx, i_cam)
        self._resolve(name)

    def set_pitch(self, pitch_offset, degrees=None):
        """Pitch offset of anat: 'none', 'rat', 'mouse', or 'custom' with the angle in degrees."""
        rule = transformations.pitch_rule(pitch_offset, degrees)
        self.pitch = (rule['pitch_offset'], rule['pitch_offset_deg'])
        self._update_system(ANAT)
        self.modified.add(ANAT)

    def can_undo(self):
        return bool(self._undo)

    def undo(self):
        """Takes back the last change of an object. Returns its name, None if there is nothing to take back."""
        if not self._undo:
            return None
        name, state = self._undo.pop()
        if state is None:  # the object was new
            del self.objects[name]
            self.scene.remove_object(name)
            self.modified.discard(name)
            for system, source in list(self.made_from.items()):
                if source == name:
                    del self.made_from[system]
                    self._update_system(system)
        else:
            obj = self.objects[name]
            obj.point_names, obj.click_point, obj.click_fridx, obj.click_camera, obj.click_xy = state
            obj.solution = None
            self._resolve(name)
        return name

    def _remember(self, name):
        obj = self.objects.get(name)
        self._undo.append((name, None if obj is None else (
            list(obj.point_names), obj.click_point.copy(), obj.click_fridx.copy(), obj.click_camera.copy(),
            obj.click_xy.copy())))
        del self._undo[:-200]

    def _resolve(self, name):
        """Solves an object again and updates what follows from it."""
        obj = self.objects[name]
        obj.solve(self.rig, self.result)
        self.scene.set_object(obj)
        self.modified.add(name)
        system = {markedobjects.KIND_XYPLANE: WORLD, markedobjects.KIND_ANATOMY: ANAT}.get(obj.kind)
        if system is not None:
            self.made_from.setdefault(system, name)
            if self.made_from[system] == name:
                self._update_system(system)

    def _update_system(self, system):
        """Makes world or anat again from its object; the system is not defined if that is not possible (yet)."""
        obj = self.objects.get(self.made_from.get(system))
        tr = None
        if obj is not None:
            try:
                tr = (transformations.world_from_xyplane(obj, self.rig) if system == WORLD
                      else transformations.anat_from_anatomy(obj, *self.pitch))
            except ValueError:
                pass
        old = self.scene.fixed.get(system)
        if tr is None and old is None:
            return
        self.scene.set_transformation(tr, system)
        self.modified.add(system)

    def system_problem(self, system):
        """Why world or anat is not defined, as text; None if it is."""
        if system in self.scene.fixed:
            return None
        obj = self.objects.get(self.made_from.get(system))
        if obj is None:
            kind = 'xyplane' if system == WORLD else 'anatomy'
            return f"{system} needs an object of kind {kind}"
        try:
            (transformations.world_from_xyplane(obj, self.rig) if system == WORLD
             else transformations.anat_from_anatomy(obj, *self.pitch))
        except ValueError as e:
            return str(e)
        return None

    def point_table(self, name):
        """Per point of an object: (name, clicks, views used, pixel error (rms), solved)."""
        obj = self.objects[name]
        sol = obj.solution
        rows = []
        for i, point in enumerate(obj.point_names):
            n_clicks = int(np.count_nonzero(obj.click_point == i))
            used = int(np.count_nonzero(sol['click_used'][obj.click_point == i]))
            errors = sol['click_pixel_error'][obj.click_point == i]
            errors = errors[np.isfinite(errors)]
            rms = float(np.sqrt(np.mean(errors ** 2))) if len(errors) else np.nan
            solved = bool(np.any(np.isfinite(np.asarray(sol['points'])[..., i, 0])))
            rows.append((point, n_clicks, used, rms, solved))
        return rows

    def clicks_in_view(self, name, fridx, i_cam):
        """The clicks of an object that belong into the view of a camera at a frame: (point index, xy, pixel
        error). Clicks on something fixed in camera_system are valid in every frame; all others only in theirs."""
        obj = self.objects[name]
        sel = obj.click_camera == i_cam
        if obj.dynamic or obj.coordinate_system != CAMERA_SYSTEM:
            sel = sel & (obj.click_fridx == fridx)
        return obj.click_point[sel], obj.click_xy[sel], obj.solution['click_pixel_error'][sel]

    def click_at(self, name, fridx, i_cam, xy, max_distance):
        """(point name, frame) of the click of an object that is shown closest to a pixel position in a view, None
        if there is none within max_distance (pixels)."""
        obj = self.objects[name]
        sel = np.flatnonzero(obj.click_camera == i_cam)
        if obj.dynamic or obj.coordinate_system != CAMERA_SYSTEM:
            sel = sel[obj.click_fridx[sel] == fridx]
        if len(sel) == 0:
            return None
        distance = np.linalg.norm(obj.click_xy[sel] - np.asarray(xy, dtype=float), axis=1)
        best = int(np.argmin(distance))
        if distance[best] > max_distance:
            return None
        return obj.point_names[obj.click_point[sel[best]]], int(obj.click_fridx[sel[best]])

    def epipolar_lines(self, name, point, fridx, max_lines=12):
        """Where a point has to be in the views at a frame, given its clicks so far: a list of (camera of the
        click, points (n, 3) along its ray in camera_system at this frame). Clicks on a point of the tracked object
        at other frames are brought to this frame through the poses."""
        from multitrackpy import triangulate
        obj = self.objects[name]
        if point not in obj.point_names:
            return []
        sel = np.flatnonzero(obj.click_point == obj.point_names.index(point))
        if obj.dynamic:
            sel = sel[obj.click_fridx[sel] == fridx]
        distance = self.scene._default_fov_distance() / 1.2
        now = self.index(fridx)
        lines = []
        for k in sel[-max_lines:]:
            ray = triangulate.ray_points(self.rig, obj.click_camera[k], obj.click_xy[k], 0.3 * distance, 1.8 * distance)
            if obj.coordinate_system == TRACKING_LEDS and obj.click_fridx[k] != fridx:
                then = self.index(int(obj.click_fridx[k]))
                if then is None or now is None:
                    continue
                r = self.result
                ray = (ray - r.t[then]) @ r.R[then] @ r.R[now].T + r.t[now]  # into tracking_leds, and back at this frame
                if not np.all(np.isfinite(ray)):
                    continue
            lines.append((int(obj.click_camera[k]), ray))
        return lines

    def save(self):
        """Writes the objects and transformations that were changed. Returns the names of the files written."""
        written = []
        for name in [n for n in self.objects if n in self.modified]:
            written.append(self.objects[name].save(self.tracking_file, self.rig, self.result))
        # Transformations after their objects: their headers hold the hash of the object file
        for system, source in ((WORLD, CAMERA_SYSTEM), (ANAT, TRACKING_LEDS)):
            tr = self.scene.fixed.get(system)
            file = naming.transformation_file(self.prefix, source, system)
            changed = system in self.modified or self.made_from.get(system) in self.modified
            if tr is not None and tr.made_from in self.objects and (changed or not file.is_file()):
                written.append(transformations.save(tr, self.tracking_file))
            elif tr is None and system in self.modified and file.is_file():
                self.notes.append(f"{system} is no longer defined, but {file.name} is still there: remove it by hand "
                                  f"if it is no longer wanted")
        self.modified.clear()
        return written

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
