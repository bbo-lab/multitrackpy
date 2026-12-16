"""The open result: its files, and what the views show of it. No Qt in here."""
import logging
import sys
from pathlib import Path

import numpy as np
from bbo import header as bbo_header

from multitrackpy import (corrections as corr, detection, markedobjects, methods, naming, provenance, results, timing,
                          tracker, transformations)
from multitrackpy.cameras import CameraRig
from multitrackpy.gui import locations
from multitrackpy.naming import ANAT, CAMERA_SYSTEM, TRACKING_LEDS, WORLD
from multitrackpy.paths import decode_path
from multitrackpy.scene import Scene

logger = logging.getLogger(__name__)
# What was changed, in modified and undo(); no object can have these names (spaces)
CORRECTED = 'corrected poses'
RETRACKED = 'poses tracked with other LEDs'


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
    corrections             frame index -> corrections.Correction; marks that do not suffice for a pose (yet) are in
                            here, too
    notes                   what was not found, for the user
    """

    def __init__(self, tracking_file, moves=()):
        """moves: where to look for files that are not at their recorded place, see gui/locations.py. Raises
        locations.FilesMissing if the calibration is not found."""
        self.moves = list(moves)
        self.missing = []  # paths of the files that were not found
        file = decode_path(tracking_file)
        self.prefix = naming.prefix_of(file)
        self.tracking_file = naming.tracking_file(self.prefix)
        if not self.tracking_file.is_file():
            if not file.parent.is_dir():
                raise FileNotFoundError(f"There is no folder {file.parent}. Is its drive connected?")
            if not file.exists():
                raise FileNotFoundError("There is no such file")
            raise FileNotFoundError(f"{self.tracking_file} not found: {file} does not belong to a tracking result")
        self.notes = []
        folder = self.tracking_file.parent
        self.result = results.TrackingResult.load(self.tracking_file)
        meta, header = self.result.meta, self.result.header or {}

        try:
            calibration = self._find(meta['calibration'], meta.get('calibration_sha256'))
        except FileNotFoundError:
            raise locations.FilesMissing([decode_path(meta['calibration'], folder)]) from None
        self._files = {'calibration': calibration, 'detections': None}  # where they are on this computer
        offsets = meta.get('sensor_offsets')
        self.rig = CameraRig.load(calibration, None if offsets is None else np.asarray(offsets, dtype=float))
        self.videos = [self._locate(decode_path(v, folder), header.get(f'dep-size_video{i}'))
                       for i, v in enumerate(meta.get('videos') or [])]
        self.video_found = [v.is_file() for v in self.videos]
        if not all(self.video_found):
            self.missing += [v for v, f in zip(self.videos, self.video_found) if not f]
            self.notes.append("Videos not found: " + ", ".join(str(v) for v, f in zip(self.videos, self.video_found)
                                                                if not f))

        self.detections = None
        if meta.get('detections'):
            try:
                file = self._find(meta['detections'], header.get('dep-hash_detections'))
                self.detections = detection.Detections.load(file)
                self._files['detections'] = file
            except OSError as e:
                if isinstance(e, FileNotFoundError):
                    self.missing.append(decode_path(meta['detections'], folder))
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
        self.modified = set()  # names of objects, of coordinate systems (their transformation), CORRECTED
        self._undo, self._redo = [], []  # (what, state before / after the change), see _state
        self._stored = set(self.objects)  # names of objects that have files
        self.deleted = []  # files that the last save() removed
        # Correcting
        self.corrections = {}
        try:
            self.corrections = corr.load(corr.corrections_file(self.prefix))
        except Exception as e:
            self.notes.append(f"{corr.corrections_file(self.prefix).name} could not be read: {e}")
        self._tracked = {}  # frame index -> its row of the result before it was corrected in this session
        self._leds_header = None  # of the file with the LEDs, if they were replaced: see adopt_tracking
        self.solver = corr.solver_of(self.result, self.rig)
        self.source = None if self.detections is None else corr.FrameBlobs(self.detections, self.rig, self.framemap)

    def _find(self, entry, sha256):
        """Path of a file that the result names, with the recorded hash if it is not at its recorded place. Raises
        FileNotFoundError."""
        try:
            return provenance.find(self.tracking_file, entry, sha256)
        except FileNotFoundError:
            found = locations.moved(decode_path(entry, self.tracking_file.parent), self.moves,
                                    lambda f: not sha256 or bbo_header.calculate_sha256(str(f)) == sha256)
            if found is None:
                raise
            return found

    def _locate(self, path, size=None):
        """`path`, or where the file is according to the moves (videos: if it has the recorded size in bytes)."""
        if path.is_file():
            return path
        return locations.moved(path, self.moves, lambda f: size is None or f.stat().st_size == int(size)) or path

    def _framemap(self, meta, folder):
        last = int(self.result.fridx.max()) + 1 if len(self.result.fridx) else 1
        if self.detections is not None:
            n_frames = self.detections.n_frames
        else:  # without detections the number of frames of the videos is not known without opening them
            n_frames = [last + max(0, int(o)) for o in (meta.get('frame_offsets') or [0] * self.rig.n_cams)]
        try:
            time_files = ([self._locate(decode_path(f, folder)) for f in meta['time_files']]
                          if meta.get('time_files') else None)
            base = self._locate(decode_path(meta['time_base_file'], folder)) if meta.get('time_base_file') else None
            self.missing += [f for f in (time_files or []) + ([base] if base else []) if not f.is_file()]
            return timing.make_framemap(n_frames, meta.get('frame_offsets') if time_files is None else None,
                                        time_files, base, meta.get('interpolate', True))
        except (OSError, ValueError) as e:
            self.notes.append(f"Frame times not usable, cameras are taken as synchronized ({e})")
            return timing.FrameMap.synchronized(n_frames)

    # -----------------------------------------------------------------------------------------------------------------
    def camera_view(self, i_cam, base, fridx, aspect):
        """Scene.camera_view with the image size of the video, if it is known already."""
        size = None if self.image_sizes is None else self.image_sizes[i_cam]
        return self.scene.camera_view(i_cam, base, fridx, aspect,
                                      size if size is not None and np.all(np.isfinite(size)) else None)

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
        return self._add(markedobjects.MarkedObject(name, coordinate_system, dynamic, kind, list(point_names)))

    def _add(self, obj):
        self._remember(obj.name)
        self.objects[obj.name] = obj
        self._resolve(obj.name)
        return obj

    def check_import(self, file, name=None):
        """What import_object() would add, and how the LEDs of the two recordings differ (tracker.ModelComparison, None
        for objects in camera_system). Changes nothing. Raises ValueError if importing is not possible."""
        file = decode_path(file)
        obj = markedobjects.import_object(file, self.result, name)
        if obj.name in self.scene.objects:
            raise ValueError(f"There is an object '{obj.name}' already")
        return obj, markedobjects.compare_leds(file, self.result)

    def import_object(self, file, name=None):
        """Takes over an object of another recording (markedobjects.import_object). An anatomy brings the pitch
        offset of its anat along, if there is no anat here yet. Raises ValueError if that is not possible."""
        file = decode_path(file)
        obj, _ = self.check_import(file, name)
        self._remember(obj.name)
        anat = naming.transformation_file(naming.prefix_of(file), TRACKING_LEDS, ANAT)
        if obj.kind == markedobjects.KIND_ANATOMY and ANAT not in self.made_from and anat.is_file():
            rule = transformations.read(anat).rule
            self.pitch = (rule.get('pitch_offset', 'none'), rule.get('pitch_offset_deg', 0.0))
        self.objects[obj.name] = obj
        self._resolve(obj.name)
        return obj

    def has_files(self, name):
        """Whether an object has files, which save() deletes if the object was removed."""
        return name in self._stored

    def remove_object(self, name):
        """Removes an object. If world or anat was made from it, another object of its kind takes over, if there is
        one. save() deletes the files of the object."""
        kind = self.objects[name].kind
        self._remember(name)
        self._drop(name)
        for system, source in list(self.made_from.items()):
            if source == name:
                del self.made_from[system]
                others = [n for n, obj in self.objects.items() if obj.kind == kind]
                if others:
                    self.made_from[system] = others[0]
                self._update_system(system)

    def _drop(self, name):
        del self.objects[name]
        self.scene.remove_object(name)
        (self.modified.add if name in self._stored else self.modified.discard)(name)

    def remove_point(self, name, point):
        """Removes a point of an object with its clicks. Raises ValueError if the object needs it."""
        state = self._state(name)
        self.objects[name].remove_point(point)
        self._push(name, state)
        self._resolve(name)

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

    def set_pitch(self, pitch_offset, degrees=None, undoable=True):
        """Pitch offset of anat: 'none', 'rat', 'mouse', or 'custom' with the angle in degrees."""
        rule = transformations.pitch_rule(pitch_offset, degrees)
        if undoable and ANAT in self.made_from:
            self._remember(self.made_from[ANAT])
        self.pitch = (rule['pitch_offset'], rule['pitch_offset_deg'])
        self._update_system(ANAT)
        self.modified.add(ANAT)

    def can_undo(self):
        return bool(self._undo)

    def undo(self):
        """Takes back the last change of an object or of the poses. Returns the name of the object, CORRECTED or
        RETRACKED for poses, None if there is nothing to take back."""
        return self._step(self._undo, self._redo)

    def redo(self):
        """Makes the last change again that undo() took back. Returns the same as undo()."""
        return self._step(self._redo, self._undo)

    def _step(self, source, target):
        if not source:
            return None
        name, state = source.pop()
        target.append((name, self._state(name, state)))
        if name == CORRECTED:
            fridx, correction, tracked, rows = state
            for values, old in ((self.corrections, correction), (self._tracked, tracked)):
                values.pop(fridx, None)
                if old is not None:
                    values[fridx] = old
            self._restore(rows)
        elif name == RETRACKED:
            self._set_tracking(*state)
        else:
            self._set_object_state(name, *state)
        return name

    def _state(self, name, like=None):
        """What _step() needs to come back to now. For an object: (its content, None if there is none, order of all
        objects, made_from, pitch). For poses: those of the frames in the state `like`. After tracking with other
        LEDs: everything that depends on the LEDs (as it is, not a copy: what changes it is taken back before)."""
        if name == RETRACKED:
            return (self.result, self.corrections, self._tracked, self.solver, self._leds_header,
                    {n: obj.given for n, obj in self.objects.items() if obj.coordinate_system == TRACKING_LEDS})
        if name == CORRECTED:
            fridx, _, _, rows = like
            return fridx, self.corrections.get(fridx), self._tracked.get(fridx), {i: self._row(i) for i in rows}
        obj = self.objects.get(name)
        content = None if obj is None else (
            (obj.coordinate_system, obj.dynamic, obj.kind),
            {'point_names': list(obj.point_names), 'given': obj.given,
             **{key: getattr(obj, key).copy() for key in ('click_point', 'click_fridx', 'click_camera', 'click_xy')}})
        return content, list(self.objects), dict(self.made_from), self.pitch

    def _set_object_state(self, name, content, order, made_from, pitch):
        old_from, old_pitch = self.made_from, self.pitch
        self.made_from, self.pitch = dict(made_from), pitch
        if content is None:
            self._drop(name)
        else:
            what, values = content
            obj = self.objects.get(name)
            if obj is None or (obj.coordinate_system, obj.dynamic, obj.kind) != what:
                obj = self.objects[name] = markedobjects.MarkedObject(name, *what)
            for key, value in values.items():
                setattr(obj, key, value)
            obj.solve(self.rig, self.result)
            self.scene.set_object(obj)
            self.modified.add(name)
        self.objects = {n: self.objects[n] for n in order if n in self.objects}
        self.scene.order_objects([naming.LEDS] + order)
        for system in (WORLD, ANAT):
            if name in (made_from.get(system), old_from.get(system)) or (system == ANAT and pitch != old_pitch):
                self._update_system(system)

    def _remember(self, name):
        self._push(name, self._state(name))

    def _push(self, name, state):
        """A change that undo() can take back; state: before the change."""
        self._undo.append((name, state))
        del self._undo[:-200]
        self._redo.clear()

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

    # -----------------------------------------------------------------------------------------------------------------
    # Correcting poses (corrections.py). Like marking, this changes the session only, until save().
    def set_led_mark(self, fridx, i_cam, led, xy):
        """Marks where a camera sees an LED at a frame. The pose is solved as soon as the marks suffice: see
        correction_problem()."""
        if led not in self.result.model.led_names:
            raise ValueError(f"There is no LED '{led}'")
        old = self.corrections.get(fridx)
        new = old.copy() if old is not None and old.action == corr.LED else corr.Correction(corr.LED)
        new.marks[(i_cam, led)] = (float(xy[0]), float(xy[1]))
        self._correct(fridx, new)

    def remove_led_mark(self, fridx, i_cam, led):
        old = self.corrections.get(fridx)
        if old is None or (i_cam, led) not in old.marks:
            return
        new = old.copy()
        del new.marks[(i_cam, led)]
        self._correct(fridx, new if new.marks else None)

    def choose_candidate(self, fridx, k):
        """Takes one of the candidate poses of an ambiguous frame. Raises ValueError if it does not hold."""
        R, t, _, _ = self.candidates(fridx)[k]
        self._correct(fridx, corr.Correction(corr.POSE, R=R.copy(), t=t.copy()))

    def reject(self, fridx):
        """The frame has no pose."""
        self._correct(fridx, corr.Correction(corr.REJECT))

    def remove_correction(self, fridx):
        """Takes the correction of a frame back; it gets the pose that tracking gives it."""
        if fridx in self.corrections:
            self._correct(fridx, None)

    def _correct(self, fridx, correction):
        i = self.index(fridx)
        if i is None:
            raise ValueError("This frame was not tracked")
        before = (fridx, self.corrections.get(fridx), self._tracked.get(fridx), {i: self._row(i)})
        applied = self._is_applied(fridx)
        if correction is not None and (correction.action != corr.LED or
                                       corr.marks_problem(correction.marks, self.result.model) is None):
            corr.apply_frame(self.result, fridx, correction, self.solver, self.source)  # ValueError: nothing changed
            if not applied:
                self._tracked[fridx] = before[3][i]
        elif applied:  # no longer corrected (or too few marks are left): back to what tracking gave
            tracked = self._tracked.pop(fridx, None)
            if tracked is not None:
                self._restore({i: tracked}, notify=False)
            elif self.source is not None:
                corr.track_again(self.result, fridx, self.solver, self.source)
            else:
                corr.set_frame(self.result, i, None, results.STATUS_FAILED)
                corr.update_jumps(self.result, [i])
        self.corrections.pop(fridx, None)
        if correction is not None:
            self.corrections[fridx] = correction
        self._push(CORRECTED, before)
        self._poses_changed()

    def _is_applied(self, fridx):
        c = self.corrections.get(fridx)
        return c is not None and (c.action != corr.LED or corr.marks_problem(c.marks, self.result.model) is None)

    def track_around(self, fridx, max_frames, cancelled=lambda: False):
        """Follows the pose of a frame into the frames around it: the changes for set_poses(). Changes nothing
        itself, so it can run in another thread while nothing else is corrected."""
        if self.source is None:
            raise ValueError("Tracking needs the detections, which were not found")
        return corr.track_around(self.result, fridx, self.solver, self.source, max_frames, self.corrections,
                                 cancelled=cancelled)

    def set_poses(self, fridx, changes):
        """Takes over the changes of track_around() from a frame."""
        if changes:
            rows = {i: self._row(i) for i in changes}
            corr.set_poses(self.result, changes)
            self._push(CORRECTED, (fridx, self.corrections.get(fridx), self._tracked.get(fridx), rows))
            self._poses_changed()

    def _row(self, i):
        """Everything that a correction changes at a position of the result."""
        r = self.result
        k = np.flatnonzero(r.candidates.index == i) if r.candidates is not None and len(r.candidates) else []
        return (r.R[i].copy(), r.t[i].copy(), r.status[i], {name: v[i] for name, v in r.quality.items()},
                None if r.match is None else r.match[i].copy(), (k[0], r.candidates.selected[k[0]]) if len(k) else None)

    def _restore(self, rows, notify=True):
        r = self.result
        for i, (R, t, status, quality, match, selected) in rows.items():
            r.R[i], r.t[i], r.status[i] = R, t, status
            for name, value in quality.items():
                r.quality[name][i] = value
            if match is not None:
                r.match[i] = match
            if selected is not None:
                r.candidates.selected[selected[0]] = selected[1]
        corr.update_jumps(r, sorted(rows))
        if notify:
            self._poses_changed()

    def _poses_changed(self):
        """What follows from the poses: the scene, and objects that were marked on the moving head."""
        self.modified.add(CORRECTED)
        self.scene.poses_changed()
        for name, obj in self.objects.items():
            if obj.coordinate_system == TRACKING_LEDS:
                self._resolve(name)

    def candidates(self, fridx):
        """The candidate poses of an ambiguous frame: [(R, t, score, whether it is the pose of the frame)]."""
        c = self.result.candidates
        k = np.flatnonzero(c.fridx == fridx) if c is not None and len(c) else []
        if not len(k):
            return []
        k = k[0]
        return [(c.R[k, j], c.t[k, j], float(c.score[k, j]), j == c.selected[k]) for j in range(c.t.shape[1])
                if np.isfinite(c.t[k, j, 0])]

    def correction_problem(self, fridx):
        """Why the marks of a frame do not give a pose, as text; None if they do or if there are none."""
        c = self.corrections.get(fridx)
        return corr.marks_problem(c.marks, self.result.model) if c is not None and c.action == corr.LED else None

    def correction_text(self, fridx):
        c = self.corrections.get(fridx)
        if c is None:
            return "not corrected"
        if c.action == corr.LED:
            problem = self.correction_problem(fridx)
            return f"{len(c.marks)} LED views marked" + ('' if problem is None else f", not enough: {problem}")
        return "rejected: no pose" if c.action == corr.REJECT else "pose chosen among the candidates"

    def led_marks(self, fridx, i_cam):
        """Marked LEDs in the view of a camera at a frame: [(LED name, (x, y))]."""
        c = self.corrections.get(fridx)
        return [] if c is None else [(led, xy) for (cam, led), xy in c.marks.items() if cam == i_cam]

    def led_mark_at(self, fridx, i_cam, xy, max_distance):
        """The marked LED closest to a pixel position, None if there is none within max_distance."""
        near = [(np.hypot(p[0] - xy[0], p[1] - xy[1]), led) for led, p in self.led_marks(fridx, i_cam)]
        return min(near)[1] if near and min(near)[0] <= max_distance else None

    def led_table(self, fridx):
        """Per LED: (name, cameras it is marked in, rms distance of the marks from the pose in pixels)."""
        model, i, c = self.result.model, self.index(fridx), self.corrections.get(fridx)
        marks = {} if c is None else c.marks
        projected = None
        if i is not None and marks and np.isfinite(self.result.t[i, 0]):
            projected = self.rig.project_pixels(model.space_coords @ self.result.R[i].T + self.result.t[i])
        rows = []
        for k, led in enumerate(model.led_names):
            cams = sorted(cam for cam, name in marks if name == led)
            rms = np.nan
            if cams and projected is not None:
                rms = float(np.sqrt(np.mean([np.sum((projected[cam, k] - marks[(cam, led)]) ** 2) for cam in cams])))
            rows.append((led, cams, rms))
        return rows

    def snap(self, fridx, i_cam, xy, max_distance):
        """The centre of the blob closest to a pixel position, or the position itself if there is none within
        max_distance."""
        blobs = self.blobs(fridx, i_cam)
        if blobs is None or len(blobs) == 0:
            return tuple(xy)
        distance = np.linalg.norm(blobs - np.asarray(xy, dtype=float), axis=1)
        best = int(np.argmin(distance))
        return tuple(float(v) for v in blobs[best]) if distance[best] <= max_distance else tuple(xy)

    # -----------------------------------------------------------------------------------------------------------------
    # Tracking again with the LEDs of another recording (pipeline.replace_model), in a process of its own that writes
    # into a temporary folder. Its result is taken over like any other change: until save(), in the session only.
    def retracking_problem(self):
        """Why the recording cannot be tracked again with other LEDs, as text; None if it can."""
        if not methods.get(self.result.meta.get('method', 'new')).uses_blobs:
            return f"it was tracked with the {self.result.meta['method']} method, which has no detections to reuse"
        if self.detections is None:
            return "the detections were not found"
        if CORRECTED in self.modified:
            return "there are poses that are not saved: save them first"
        if ANAT in self.scene.fixed and self.made_from.get(ANAT) not in self.objects:
            return "the object that anat was made from is missing"
        return None

    def retracking_command(self, leds_file, folder, n_cpu=1):
        """The command that tracks again with the LEDs in leds_file, and writes into a folder."""
        return [sys.executable, '-m', 'multitrackpy.replace_model', str(self.tracking_file), str(leds_file),
                '--out', str(Path(folder) / self.prefix.name), '--calibration', str(self._files['calibration']),
                '--detections', str(self._files['detections']), '--n_cpu', str(n_cpu)]

    def adopt_tracking(self, leds_file, folder):
        """Takes over what retracking_command() has written. Objects in tracking_leds follow: those with clicks are
        solved with the new poses, imported positions are converted."""
        old, prefix = self.result, Path(folder) / self.prefix.name
        new = results.TrackingResult.load(naming.tracking_file(prefix))
        to_new = tracker.compare_models(new.model, old.model)  # x_new = R @ x_old + t
        if not to_new.fits:
            raise ValueError("The LEDs do not fit to those that the recording was tracked with")
        corrections = corr.load(corr.corrections_file(prefix))
        # The files that the result was made from are the same: named as before, not as seen from the folder
        names = ('calibration', 'detections', 'videos', 'time_files', 'time_base_file', 'leds')
        new.meta = {**new.meta, **{k: old.meta[k] for k in names if k in old.meta}}
        new.header = {k: v for k, v in (old.header or {}).items() if not k.endswith(('_leds', '_corrections'))}
        new.output_opts = old.output_opts
        sources = {k: v for k, v in new.header.items() if k.split('_', 1)[-1].startswith(('calibration', 'video'))}
        leds_header = provenance.make_header({'leds_source': leds_file}, carry=sources,
                                             relative_to=self.tracking_file.parent)
        given = {}
        for name, obj in self.objects.items():
            if obj.coordinate_system == TRACKING_LEDS:
                given[name] = obj.given if obj.given is None else {**obj.given, 'points': {
                    point: tuple(float(v) for v in to_new.R @ np.asarray(xyz) + to_new.t)
                    for point, xyz in obj.given['points'].items()}}
        if self._leds_header is None:  # to come back to
            self._leds_header = provenance.read_header(naming.object_file(self.prefix, naming.LEDS))
        self._push(RETRACKED, self._state(RETRACKED))
        self._set_tracking(new, corrections, {}, corr.solver_of(new, self.rig), leds_header, given)

    def _set_tracking(self, result, corrections, tracked, solver, leds_header, given):
        self.result, self.corrections, self._tracked, self.solver = result, corrections, tracked, solver
        self._leds_header = leds_header
        self.scene.result = result
        self.scene.set_object(result.model)
        for name, values in given.items():
            self.objects[name].given = values
        self.modified.add(naming.LEDS)
        self._poses_changed()

    # -----------------------------------------------------------------------------------------------------------------
    def save(self):
        """Writes what was changed: corrections and poses, objects, transformations. Returns the files written. The
        files of objects that were removed, and a transformation made from one, are deleted: see self.deleted."""
        written, self.deleted = [], []
        removed = self._stored - set(self.objects)

        def delete(file):
            if file.is_file():
                file.unlink()
                self.deleted.append(file)

        if naming.LEDS in self.modified:  # before the poses: their header holds the hash of the LEDs
            file = naming.object_file(self.prefix, naming.LEDS)
            self.result.model.save(file, self._leds_header)
            named = provenance.make_header({'leds': file}, relative_to=file.parent)
            self.result.header = {**named, **(self.result.header or {}),
                                  **{k: v for k, v in named.items() if k.endswith('_leds')}}
            self.result.meta = {**self.result.meta, 'leds': f'./{file.name}'}
            written.append(file)
        if CORRECTED in self.modified:  # before the objects: their headers hold the hash of the poses
            if self.corrections or naming.LEDS not in self.modified or corr.corrections_file(self.prefix).is_file():
                written.append(corr.save_next_to(self.prefix, self.corrections, self.result))
            self.result.save(self.tracking_file)
            written.append(self.tracking_file)
        for name in [n for n in self.objects if n in self.modified]:
            written.append(self.objects[name].save(self.tracking_file, self.rig, self.result))
            if name in self._stored and not self.objects[name].dynamic:  # a dynamic object had this name before
                delete(markedobjects.object_files(self.prefix, name)[2])
        # Transformations after their objects: their headers hold the hash of the object file
        for system, source in ((WORLD, CAMERA_SYSTEM), (ANAT, TRACKING_LEDS)):
            tr = self.scene.fixed.get(system)
            file = naming.transformation_file(self.prefix, source, system)
            changed = system in self.modified or self.made_from.get(system) in self.modified
            if tr is not None and tr.made_from in self.objects and (changed or not file.is_file()):
                written.append(transformations.save(tr, self.tracking_file))
            elif tr is None and system in self.modified and file.is_file():
                if transformations.read(file).made_from in removed:
                    delete(file)
                else:
                    self.notes.append(f"{system} is no longer defined, but {file.name} is still there: remove it by "
                                      f"hand if it is no longer wanted")
        for name in sorted(removed):
            for file in markedobjects.object_files(self.prefix, name):
                delete(file)
        self._stored = set(self.objects)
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
        if fridx in self.corrections:
            lines.append("correction: " + self.correction_text(fridx))
        return lines

    def problem_frames(self):
        """Frame indices that deserve a look: failed, undecided, or flagged as jump. Not those rejected by hand."""
        r = self.result
        bad = (r.status == results.STATUS_FAILED) | (r.status == results.STATUS_AMBIGUOUS) | (
            (r.flags & results.FLAG_JUMP) > 0)
        rejected = [fridx for fridx, c in self.corrections.items() if c.action == corr.REJECT]
        return np.setdiff1d(np.asarray(r.fridx)[bad], rejected)
