"""Marking objects in an open result (markedobjects.py), and the coordinate systems made from them (kinds/): xyplane, anat."""
from functools import partial

import numpy as np

from multitrackpy import kinds, markedobjects, naming, transformations, triangulate
from multitrackpy.geometry import rms
from multitrackpy.naming import CAMERA_SYSTEM, TRACKING_LEDS
from multitrackpy.paths import decode_path


class Marking:
    """Part of a session.Session. Attributes:

    objects     name -> markedobjects.MarkedObject (solved), without the LEDs
    made_from   coordinate system, e.g. 'xyplane' -> name of the object that it is made from
    options     kind of object -> value of its kinds.Option: (name, number), e.g. 'anatomy' -> ('rat', 30.0)
    """

    def __init__(self, session):
        self.session, self.objects, self.made_from = session, {}, {}
        self.options = {name: k.OPTION.value() for name, k in kinds.available().items() if k.OPTION is not None}
        prefix = session.prefix
        for file in sorted(prefix.parent.glob(f"{prefix.name}_object_*.yml")):
            if naming.prefix_of(file) == prefix and naming.object_name(file) != naming.LEDS:
                self._load(file, self._load_object)
        for system, source in kinds.sources().items():
            file = naming.transformation_file(prefix, source, system)
            if file.is_file():
                self._load(file, self._load_transformation)
            else:  # an object from elsewhere comes without: save() writes it, but there is nothing that has to be saved
                defining = [name for name, obj in self.objects.items() if kinds.of(obj.kind).DEFINES == system]
                if defining:
                    self.made_from[system] = defining[0]
                    self._update_system(system)
                    session.modified.discard(system)
        self._stored = set(self.objects)  # names of objects that have files

    def _load(self, file, load):
        try:
            load(file)
        except Exception as e:  # a broken file should not keep the result from opening
            self.session.notes.append(f"{file.name} could not be read: {e}")

    def _load_object(self, file):
        obj, unit = markedobjects.MarkedObject.load(file), self.session.result.model.unit
        if obj.given is not None and obj.unit and unit and obj.unit != unit:
            raise ValueError(f"its positions are in {obj.unit}, those of the recording in {unit}")
        obj.solve(self.session.rig, self.session.result)
        self.objects[obj.name] = obj
        self.session.scene.set_object(obj)
        if obj.kind not in kinds.available():
            self.session.notes.append(f"{file.name} is of kind '{obj.kind}', which is not known here: it is shown as points")

    def _load_transformation(self, file):
        tr = transformations.read(file)
        self.session.scene.set_transformation(tr)
        if tr.made_from in self.objects:
            self.made_from[tr.target] = tr.made_from
        self._take_options(tr)

    def _take_options(self, tr):
        """Options of the kinds that a transformation can be made with: as they are in its rule."""
        for name, kind in kinds.available().items():
            if kind.DEFINES == tr.target and kind.OPTION is not None:
                self.options[name] = kind.OPTION.from_rule(tr.rule) or self.options[name]

    # -----------------------------------------------------------------------------------------------------------------
    # Objects
    def add_object(self, name, coordinate_system=CAMERA_SYSTEM, dynamic=False, kind=markedobjects.KIND_POINTS,
                   point_names=()):
        """A new marked object without clicks. Raises ValueError for names that cannot be used."""
        if name in self.session.scene.objects:
            raise ValueError(f"There is an object '{name}' already")
        if kind not in kinds.available():
            raise ValueError(f"Unknown kind of object {kind!r}")
        obj = markedobjects.MarkedObject(name, coordinate_system, dynamic, kind, list(point_names))
        self._remember(name)
        self.objects[name] = obj
        self._resolve(name)
        return obj

    def check_import(self, file, name=None):
        """What import_object() would add, and how the LEDs of the two recordings differ (tracker.ModelComparison, None
        for objects in camera_system). Changes nothing. Raises ValueError if importing is not possible."""
        file = decode_path(file)
        obj = markedobjects.import_object(file, self.session.result, name)
        if obj.name in self.session.scene.objects:
            raise ValueError(f"There is an object '{obj.name}' already")
        return obj, markedobjects.compare_leds(file, self.session.result)

    def import_object(self, file, name=None):
        """Takes over an object of another recording (markedobjects.import_object). If a coordinate system follows from it
        that is not there yet, the option (the pitch offset of anat) comes along. Raises ValueError if that is not possible."""
        file = decode_path(file)
        obj, _ = self.check_import(file, name)
        self._remember(obj.name)
        kind = kinds.of(obj.kind)
        if kind.DEFINES is not None and kind.DEFINES not in self.made_from:
            theirs = naming.transformation_file(naming.prefix_of(file), kind.LIVES_IN, kind.DEFINES)
            if theirs.is_file():
                self._take_options(transformations.read(theirs))
        self.objects[obj.name] = obj
        self._resolve(obj.name)
        return obj

    def has_files(self, name):
        """Whether an object has files, which save() deletes if the object was removed."""
        return name in self._stored

    def remove_object(self, name):
        """Removes an object. If a coordinate system was made from it, another object that defines it takes over, if there
        is one. save() deletes the files of the object."""
        self._remember(name)
        self._drop(name)
        for system, source in list(self.made_from.items()):
            if source == name:
                del self.made_from[system]
                others = [n for n, obj in self.objects.items() if kinds.of(obj.kind).DEFINES == system]
                if others:
                    self.made_from[system] = others[0]
                self._update_system(system)

    def _drop(self, name):
        del self.objects[name]
        self.session.scene.remove_object(name)
        (self.session.modified.add if name in self._stored else self.session.modified.discard)(name)

    def remove_point(self, name, point):
        """Removes a point of an object with its clicks. Raises ValueError if the object needs it."""
        state = self._state(name)
        self.objects[name].remove_point(point)
        self._remember(name, state)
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

    def _resolve(self, name):
        """Solves an object again and updates what follows from it."""
        obj = self.objects[name]
        obj.solve(self.session.rig, self.session.result)
        self.session.scene.set_object(obj)
        self.session.modified.add(name)
        system = kinds.of(obj.kind).DEFINES
        if system is not None:
            self.made_from.setdefault(system, name)
            if self.made_from[system] == name:
                self._update_system(system)

    def poses_changed(self):
        """Objects that were marked on the moving head follow from the poses; those without clicks only from the LEDs."""
        for name, obj in self.objects.items():
            if obj.coordinate_system == TRACKING_LEDS and (
                    len(obj.click_point) or naming.LEDS in self.session.modified):
                self._resolve(name)

    def given_on_leds(self):
        """Positions of the objects in tracking_leds that do not come from clicks: name -> MarkedObject.given."""
        return {name: obj.given for name, obj in self.objects.items() if obj.coordinate_system == TRACKING_LEDS}

    # -----------------------------------------------------------------------------------------------------------------
    # Coordinate systems made from objects
    def set_option(self, kind, name, number=None, undoable=True):
        """Sets what the rule of a kind needs to know, for an anatomy the pitch offset of anat: 'none', 'rat', 'mouse', or
        'custom' with the angle in degrees."""
        value, system = kinds.of(kind).OPTION.value(name, number), kinds.of(kind).DEFINES
        if undoable and system in self.made_from:
            self._remember(self.made_from[system])
        self.options[kind] = value
        self._update_system(system)
        self.session.modified.add(system)

    def _make_system(self, system):
        """The transformation into a system, from its object. Raises ValueError if that is not possible (yet)."""
        obj = self.objects.get(self.made_from.get(system))
        if obj is None:
            names = [name for name, kind in kinds.available().items() if kind.DEFINES == system]
            raise ValueError(f"{system} needs an object of kind {' or '.join(names)}")
        return transformations.from_object(obj, self.session.rig, *self.options.get(obj.kind, ()))

    def _update_system(self, system):
        """Makes a system again from its object; it is not defined if that is not possible (yet)."""
        try:
            tr = self._make_system(system)
        except ValueError:
            tr = None
        if tr is not None or system in self.session.scene.fixed:
            self.session.scene.set_transformation(tr, system)
            self.session.modified.add(system)

    def system_problem(self, system):
        """Why a system is not defined, as text; None if it is."""
        if system not in self.session.scene.fixed:
            try:
                self._make_system(system)
            except ValueError as e:
                return str(e)
        return None

    # -----------------------------------------------------------------------------------------------------------------
    # Undo
    def _remember(self, name, state=None):
        """Before an object is changed, or after it with the _state() before."""
        self.session.history.add(name, state or self._state(name), partial(self._state, name),
                                 partial(self._set_state, name))

    def _state(self, name):
        """(content of an object, None if there is none; order of all objects; made_from; options)"""
        obj = self.objects.get(name)
        content = None if obj is None else (
            (obj.coordinate_system, obj.dynamic, obj.kind),
            {'point_names': list(obj.point_names), 'given': obj.given,
             **{key: getattr(obj, key).copy() for key in ('click_point', 'click_fridx', 'click_camera', 'click_xy')}})
        return content, list(self.objects), dict(self.made_from), dict(self.options)

    def _set_state(self, name, content, order, made_from, options):
        session, old_from, old_options = self.session, self.made_from, self.options
        self.made_from, self.options = dict(made_from), dict(options)
        if content is None:
            self._drop(name)
        else:
            what, values = content
            obj = self.objects.get(name)
            if obj is None or (obj.coordinate_system, obj.dynamic, obj.kind) != what:
                obj = self.objects[name] = markedobjects.MarkedObject(name, *what)
            for key, value in values.items():
                setattr(obj, key, value)
            obj.solve(session.rig, session.result)
            session.scene.set_object(obj)
            session.modified.add(name)
        self.objects = {n: self.objects[n] for n in order if n in self.objects}
        session.scene.order_objects([naming.LEDS] + order)
        changed = {kinds.of(kind).DEFINES for kind, value in options.items() if value != old_options[kind]}
        for system in kinds.sources():
            if name in (made_from.get(system), old_from.get(system)) or system in changed:
                self._update_system(system)

    # -----------------------------------------------------------------------------------------------------------------
    # What is shown of it
    def point_table(self, name):
        """Per point of an object: (name, clicks, views used, pixel error (rms), solved)."""
        obj = self.objects[name]
        sol = obj.solution
        rows = []
        for i, point in enumerate(obj.point_names):
            clicks = obj.click_point == i
            solved = bool(np.any(np.isfinite(np.asarray(sol['points'])[..., i, 0])))
            rows.append((point, int(np.count_nonzero(clicks)), int(np.count_nonzero(sol['click_used'][clicks])),
                         rms(sol['click_pixel_error'][clicks]), solved))
        return rows

    @staticmethod
    def one_click_per_camera(obj):
        """Whether an object stands still in the videos: a click is then valid in every frame of its camera."""
        return not obj.dynamic and obj.coordinate_system == CAMERA_SYSTEM

    def _clicks_in_view(self, obj, fridx, i_cam):
        """Positions of the clicks of an object that belong into the view of a camera at a frame."""
        return np.flatnonzero((obj.click_camera == i_cam) & (
            self.one_click_per_camera(obj) | (obj.click_fridx == fridx)))

    def clicks_in_view(self, name, fridx, i_cam):
        """The clicks of an object that belong into the view of a camera at a frame: (point index, xy, pixel
        error)."""
        obj = self.objects[name]
        sel = self._clicks_in_view(obj, fridx, i_cam)
        return obj.click_point[sel], obj.click_xy[sel], obj.solution['click_pixel_error'][sel]

    def click_at(self, name, fridx, i_cam, xy, max_distance):
        """(point name, frame) of the click of an object that is shown closest to a pixel position in a view, None
        if there is none within max_distance (pixels)."""
        obj = self.objects[name]
        sel = self._clicks_in_view(obj, fridx, i_cam)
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
        obj, r = self.objects[name], self.session.result
        if point not in obj.point_names:
            return []
        sel = np.flatnonzero(obj.click_point == obj.point_names.index(point))
        if obj.dynamic:
            sel = sel[obj.click_fridx[sel] == fridx]
        distance, now = self.session.scene.camera_distance(), r.index(fridx)
        lines = []
        for k in sel[-max_lines:]:
            ray = triangulate.ray_points(self.session.rig, obj.click_camera[k], obj.click_xy[k], 0.3 * distance,
                                         1.8 * distance)
            if obj.coordinate_system == TRACKING_LEDS and obj.click_fridx[k] != fridx:
                then = r.index(int(obj.click_fridx[k]))
                if then is None or now is None:
                    continue
                ray = (ray - r.t[then]) @ r.R[then] @ r.R[now].T + r.t[now]  # into tracking_leds, and back at this frame
                if not np.all(np.isfinite(ray)):
                    continue
            lines.append((int(obj.click_camera[k]), ray))
        return lines

    # -----------------------------------------------------------------------------------------------------------------
    def save(self):
        """Writes the objects that were changed and the transformations made from them; deletes the files of those
        that were removed. Returns the files written."""
        session, modified, written = self.session, self.session.modified, []
        removed = self._stored - set(self.objects)
        for name in [n for n in self.objects if n in modified]:
            written.append(self.objects[name].save(session.tracking_file, session.rig, session.result, session.framemap))
            if name in self._stored and not self.objects[name].dynamic:  # a dynamic object had this name before
                session.delete(markedobjects.object_files(session.prefix, name)[2])
        # Transformations after their objects: their headers hold the hash of the object file
        for system, source in kinds.sources().items():
            tr = session.scene.fixed.get(system)
            file = naming.transformation_file(session.prefix, source, system)
            changed = system in modified or self.made_from.get(system) in modified
            if tr is not None and tr.made_from in self.objects and (changed or not file.is_file()):
                written.append(transformations.save(tr, session.tracking_file, session.result.model.animal))
            elif tr is None and system in modified and file.is_file():
                if transformations.read(file).made_from in removed:
                    session.delete(file)
                else:
                    session.notes.append(f"{system} is no longer defined, but {file.name} is still there: remove it by "
                                         f"hand if it is no longer wanted")
        for name in sorted(removed):
            for file in markedobjects.object_files(session.prefix, name):
                session.delete(file)
        self._stored = set(self.objects)
        return written
