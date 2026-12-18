"""Objects: named points in a coordinate system. Here: those that are marked by clicks in the videos.

Tracking finds the LEDs in their coordinate system (tracking_leds) and, for every frame, the transformation
tracking_leds -> camera_system (the system of the calibration). A marked object is a set of named points that lives
in one of these two systems and is either

 * fixed in time: every point is one position, solved from all of its clicks, whatever frames they were made in
   (in tracking_leds, the clicks of many frames are brought together through the poses), or
 * dynamic: every frame with clicks gives its own positions.

Objects hold points and nothing else. Coordinate systems that follow from an object (xyplane from an xy plane, anat
from eyes and nose) are transformations, in files of their own (transformations.py). The kind of an object says what it is
meant for, and gives it its first points: any points, an xyplane, an anatomy, ... Each kind is a file in kinds/.

The LEDs (kind leds) are an object like the others, fixed in tracking_leds, but found by tracking instead of by clicks and
written by objectmodel.py (with struts, without marks).

Files (see naming.py), all with a comment header that names the calibration and, for objects in tracking_leds, the
poses:

    PREFIX_object_NAME.yml          the object: kind, coordinate system, fixed or dynamic, points
    PREFIX_object_NAME_marks.csv    the clicks: point, fridx, camera, x, y (pixels of the video, 0-based)
    PREFIX_object_NAME_points.csv   dynamic objects only: fridx, time_us or time_frames, point, x, y, z, n_views,
                                    pixel_error

Objects can also come from elsewhere: files need no more than format, coordinate_system and the positions (coords of each
point, or the table of points with fridx, point, x, y, z). Header, clicks, n_views, ray_distance and pixel_error can be
missing. Points without clicks stay where the file has them.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from multitrackpy import kinds, naming, plugins, provenance, textio, triangulate
from multitrackpy.geometry import rms
from multitrackpy.naming import CAMERA_SYSTEM, TRACKING_LEDS
from multitrackpy.objectmodel import KIND_LEDS, OBJECT_FORMAT as FORMAT, OBJECT_FORMATS
from multitrackpy.results import column_descriptions
from multitrackpy.timing import find_frames

KIND_POINTS = 'points'


@dataclass
class MarkedObject:
    name: str
    coordinate_system: str  # CAMERA_SYSTEM or TRACKING_LEDS
    dynamic: bool = False
    kind: str = KIND_POINTS
    point_names: list = field(default_factory=list)  # in the order in which the points were created
    # The clicks, one row each
    click_point: np.ndarray = None  # (m,) index into point_names
    click_fridx: np.ndarray = None  # (m,)
    click_camera: np.ndarray = None  # (m,)
    click_xy: np.ndarray = None  # (m, 2) pixels of the video
    # Positions that do not come from clicks, used where those do not give one: 'points' {point name: (x, y, z)}, and
    # 'from', the file of another recording that they were imported from (import_object), None if they are from the file of
    # the object itself. Dynamic objects: 'points' {point name: (k, 3)}, with the frames in 'fridx' {point name: (k,)}
    given: dict = None
    # What follows from both (solve)
    solution: dict = None
    unit: str = None  # that the file names, None if it was not loaded from one

    def __post_init__(self):
        naming.object_file('x', self.name)  # checks the name
        if self.name == naming.LEDS or self.kind == KIND_LEDS:
            raise ValueError(f"The object '{naming.LEDS}' is the object model, it is not marked")
        if self.coordinate_system not in (CAMERA_SYSTEM, TRACKING_LEDS):
            raise ValueError(f"Objects live in {CAMERA_SYSTEM} or {TRACKING_LEDS}, not in {self.coordinate_system!r}")
        kind = kinds.of(self.kind)
        if kind.LIVES_IN is not None and (self.coordinate_system, self.dynamic) != (kind.LIVES_IN, False):
            raise ValueError(f"An object of kind {self.kind} is fixed in time and lives in {kind.LIVES_IN}")
        self.point_names = list(kind.POINTS) + [n for n in self.point_names if n not in kind.POINTS]
        if self.click_point is None:
            self.click_point, self.click_fridx = np.zeros(0, dtype=int), np.zeros(0, dtype=np.int64)
            self.click_camera, self.click_xy = np.zeros(0, dtype=int), np.zeros((0, 2))

    # -----------------------------------------------------------------------------------------------------------------
    def set_click(self, point, fridx, camera, xy):
        """Sets (or moves) the click of a point in one camera at one frame. New point names are added."""
        if point not in self.point_names:
            self.point_names.append(point)
        i_point = self.point_names.index(point)
        self.remove_click(point, fridx, camera)
        self.click_point = np.append(self.click_point, i_point)
        self.click_fridx = np.append(self.click_fridx, int(fridx))
        self.click_camera = np.append(self.click_camera, int(camera))
        self.click_xy = np.concatenate((self.click_xy, np.asarray(xy, dtype=float).reshape(1, 2)))
        self.solution = None

    def remove_click(self, point, fridx=None, camera=None):
        """Removes the clicks of a point: all, or those of a frame and/or a camera."""
        if point not in self.point_names:
            return
        drop = self.click_point == self.point_names.index(point)
        if fridx is not None:
            drop &= self.click_fridx == fridx
        if camera is not None:
            drop &= self.click_camera == camera
        keep = ~drop
        self.click_point, self.click_fridx = self.click_point[keep], self.click_fridx[keep]
        self.click_camera, self.click_xy = self.click_camera[keep], self.click_xy[keep]
        self.solution = None

    def remove_point(self, point):
        """Removes a point with its clicks. Raises ValueError for points that the kind of the object requires."""
        if point in kinds.of(self.kind).POINTS:
            raise ValueError(f"An object of kind {self.kind} needs the point {point}")
        i_point = self.point_names.index(point)
        self.remove_click(point)
        self.point_names.pop(i_point)
        self.click_point = self.click_point - (self.click_point > i_point)
        if self.given is not None:
            self.given = {**self.given, 'points': {k: v for k, v in self.given['points'].items() if k != point}}

    # -----------------------------------------------------------------------------------------------------------------
    def solve(self, rig, result=None):
        """Computes the points from the clicks; those that have none keep the positions in self.given.

        rig: cameras.CameraRig of the recording. result: the TrackingResult, needed for objects in tracking_leds.
        Fills and returns self.solution:
            fixed objects:   'points' (n_points, 3), NaN if not solved; per point 'n_views', 'ray_distance' and
                             'pixel_error' (rms over its clicks)
            dynamic objects: 'fridx' (k,), 'points' (k, n_points, 3), 'n_views', 'ray_distance' and 'pixel_error'
                             (k, n_points)
            both:            per click 'click_pixel_error' and 'click_used'
        """
        m, n_points = len(self.click_point), len(self.point_names)
        if self.coordinate_system == TRACKING_LEDS:
            if result is None:
                raise ValueError(f"Objects in {TRACKING_LEDS} need the poses")
            R, t = np.full((m, 3, 3), np.nan), np.full((m, 3), np.nan)
            pos = find_frames(result.fridx, self.click_fridx)
            R[pos >= 0], t[pos >= 0] = result.R[pos[pos >= 0]], result.t[pos[pos >= 0]]

        def solve_point(sel):
            if self.coordinate_system == TRACKING_LEDS:
                return triangulate.object_point(rig, self.click_camera[sel], self.click_xy[sel], R[sel], t[sel])
            return triangulate.world_point(rig, self.click_camera[sel], self.click_xy[sel])

        given = {} if self.given is None else {n: p for n, p in self.given['points'].items() if n in self.point_names}
        clicked = frame_ids = np.unique(self.click_fridx) if self.dynamic else np.array([-1])
        if self.dynamic and given:
            frame_ids = np.unique(np.concatenate([clicked] + [self.given['fridx'][name] for name in given]))
        k = len(frame_ids)
        points = np.full((k, n_points, 3), np.nan)
        n_views = np.zeros((k, n_points), dtype=int)
        ray_distance, pixel_error = np.full((k, n_points), np.nan), np.full((k, n_points), np.nan)
        click_error, click_used = np.full(m, np.nan), np.zeros(m, dtype=bool)
        for i_frame, fridx in zip(np.searchsorted(frame_ids, clicked), clicked):
            for i_point in range(n_points):
                sel = self.click_point == i_point
                if self.dynamic:
                    sel &= self.click_fridx == fridx
                if not np.any(sel):
                    continue
                sol = solve_point(sel)
                points[i_frame, i_point], n_views[i_frame, i_point] = sol.point, sol.n_views
                if sol.solved:
                    ray_distance[i_frame, i_point] = rms(sol.ray_distance)
                    pixel_error[i_frame, i_point] = rms(sol.pixel_error)
                    click_error[sel], click_used[sel] = sol.pixel_error, sol.used

        for name, xyz in given.items():
            i_point, xyz = self.point_names.index(name), np.reshape(xyz, (-1, 3))
            rows = np.searchsorted(frame_ids, self.given['fridx'][name]) if self.dynamic else np.array([0])
            fill = ~np.all(np.isfinite(points[rows, i_point]), axis=1)
            points[rows[fill], i_point] = xyz[fill]

        solution = {'click_pixel_error': click_error, 'click_used': click_used}
        if self.dynamic:
            solution.update(fridx=frame_ids, points=points, n_views=n_views, ray_distance=ray_distance,
                            pixel_error=pixel_error)
        else:
            solution.update(points=points[0], n_views=n_views[0], ray_distance=ray_distance[0],
                            pixel_error=pixel_error[0])
        self.solution = solution
        return solution

    # -----------------------------------------------------------------------------------------------------------------
    def save(self, tracking_file, rig, result=None, framemap=None):
        """Writes the files of the object next to the result (see module docstring), solving it first.

        tracking_file: main file of the result that the object belongs to (naming.tracking_file), or any other file
        with its prefix. framemap: timing.FrameMap of the recording, for the times of a dynamic object. Returns the name of
        the yml file of the object.
        """
        self.solve(rig, result)
        sol = self.solution
        prefix = naming.prefix_of(tracking_file)
        yml_file, marks_file, points_file = object_files(prefix, self.name)
        folder = yml_file.parent
        # Sources: the calibration (as the result names it); in tracking_leds, the poses that clicks are solved through, or
        # only the LEDs if there are no clicks
        poses_csv = naming.tracking_file(prefix).with_suffix('.csv')
        poses_header = (result.header if result is not None and result.header else
                        provenance.read_header(poses_csv) if poses_csv.is_file() else None) or {}
        has_clicks, on_leds = len(self.click_point) > 0, self.coordinate_system == TRACKING_LEDS
        has_marks = has_clicks or marks_file.is_file()  # without clicks, only to replace those that were there
        carry = provenance.entries(poses_header, 'calibration')
        marks_header = provenance.format_header(provenance.make_header(carry=carry, relative_to=folder))
        hashed = {'marks': marks_file} if has_marks else {}
        if on_leds and has_clicks:
            hashed['tracking'] = poses_csv
        elif on_leds:
            carry = {**carry, **provenance.entries(poses_header, 'leds')}

        fmt_int, fmt_float = textio.format_int, textio.format_float
        names = np.array(self.point_names, dtype=str)
        if has_marks:
            order = np.lexsort((self.click_camera, self.click_fridx, self.click_point))
            textio.write_table(marks_file, [
                ('point', names[self.click_point[order]] if len(order) else []),
                ('fridx', fmt_int(self.click_fridx[order])), ('camera', fmt_int(self.click_camera[order])),
                ('x', fmt_float(self.click_xy[order, 0], 2)), ('y', fmt_float(self.click_xy[order, 1], 2)),
                ('used', fmt_int(sol['click_used'][order])), ('pixel_error', fmt_float(sol['click_pixel_error'][order], 2)),
            ], marks_header)
        header = provenance.format_header(provenance.make_header(hashed, carry=carry, relative_to=folder))

        info = {
            'format': FORMAT,
            'version': 1,
            'name': self.name,
            'kind': self.kind,
            'coordinate_system': self.coordinate_system,
            **naming.animal_entry(result.model.animal if on_leds else None),
            'time': 'dynamic' if self.dynamic else 'fixed',
            'unit': None if result is None else result.model.unit,
            'point_names': list(self.point_names),
        }
        files, columns = {}, {}
        if has_marks:
            files['marks'] = marks_file.name
            columns['marks'] = {  # one click per row
                'point': 'name of the point',
                'fridx': 'frame index, 0-based',
                'camera': 'camera index, 0-based',
                'x': 'pixel of the video, 0-based',
                'y': 'pixel of the video, 0-based',
                'used': {'description': 'whether the position follows from this click; not if e.g. its frame has no pose',
                         'values': {0: 'unused', 1: 'used'}},
                'pixel_error': 'distance of the reprojected point from the click (px)',
            }
        if self.dynamic:
            files['points'] = points_file.name
            i_frame, i_point = np.nonzero((sol['n_views'] > 0) | np.all(np.isfinite(sol['points']), axis=2))
            fridx = sol['fridx'][i_frame]
            table, time = [('fridx', fmt_int(fridx))], None
            if framemap is not None and framemap.time_unit is not None and np.all(fridx < framemap.n_frames):
                time = f'time_{framemap.time_unit}'
                table.append((time, fmt_int(framemap.times[fridx])))
            table += [('point', names[i_point] if len(i_point) else [])]
            table += [(c, fmt_float(sol['points'][i_frame, i_point, k], 4)) for k, c in enumerate('xyz')]
            columns['points'] = {  # one point per row
                'fridx': 'frame index, 0-based',
                **({} if time is None else column_descriptions([time])),
                'point': 'name of the point',
                **{c: f'position in {self.coordinate_system}, nan if not solved' for c in 'xyz'},
            }
            if has_clicks:
                table += [('n_views', fmt_int(sol['n_views'][i_frame, i_point])),
                          ('pixel_error', fmt_float(sol['pixel_error'][i_frame, i_point], 2))]
                columns['points'].update(n_views='clicks used, 0 if the position does not come from clicks',
                                         pixel_error='rms distance of the reprojected point from the clicks (px)')
            textio.write_table(points_file, table, header)
        if files:
            info.update(files=files, columns=columns)
        if not self.dynamic:
            solved = dict(zip(self.point_names, np.isfinite(sol['ray_distance'])))  # from clicks
            info['points'] = {}
            for i, name in enumerate(self.point_names):
                xyz = sol['points'][i]
                info['points'][name] = {'coords': [round(float(v), 4) for v in xyz] if np.all(np.isfinite(xyz)) else None}
                if solved[name]:
                    info['points'][name].update(
                        n_views=int(sol['n_views'][i]), ray_distance=round(float(sol['ray_distance'][i]), 4),
                        pixel_error=round(float(sol['pixel_error'][i]), 2))
            more = plugins.call(f"Kind {self.kind}", kinds.of(self.kind).info, sol['points']) or {}
            info.update({key: value for key, value in more.items() if key not in info})
            if self.given is not None:  # where it is from, and what clicks have replaced; the others are in points
                replaced = {name: [round(float(v), 4) for v in xyz] for name, xyz in self.given['points'].items()
                            if solved.get(name)}
                given = {**({'from': self.given['from']} if self.given['from'] else {}),
                         **({'points': replaced} if replaced else {})}
                if given:
                    info['given'] = given
        textio.write_yaml(yml_file, info, header, width=110)
        return yml_file

    @staticmethod
    def load(filename):
        """Reads an object from its yml file, with the clicks from the marks table next to it, if it has one. Points with
        clicks are computed again with solve(), the others are `given`; read_points() gives what the file says."""
        filename = Path(filename)
        info = _read_info(filename)
        files = info.get('files') or {}
        has_points = info.get('time') != 'dynamic' or 'points' in files or 'marks' not in files
        data = read_points(filename) if has_points else {'point_names': info.get('point_names') or []}
        obj = MarkedObject(name=info.get('name') or naming.object_name(filename), coordinate_system=info['coordinate_system'],
                           dynamic=info.get('time') == 'dynamic', kind=info.get('kind') or KIND_POINTS,
                           point_names=data['point_names'], unit=info.get('unit'))
        used = np.zeros(0, dtype=bool)
        if 'marks' in files:
            tab = textio.read_table(filename.with_name(files['marks']), ('point',), ('fridx', 'camera', 'x', 'y', 'used'))
            if len(tab['fridx']):
                obj.point_names += [n for n in dict.fromkeys(tab['point'].tolist()) if n not in obj.point_names]
                index = {name: i for i, name in enumerate(obj.point_names)}
                obj.click_point = np.array([index[name] for name in tab['point'].tolist()], dtype=int)
                obj.click_fridx, obj.click_camera = tab['fridx'].astype(np.int64), tab['camera'].astype(int)
                obj.click_xy = np.stack((tab['x'], tab['y']), axis=1)
                used = tab['used'] > 0 if 'used' in tab else np.ones(len(obj.click_point), dtype=bool)
        if has_points:
            obj._take_given(data, info.get('given') or {}, used)
        return obj

    def _take_given(self, data, stored, used):
        """Fills `given`. data: read_points() of the file, stored: its entry `given`, used: (m,) clicks that a position
        in the file comes from."""
        points, frames_of = {str(n): tuple(float(v) for v in xyz) for n, xyz in (stored.get('points') or {}).items()}, {}
        finite = np.all(np.isfinite(data['points']), axis=-1)
        for i, name in enumerate(data['point_names']):
            clicked = used & (self.click_point == self.point_names.index(name))
            if self.dynamic:
                rows = finite[:, i] & ~np.isin(data['fridx'], self.click_fridx[clicked])
                if np.any(rows):
                    points[name], frames_of[name] = data['points'][rows, i], data['fridx'][rows]
            elif finite[i] and not np.any(clicked):
                points.setdefault(name, tuple(float(v) for v in data['points'][i]))
        if points or stored.get('from'):
            self.given = {'from': stored.get('from'), 'points': points, **({'fridx': frames_of} if self.dynamic else {})}


def move_given(given, R, t):
    """MarkedObject.given in another coordinate system: x_to = R @ x_from + t."""
    points = {name: np.asarray(xyz, dtype=float) @ R.T + t for name, xyz in given['points'].items()}
    return {**given, 'points': {name: xyz if xyz.ndim > 1 else tuple(xyz.tolist()) for name, xyz in points.items()}}


def _read_info(filename):
    info = textio.read_yaml(filename)
    if not isinstance(info, dict) or info.get('format') not in OBJECT_FORMATS:
        raise ValueError(f"{filename} does not describe an object (format: {FORMAT})")
    if 'coordinate_system' not in info:
        raise ValueError(f"{filename} does not name its coordinate_system ({CAMERA_SYSTEM} or {TRACKING_LEDS})")
    return info


def read_points(filename):
    """The points of any object file as they are stored, without solving anything: marked objects, the LEDs
    (PREFIX_object_leds.yml), and files from elsewhere (see module docstring).

    Returns a dict: name, kind, coordinate_system, dynamic, unit, point_names, and
        fixed objects:   points (n_points, 3), NaN for points that are not solved
        dynamic objects: fridx (k,) and points (k, n_points, 3), NaN where a point has no position
    """
    filename = Path(filename)
    info = _read_info(filename)
    names = [str(name) for name in info.get('point_names') or []]
    out = {'name': info.get('name') or naming.object_name(filename), 'kind': info.get('kind') or KIND_POINTS,
           'unit': info.get('unit'), 'coordinate_system': info['coordinate_system'],
           'dynamic': info.get('time') == 'dynamic', 'point_names': names}
    if out['dynamic']:
        table = (info.get('files') or {}).get('points')
        if table is None:
            raise ValueError(f"{filename} is dynamic, but does not name the table with its points (files: points)")
        tab = textio.read_table(filename.with_name(table), ('point',), ('fridx', 'x', 'y', 'z'))
        of_row = tab['point'].tolist()
        names += [name for name in dict.fromkeys(of_row) if name not in names]
        out['fridx'] = np.unique(tab['fridx'].astype(np.int64))
        out['points'] = np.full((len(out['fridx']), len(names), 3), np.nan)
        if len(out['fridx']):
            i_frame = np.searchsorted(out['fridx'], tab['fridx'].astype(np.int64))
            index = {name: i for i, name in enumerate(names)}
            out['points'][i_frame, [index[name] for name in of_row]] = np.stack((tab['x'], tab['y'], tab['z']), axis=1)
    else:
        stored = {str(name): point for name, point in (info.get('points') or {}).items()}
        names += [name for name in stored if name not in names]
        out['points'] = np.array([(stored.get(name) or {}).get('coords') or [np.nan] * 3 for name in names],
                                 dtype=float).reshape(len(names), 3)
    return out


def leds_next_to(filename):
    """The file with the LEDs that an object in tracking_leds belongs to. Raises ValueError if it is not there."""
    leds = naming.object_file(naming.prefix_of(filename), naming.LEDS)
    if not leds.is_file():
        raise ValueError(f"{leds.name} is needed next to the object, to compare the LEDs")
    return leds


def compare_leds(filename, result):
    """The LEDs that an object of another recording belongs to ("old") and those of `result` ("new"):
    tracker.ModelComparison. None for objects in camera_system. Raises ValueError if they do not fit to each other."""
    from multitrackpy import tracker
    from multitrackpy.objectmodel import ObjectModel
    if read_points(filename)['coordinate_system'] != TRACKING_LEDS:
        return None
    theirs, ours = ObjectModel.load(leds_next_to(filename)), result.model
    if theirs.unit and ours.unit and theirs.unit != ours.unit:
        raise ValueError(f"The units of the two recordings differ: {theirs.unit} and {ours.unit}")
    comparison = tracker.compare_models(theirs, ours)
    if not comparison.fits:
        raise ValueError("The LEDs of the two recordings do not fit to each other. "
                         + comparison.lines('other recording', 'recording here')[0])
    return comparison


def import_object(filename, result, name=None):
    """An object of another recording, for use with `result`: a MarkedObject with the positions of its points
    (`given`) and without its clicks, which belong to the frames of the other recording.

    Objects in camera_system need the same calibration. Objects in tracking_leds need LEDs that fit to those of this
    result; they are converted if the object models differ in coordinate system or order. Raises ValueError if the
    object cannot be used.
    """
    from multitrackpy.paths import encode_path
    filename = Path(filename)
    data = read_points(filename)
    if data['kind'] == KIND_LEDS:
        raise ValueError("The LEDs are not imported: use multitrackpy.replace_model to track with other LEDs")
    if data['dynamic']:
        raise ValueError(f"{data['name']} is dynamic: its positions belong to the frames of the other recording")
    solved = np.all(np.isfinite(data['points']), axis=1)
    if not np.any(solved):
        raise ValueError(f"{data['name']} has no solved points")
    points = data['points']
    if data['coordinate_system'] == CAMERA_SYSTEM:
        key = 'dep-hash_calibration'
        theirs, ours = (provenance.read_header(filename) or {}).get(key), (result.header or {}).get(key)
        if theirs is None:
            raise ValueError(f"{filename.name} does not say which calibration it belongs to. If it is the one of this "
                             f"recording, put the file next to the result, named PREFIX_object_NAME.yml, and open it again")
        if theirs != ours:
            raise ValueError(f"{data['name']} was marked with another calibration: positions in {CAMERA_SYSTEM} cannot "
                             f"be taken over")
    else:
        leds = compare_leds(filename, result)  # x_theirs = R @ x_ours + t
        if not leds.identical:
            points = (points - leds.t) @ leds.R
    given = {'from': encode_path(filename), 'points': {
        n: tuple(float(v) for v in p) for n, p, ok in zip(data['point_names'], points, solved) if ok}}
    return MarkedObject(name or data['name'], data['coordinate_system'], False, data['kind'], data['point_names'],
                        given=given)


def object_files(prefix, name):
    """(yml, marks table, points table) of the object `name` of the result with this prefix."""
    yml_file = naming.object_file(prefix, name)
    return (yml_file, yml_file.with_name(yml_file.stem + '_marks.csv'),
            yml_file.with_name(yml_file.stem + '_points.csv'))
