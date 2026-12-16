"""Objects: named points in a coordinate system. Here: those that are marked by clicks in the videos.

Tracking finds the LEDs in their coordinate system (tracking_leds) and, for every frame, the transformation
tracking_leds -> camera_system (the system of the calibration). A marked object is a set of named points that lives
in one of these two systems and is either

 * fixed in time: every point is one position, solved from all of its clicks, whatever frames they were made in
   (in tracking_leds, the clicks of many frames are brought together through the poses), or
 * dynamic: every frame with clicks gives its own positions.

Objects hold points and nothing else. Coordinate systems that follow from an object (world from an xy plane, anat
from eyes and nose) are transformations, in files of their own (transformations.py). The kind of an object only
says what it is meant for, and gives it its first points:

    points    any points
    xyplane   points on a horizontal plane, fixed in camera_system
    anatomy   eye_left, eye_right, nose (and further points), fixed in tracking_leds
    rectangle corner0 ... corner3 (and further points), one after the other around it, e.g. a screen: from its upper
              left corner clockwise, as seen from its front. In either system, fixed or dynamic
    leds      the LEDs: an object like the others, fixed in tracking_leds, but found by tracking instead of by clicks
              and written by objectmodel.py (with struts, without marks)

Files (see naming.py), all with a comment header that names the calibration and, for objects in tracking_leds, the
poses:

    PREFIX_object_NAME.yml          the object: kind, coordinate system, fixed or dynamic, points
    PREFIX_object_NAME_marks.csv    the clicks: point, fridx, camera, x, y (pixels of the video, 0-based)
    PREFIX_object_NAME_points.csv   dynamic objects only: fridx, point, x, y, z, n_views, pixel_error
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from multitrackpy import frames, naming, provenance, textio, triangulate
from multitrackpy.naming import CAMERA_SYSTEM, TRACKING_LEDS
from multitrackpy.objectmodel import KIND_LEDS, OBJECT_FORMAT as FORMAT

KIND_POINTS = 'points'
KIND_XYPLANE = 'xyplane'
KIND_ANATOMY = 'anatomy'
KIND_RECTANGLE = 'rectangle'
ANATOMY_POINTS = ('eye_left', 'eye_right', 'nose')
RECTANGLE_POINTS = ('corner0', 'corner1', 'corner2', 'corner3')
KIND_POINT_NAMES = {KIND_ANATOMY: ANATOMY_POINTS, KIND_RECTANGLE: RECTANGLE_POINTS}  # points that a kind always has
# What a kind requires: (coordinate system, dynamic)
_REQUIRED = {KIND_XYPLANE: (CAMERA_SYSTEM, False), KIND_ANATOMY: (TRACKING_LEDS, False)}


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
    # Positions taken over from an object of another recording (import_object), for points that are not solved from
    # clicks: {'from': its file, 'points': {point name: (x, y, z)}}
    given: dict = None
    # What follows from the clicks (solve)
    solution: dict = None

    def __post_init__(self):
        naming.object_file('x', self.name)  # checks the name
        if self.name == naming.LEDS or self.kind == KIND_LEDS:
            raise ValueError(f"The object '{naming.LEDS}' is the object model, it is not marked")
        if self.coordinate_system not in (CAMERA_SYSTEM, TRACKING_LEDS):
            raise ValueError(f"Objects live in {CAMERA_SYSTEM} or {TRACKING_LEDS}, not in {self.coordinate_system!r}")
        if self.kind not in (KIND_POINTS, KIND_XYPLANE, KIND_ANATOMY, KIND_RECTANGLE):
            raise ValueError(f"Unknown kind of object {self.kind!r}")
        if self.kind in _REQUIRED and (self.coordinate_system, self.dynamic) != _REQUIRED[self.kind]:
            raise ValueError(f"An object of kind {self.kind} is fixed in time and lives in {_REQUIRED[self.kind][0]}")
        required = KIND_POINT_NAMES.get(self.kind, ())
        self.point_names = list(required) + [n for n in self.point_names if n not in required]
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
        if point in KIND_POINT_NAMES.get(self.kind, ()):
            raise ValueError(f"An object of kind {self.kind} needs the point {point}")
        i_point = self.point_names.index(point)
        self.remove_click(point)
        self.point_names.pop(i_point)
        self.click_point = self.click_point - (self.click_point > i_point)
        if self.given is not None:
            self.given = {**self.given, 'points': {k: v for k, v in self.given['points'].items() if k != point}}

    # -----------------------------------------------------------------------------------------------------------------
    def solve(self, rig, result=None):
        """Computes the points from the clicks.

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
            if m and len(result.fridx):
                pos = np.searchsorted(result.fridx, self.click_fridx)
                pos[pos >= len(result.fridx)] = 0
                has_frame = result.fridx[pos] == self.click_fridx
                R[has_frame], t[has_frame] = result.R[pos[has_frame]], result.t[pos[has_frame]]

        def solve_point(sel):
            if self.coordinate_system == TRACKING_LEDS:
                return triangulate.object_point(rig, self.click_camera[sel], self.click_xy[sel], R[sel], t[sel])
            return triangulate.world_point(rig, self.click_camera[sel], self.click_xy[sel])

        def rms(values):
            values = values[np.isfinite(values)]
            return float(np.sqrt(np.mean(np.square(values)))) if len(values) else np.nan

        frame_ids = np.unique(self.click_fridx) if self.dynamic else np.array([-1])
        k = len(frame_ids)
        points = np.full((k, n_points, 3), np.nan)
        n_views = np.zeros((k, n_points), dtype=int)
        ray_distance, pixel_error = np.full((k, n_points), np.nan), np.full((k, n_points), np.nan)
        click_error, click_used = np.full(m, np.nan), np.zeros(m, dtype=bool)
        for i_frame, fridx in enumerate(frame_ids):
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

        if self.given is not None and not self.dynamic:
            for i_point, name in enumerate(self.point_names):
                if name in self.given['points'] and not np.all(np.isfinite(points[0, i_point])):
                    points[0, i_point] = self.given['points'][name]

        solution = {'click_pixel_error': click_error, 'click_used': click_used}
        if self.dynamic:
            solution.update(fridx=frame_ids, points=points, n_views=n_views, ray_distance=ray_distance,
                            pixel_error=pixel_error)
        else:
            solution.update(points=points[0], n_views=n_views[0], ray_distance=ray_distance[0],
                            pixel_error=pixel_error[0])
        self.solution = solution
        return solution

    def rectangle(self):
        """The frames.Rectangle fitted to the solved corners of a fixed object of kind rectangle. Raises ValueError
        if they define none (yet)."""
        if self.kind != KIND_RECTANGLE or self.dynamic:
            raise ValueError(f"'{self.name}' is not a fixed rectangle")
        return frames.fit_rectangle(self.solution['points'][:4])  # the corners are always the first points

    # -----------------------------------------------------------------------------------------------------------------
    def save(self, tracking_file, rig, result=None):
        """Writes the files of the object next to the result (see module docstring), solving it first.

        tracking_file: main file of the result that the object belongs to (naming.tracking_file), or any other file
        with its prefix. Returns the name of the yml file of the object.
        """
        self.solve(rig, result)
        sol = self.solution
        prefix = naming.prefix_of(tracking_file)
        yml_file, marks_file, points_file = object_files(prefix, self.name)
        folder = yml_file.parent
        # Sources: the calibration (as the result names it), and the poses for objects that are solved through them
        poses_csv = naming.tracking_file(prefix).with_suffix('.csv')
        poses_header = (result.header if result is not None and result.header else
                        provenance.read_header(poses_csv) if poses_csv.is_file() else None) or {}
        carry = {k: v for k, v in poses_header.items() if k in ('dep-file_calibration', 'dep-hash_calibration')}
        marks_header = provenance.format_header(provenance.make_header(carry=carry, relative_to=folder))
        hashed = {'marks': marks_file}
        if self.coordinate_system == TRACKING_LEDS:
            hashed['tracking'] = poses_csv

        fmt_int, fmt_float = textio.format_int, textio.format_float
        names = np.array(self.point_names, dtype=str)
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
            'time': 'dynamic' if self.dynamic else 'fixed',
            'unit': None if result is None else result.model.unit,
            'point_names': list(self.point_names),
            'files': {'marks': marks_file.name},
            'columns': {
                'marks': 'one click per row: point, fridx (0-based), camera (0-based), x and y (pixels of the video, '
                         '0-based), used (0: not in the solution, e.g. no pose at this frame), pixel_error '
                         '(distance of the reprojected point from the click)',
            },
        }
        if self.dynamic:
            info['files']['points'] = points_file.name
            info['columns']['points'] = (f'one point per row, in {self.coordinate_system}: fridx, point, x, y, z, '
                                         f'n_views (clicks used), pixel_error (rms over the clicks)')
            i_frame, i_point = np.nonzero(sol['n_views'] > 0)
            textio.write_table(points_file, [
                ('fridx', fmt_int(sol['fridx'][i_frame])), ('point', names[i_point] if len(i_point) else []),
                *[(c, fmt_float(sol['points'][i_frame, i_point, k], 4)) for k, c in enumerate('xyz')],
                ('n_views', fmt_int(sol['n_views'][i_frame, i_point])),
                ('pixel_error', fmt_float(sol['pixel_error'][i_frame, i_point], 2)),
            ], header)
        else:
            def number(value, digits):
                return None if not np.isfinite(value) else round(float(value), digits)
            info['points'] = {
                name: {'coords': None if not np.all(np.isfinite(sol['points'][i])) else
                       [round(float(v), 4) for v in sol['points'][i]],
                       'n_views': int(sol['n_views'][i]), 'ray_distance': number(sol['ray_distance'][i], 4),
                       'pixel_error': number(sol['pixel_error'][i], 2)}
                for i, name in enumerate(self.point_names)}
            if self.kind == KIND_RECTANGLE:
                try:
                    r = self.rectangle()
                    info['rectangle'] = {  # fitted to the corners: exactly rectangular, and complete if one is missing
                        'corners': [[round(float(v), 4) for v in xyz] for xyz in r.corners],
                        'width': round(r.width, 4), 'height': round(r.height, 4),
                        'max_distance': round(float(np.nanmax(r.distance)), 4)}
                except ValueError:
                    info['rectangle'] = None
            if self.given is not None:  # used for points that have no position from clicks (n_views 0)
                info['given'] = {'from': self.given['from'], 'points': {
                    name: [round(float(v), 4) for v in xyz] for name, xyz in self.given['points'].items()}}
        textio.write_yaml(yml_file, info, header, width=110)
        return yml_file

    @staticmethod
    def load(filename):
        """Reads a marked object from its yml file, with the clicks from the marks table next to it. The points are
        not read but computed again with solve(); read_points() gives what the file says."""
        filename = Path(filename)
        info = textio.read_yaml(filename)
        if info.get('format') != FORMAT or 'marks' not in (info.get('files') or {}):
            raise ValueError(f"{filename} does not describe a marked object of multitrackpy")
        obj = MarkedObject(name=info['name'], coordinate_system=info['coordinate_system'],
                           dynamic=info.get('time') == 'dynamic', kind=info.get('kind', KIND_POINTS),
                           point_names=list(info.get('point_names') or []), given=info.get('given'))
        tab = textio.read_table(filename.with_name(info['files']['marks']), text_columns=('point',))
        if len(tab['fridx']):
            for name in tab['point']:
                if name not in obj.point_names:
                    obj.point_names.append(str(name))
            obj.click_point = np.array([obj.point_names.index(name) for name in tab['point']], dtype=int)
            obj.click_fridx, obj.click_camera = tab['fridx'].astype(np.int64), tab['camera'].astype(int)
            obj.click_xy = np.stack((tab['x'], tab['y']), axis=1)
        return obj


def read_points(filename):
    """The points of any object file as they are stored, without solving anything: marked objects, and the LEDs
    (PREFIX_object_leds.yml).

    Returns a dict: name, kind, coordinate_system, dynamic, unit, point_names, and
        fixed objects:   points (n_points, 3), NaN for points that are not solved
        dynamic objects: fridx (k,) and points (k, n_points, 3), NaN where a point has no position
    """
    filename = Path(filename)
    info = textio.read_yaml(filename)
    if info.get('format') != FORMAT:
        raise ValueError(f"{filename} does not describe a multitrackpy object")
    names = [str(name) for name in info.get('point_names') or []]
    out = {'name': info.get('name'), 'kind': info.get('kind', KIND_POINTS), 'unit': info.get('unit'),
           'coordinate_system': info['coordinate_system'], 'dynamic': info.get('time') == 'dynamic',
           'point_names': names}
    if out['dynamic']:
        tab = textio.read_table(filename.with_name(info['files']['points']), text_columns=('point',))
        out['fridx'] = np.unique(tab['fridx'].astype(np.int64))
        out['points'] = np.full((len(out['fridx']), len(names), 3), np.nan)
        if len(out['fridx']):
            i_frame = np.searchsorted(out['fridx'], tab['fridx'].astype(np.int64))
            i_point = np.array([names.index(name) for name in tab['point']])
            out['points'][i_frame, i_point] = np.stack((tab['x'], tab['y'], tab['z']), axis=1)
    else:
        stored = info.get('points') or {}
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
        if theirs is None or theirs != ours:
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
