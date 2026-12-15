"""Marked objects: named points that were clicked in the videos, and what follows from them.

In terms of coordinate systems, tracking finds the LEDs in the system of the object model ("tracking_leds") and the
transformation tracking_leds -> "camera_system" (the system of the calibration) for every frame. A marked object is a set
of named points that lives in one of these two systems and is either

 * fixed in time: every point is one position, solved from all of its clicks, whatever frames they were made in
   (in tracking_leds, the clicks of many frames are averaged through the poses), or
 * dynamic: every frame with clicks gives its own positions.

Two kinds of object additionally define a coordinate system, as a fixed transformation:

    xyplane   points on a horizontal plane, in camera_system  ->  camera_system -> "world"  (frames.world_from_plane)
    anatomy   eye_left, eye_right, nose, in tracking_leds          ->  tracking_leds -> "anat"        (frames.anatomy_from_eyes_nose)

Points are always stored in the system they were marked in, never in world or anat: those two depend on rules and
manual adjustment, and can change without any click changing.

The LEDs themselves are such an object, too: named points, fixed in time, in tracking_leds. They are only found by
tracking instead of by clicks. The object model (PREFIX_model.yml, objectmodel.py) is therefore stored in the same
format, as an object of kind 'leds' without marks table, and read_points() reads both.

Files, next to the poses (PREFIX_poses.yml) and moved together with them:

    PREFIX_object_NAME.yml          the object: system, points, transformation; refers to the tables
    PREFIX_object_NAME_marks.csv    the clicks: point, fridx, camera, x, y (pixels of the video, 0-based)
    PREFIX_object_NAME_points.csv   dynamic objects only: fridx, point, x, y, z, n_views, pixel_error

All start with a comment header (provenance.py) that names the calibration and, for objects in tracking_leds, the poses.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from multitrackpy import frames, provenance, textio, triangulate

CAMERA_SYSTEM = 'camera_system'
TRACKING_LEDS = 'tracking_leds'
WORLD = 'world'
ANAT = 'anat'

KIND_POINTS = 'points'  # just points
KIND_XYPLANE = 'xyplane'
KIND_ANATOMY = 'anatomy'
ANATOMY_POINTS = ('eye_left', 'eye_right', 'nose')
# Pitch offset of the anatomical system (degrees), by species: what is called forward lies this much above the line
# from the eyes to the nose. The choice is asked for when an anatomy object is created, and stored in its rule.
PITCH_OFFSETS = {'none': 0.0, 'rat': 30.0, 'mouse': 40.0}
PITCH_CUSTOM = 'custom'


def anatomy_rule(pitch_offset='none', degrees=None):
    """Rule of an anatomy object: pitch_offset is one of PITCH_OFFSETS, or 'custom' with the angle in degrees."""
    if pitch_offset == PITCH_CUSTOM:
        if degrees is None or not np.isfinite(degrees):
            raise ValueError("A custom pitch offset needs its angle in degrees")
    elif pitch_offset in PITCH_OFFSETS:
        if degrees is not None and float(degrees) != PITCH_OFFSETS[pitch_offset]:
            raise ValueError(f"Pitch offset '{pitch_offset}' is {PITCH_OFFSETS[pitch_offset]} degrees; use "
                             f"'{PITCH_CUSTOM}' for {degrees}")
        degrees = PITCH_OFFSETS[pitch_offset]
    else:
        raise ValueError(f"Pitch offset is one of {', '.join(PITCH_OFFSETS)}, {PITCH_CUSTOM}; not {pitch_offset!r}")
    return {'pitch_offset': pitch_offset, 'pitch_offset_deg': float(degrees)}

FORMAT = 'multitrackpy-object'


@dataclass
class MarkedObject:
    name: str
    coordinate_system: str  # CAMERA_SYSTEM or TRACKING_LEDS
    dynamic: bool = False
    kind: str = KIND_POINTS
    point_names: list = field(default_factory=list)  # in the order in which the points were created
    rule: dict = field(default_factory=dict)  # options of the kind; anatomy: see anatomy_rule()
    # The clicks, one row each
    click_point: np.ndarray = None  # (m,) index into point_names
    click_fridx: np.ndarray = None  # (m,)
    click_camera: np.ndarray = None  # (m,)
    click_xy: np.ndarray = None  # (m, 2) pixels of the video
    # What follows from the clicks (solve)
    solution: dict = None

    def __post_init__(self):
        if self.coordinate_system not in (CAMERA_SYSTEM, TRACKING_LEDS):
            raise ValueError(f"Objects live in {CAMERA_SYSTEM} or {TRACKING_LEDS}, not in {self.coordinate_system!r}")
        if self.kind not in (KIND_POINTS, KIND_XYPLANE, KIND_ANATOMY):
            raise ValueError(f"Unknown kind of object {self.kind!r}")
        required = {KIND_XYPLANE: (CAMERA_SYSTEM, False), KIND_ANATOMY: (TRACKING_LEDS, False)}.get(self.kind)
        if required is not None and (self.coordinate_system, self.dynamic) != required:
            raise ValueError(f"An object of kind {self.kind} is fixed in time and lives in {required[0]}")
        if self.kind == KIND_ANATOMY:
            self.rule = {**self.rule, **anatomy_rule(self.rule.get('pitch_offset', 'none'),
                                                     self.rule.get('pitch_offset_deg'))}
            self.point_names = list(ANATOMY_POINTS) + [n for n in self.point_names if n not in ANATOMY_POINTS]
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

    # -----------------------------------------------------------------------------------------------------------------
    def solve(self, rig, result=None):
        """Computes the points, and the transformation if the object defines one, from the clicks.

        rig: cameras.CameraRig of the recording. result: the TrackingResult, needed for objects in tracking_leds.
        Fills and returns self.solution:
            fixed objects:   'points' (n_points, 3), NaN if not solved; per point 'n_views', 'ray_distance' and
                             'pixel_error' (rms over its clicks); per click 'click_pixel_error', 'click_used'
            dynamic objects: 'fridx' (k,), 'points' (k, n_points, 3), 'n_views' and 'pixel_error' (k, n_points),
                             and the same per click
            'transformation': None, or {'from', 'to', 'R', 't'} with x_to = R @ x_from + t
            'plane_distance' (xyplane): distance of each point from the fitted plane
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

        solution = {'click_pixel_error': click_error, 'click_used': click_used, 'transformation': None}
        if self.dynamic:
            solution.update(fridx=frame_ids, points=points, n_views=n_views, ray_distance=ray_distance,
                            pixel_error=pixel_error)
        else:
            solution.update(points=points[0], n_views=n_views[0], ray_distance=ray_distance[0],
                            pixel_error=pixel_error[0])
            solved = np.all(np.isfinite(points[0]), axis=1)
            try:
                if self.kind == KIND_XYPLANE and np.count_nonzero(solved) >= 3 and np.all(solved[:2]):
                    frame, plane = frames.world_from_plane(points[0][solved], up=rig.centers.mean(axis=0))
                    solution['transformation'] = {'from': CAMERA_SYSTEM, 'to': WORLD, 'R': frame.R, 't': frame.t}
                    solution['plane_distance'] = np.full(n_points, np.nan)
                    solution['plane_distance'][solved] = plane.distance
                elif self.kind == KIND_ANATOMY and np.all(solved[:3]):
                    frame = frames.anatomy_from_eyes_nose(*points[0][:3], np.deg2rad(self.rule['pitch_offset_deg']))
                    solution['transformation'] = {'from': TRACKING_LEDS, 'to': ANAT, 'R': frame.R, 't': frame.t}
            except ValueError as e:  # points that define no plane or no directions
                solution['problem'] = str(e)
        self.solution = solution
        return solution

    def transformation(self):
        """frames.Frame of the coordinate system that the object defines, None if it defines none (yet)."""
        tr = (self.solution or {}).get('transformation')
        return None if tr is None else frames.Frame(tr['R'], tr['t'])

    # -----------------------------------------------------------------------------------------------------------------
    def save(self, poses_file, rig, result=None):
        """Writes the files of the object next to the pose files (see module docstring), solving it first.

        poses_file: PREFIX_poses.csv or .yml of the result that the object belongs to. Returns the name of the yml.
        """
        self.solve(rig, result)
        sol = self.solution
        yml_file, marks_file, points_file = object_files(poses_file, self.name)
        folder = yml_file.parent
        # Sources: the calibration (as the poses name it), and the poses for objects that are solved through them
        poses_csv = Path(poses_file).with_suffix('.csv')
        poses_header = (result.header if result is not None and result.header else
                        provenance.read_header(poses_csv) if poses_csv.is_file() else None) or {}
        carry = {k: v for k, v in poses_header.items() if k in ('dep-file_calibration', 'dep-hash_calibration')}
        marks_header = provenance.format_header(provenance.make_header(carry=carry, relative_to=folder))
        hashed = {'marks': marks_file}
        if self.coordinate_system == TRACKING_LEDS:
            hashed['poses'] = poses_csv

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
            'rule': self.rule,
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
            info['columns']['points'] = (f'one point per row, in {self.coordinate_system}: fridx, point, x, y, z, n_views '
                                         f'(clicks used), pixel_error (rms over the clicks)')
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
                       'pixel_error': number(sol['pixel_error'][i], 2),
                       **({'plane_distance': number(sol['plane_distance'][i], 4)} if 'plane_distance' in sol else {})}
                for i, name in enumerate(self.point_names)}
        tr = sol['transformation']
        if tr is not None:
            info['transformation'] = {
                'from': tr['from'], 'to': tr['to'], 'time': 'fixed',
                'convention': f"x_{tr['to']} = R @ x_{tr['from']} + t",
                'R': np.round(tr['R'], 10), 't': np.round(tr['t'], 6),
            }
        if 'problem' in sol:
            info['problem'] = sol['problem']
        textio.write_yaml(yml_file, info, header, width=110)
        return yml_file

    @staticmethod
    def load(filename):
        """Reads an object from its yml file (with the clicks from the marks table next to it). The solution is not
        read but computed again with solve(); stored_transformation() gives what the file says."""
        filename = Path(filename)
        info = textio.read_yaml(filename)
        if info.get('format') != FORMAT:
            raise ValueError(f"{filename} does not describe a multitrackpy object")
        obj = MarkedObject(name=info['name'], coordinate_system=info['coordinate_system'],
                           dynamic=info.get('time') == 'dynamic', kind=info.get('kind', KIND_POINTS),
                           point_names=list(info.get('point_names') or []), rule=info.get('rule') or {})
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
    (PREFIX_model.yml), which are an object of kind 'leds' in tracking_leds that was found by tracking instead of
    marking.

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


def stored_transformation(filename):
    """The transformation that an object file defines, as (from, to, frames.Frame), without solving anything. None
    if the file defines none."""
    tr = textio.read_yaml(filename).get('transformation')
    return None if tr is None else (tr['from'], tr['to'], frames.Frame(tr['R'], tr['t']))


def object_files(poses_file, name):
    """(yml, marks table, points table) of the object `name` of the result with this pose file."""
    if not name or any(c in name for c in '/\\ \t\n') or name.startswith('.'):
        raise ValueError(f"Object names are used in file names: no spaces or slashes ({name!r})")
    poses_file = Path(poses_file)
    stem = poses_file.stem
    prefix = stem[:-len('_poses')] if stem.endswith('_poses') else stem
    base = poses_file.with_name(f"{prefix}_object_{name}")
    return (base.with_name(base.name + '.yml'), base.with_name(base.name + '_marks.csv'),
            base.with_name(base.name + '_points.csv'))
