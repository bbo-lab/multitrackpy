"""What can be shown of a result, as geometry in any of its coordinate systems. No drawing happens here: the 3d view
draws what geometry() returns, the video views project it with the calibration first (base: camera_system).

Things that can be shown (keys):

    ('object', NAME)              the points of an object at a frame (LEDs with struts, an xy plane with a rectangle)
    ('object_trajectory', NAME)   the paths of its points over a range of frames
    ('system', NAME)              a coordinate system: three axes from its origin, x y z in red green blue
    ('system_trajectory', NAME)   the path of its origin
    ('cameras', 'positions')      camera centres with their viewing direction
    ('cameras', 'fields_of_view') viewing pyramids

geometry() returns a list of primitives, dicts with 'kind':

    points     xyz (n, 3), labels (n)
    segments   xyz (m, 2, 3), colors: None or (m) of 'x' / 'y' / 'z' (axes)
    polyline   xyz (k, 3), fridx (k)      NaN rows are gaps
    polygon    xyz (k, 3)                 a flat, filled area
"""
from dataclasses import dataclass

import numpy as np

from multitrackpy import transformations as tf
from multitrackpy.frames import fit_rectangle
from multitrackpy.naming import ANAT, CAMERA_SYSTEM, LEDS, TRACKING_LEDS, WORLD

SYSTEMS = (CAMERA_SYSTEM, WORLD, TRACKING_LEDS, ANAT)
OBJECT, OBJECT_TRAJECTORY, SYSTEM, SYSTEM_TRAJECTORY, CAMERAS = (
    'object', 'object_trajectory', 'system', 'system_trajectory', 'cameras')
POSITIONS, FIELDS_OF_VIEW = 'positions', 'fields_of_view'


@dataclass
class Item:
    key: tuple  # (what, name), see module docstring
    label: str
    group: str  # 'Objects', 'Coordinate systems', 'Cameras'
    parent: tuple = None  # key of the row that this one is a child of (trajectories)
    in_videos: bool = True  # can be projected into the videos


def object_data(obj, struts=None):
    """What the scene needs of an object: from a markedobjects.MarkedObject (solved), an objectmodel.ObjectModel, or
    the dict of markedobjects.read_points (returned as it is)."""
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, 'space_coords'):  # the object model
        return {'name': LEDS, 'kind': 'leds', 'coordinate_system': TRACKING_LEDS, 'dynamic': False,
                'point_names': list(obj.led_names), 'points': np.asarray(obj.space_coords, dtype=float),
                'struts': [list(s) for s in obj.struts or []]}
    data = {'name': obj.name, 'kind': obj.kind, 'coordinate_system': obj.coordinate_system, 'dynamic': obj.dynamic,
            'point_names': list(obj.point_names)}
    n = len(obj.point_names)
    if obj.solution is None:
        data['points'] = np.full((0, n, 3) if obj.dynamic else (n, 3), np.nan)
        if obj.dynamic:
            data['fridx'] = np.zeros(0, dtype=np.int64)
    else:
        data['points'] = obj.solution['points']
        if obj.dynamic:
            data['fridx'] = obj.solution['fridx']
    return data


class Scene:
    """rig: cameras.CameraRig. result: results.TrackingResult or None. objects: list of object_data() dicts (the
    LEDs of the result are added). transformations: the fixed ones (transformations.Transformation).
    image_sizes: (n_cams, 2) width and height of the videos, for the fields of view."""

    def __init__(self, rig, result=None, objects=(), transformations=(), image_sizes=None):
        self.rig, self.result = rig, result
        self.image_sizes = None if image_sizes is None else np.asarray(image_sizes, dtype=float)
        self.objects, self.fixed = {}, {}
        if result is not None:
            self.objects[LEDS] = object_data(result.model)
        for obj in objects:
            self.set_object(obj)
        for tr in transformations:
            self.set_transformation(tr)
        self._chains = {}

    # -----------------------------------------------------------------------------------------------------------------
    def set_object(self, obj):
        data = object_data(obj)
        self.objects[data['name']] = data

    def remove_object(self, name):
        self.objects.pop(name, None)

    def order_objects(self, names):
        """Puts the objects into this order (it is the one of the scene list and of the colours)."""
        order = [n for n in names if n in self.objects]
        self.objects = {n: self.objects[n] for n in order + [n for n in self.objects if n not in order]}

    def set_transformation(self, tr, target=None):
        """Sets a fixed transformation; tr None removes the one into `target`."""
        self._chains = {}
        if tr is None:
            self.fixed.pop(target, None)
        else:
            self.fixed[tr.target] = tr

    def poses_changed(self):
        """To call when poses of the result were changed."""
        self._chains = {}

    def _known(self):
        known = list(self.fixed.values())
        if self.result is not None:
            known.append(tf.Transformation(TRACKING_LEDS, CAMERA_SYSTEM, self.result.R, self.result.t,
                                           fridx=np.asarray(self.result.fridx)))
        return known

    def systems(self):
        """The coordinate systems that are defined."""
        return [s for s in SYSTEMS if self.transformation(s, CAMERA_SYSTEM) is not None]

    def transformation(self, source, target):
        """source -> target (transformations.Transformation), None if one of them is not defined."""
        if (source, target) not in self._chains:
            try:
                self._chains[(source, target)] = tf.chain(self._known(), source, target)
            except ValueError:
                self._chains[(source, target)] = None
        return self._chains[(source, target)]

    def moves(self, system, base):
        """Whether something fixed in `system` moves in `base`."""
        tr = self.transformation(system, base)
        return tr is not None and tr.dynamic

    def _index(self, fridx):
        """Positions of frames in the result, -1 where it has none."""
        frames = np.asarray(self.result.fridx)
        fridx = np.atleast_1d(np.asarray(fridx, dtype=np.int64))
        pos = np.clip(np.searchsorted(frames, fridx), 0, max(len(frames) - 1, 0))
        return np.where(frames[pos] == fridx, pos, -1) if len(frames) else np.full(len(fridx), -1)

    def _at(self, tr, fridx):
        """(R (k, 3, 3), t (k, 3)) of a transformation at frames (k,), NaN where it has none."""
        fridx = np.atleast_1d(fridx)
        if not tr.dynamic:
            return np.broadcast_to(tr.R, (len(fridx), 3, 3)), np.broadcast_to(tr.t, (len(fridx), 3))
        pos = self._index(fridx)
        R, t = tr.R[np.maximum(pos, 0)].copy(), tr.t[np.maximum(pos, 0)].copy()
        R[pos < 0], t[pos < 0] = np.nan, np.nan
        return R, t

    def _object_points(self, data, fridx):
        """Points (k, n_points, 3) of an object at frames (k,), in its own coordinate system."""
        fridx = np.atleast_1d(fridx)
        n = len(data['point_names'])
        if not data['dynamic']:
            return np.broadcast_to(np.asarray(data['points'], dtype=float).reshape(n, 3), (len(fridx), n, 3))
        out = np.full((len(fridx), n, 3), np.nan)
        frames = np.asarray(data.get('fridx', []), dtype=np.int64)
        if len(frames):
            pos = np.clip(np.searchsorted(frames, fridx), 0, len(frames) - 1)
            has = frames[pos] == fridx
            out[has] = np.asarray(data['points'])[pos[has]]
        return out

    def points_in(self, name, base, fridx):
        """Points (k, n_points, 3) of the object `name` at frames (k,) in `base`. None if base is not defined."""
        data = self.objects[name]
        tr = self.transformation(data['coordinate_system'], base)
        if tr is None:
            return None
        R, t = self._at(tr, fridx)
        return np.einsum('kij,kpj->kpi', R, self._object_points(data, fridx)) + t[:, None, :]

    # -----------------------------------------------------------------------------------------------------------------
    def items(self):
        """All things that can be shown, in the order of the scene list."""
        out = []
        for name, data in self.objects.items():
            out.append(Item((OBJECT, name), name, 'Objects'))
            out.append(Item((OBJECT_TRAJECTORY, name), 'trajectory', 'Objects', parent=(OBJECT, name)))
        for system in SYSTEMS:
            out.append(Item((SYSTEM, system), system, 'Coordinate systems'))
            if system in (TRACKING_LEDS, ANAT):
                out.append(Item((SYSTEM_TRAJECTORY, system), 'origin trajectory', 'Coordinate systems',
                                parent=(SYSTEM, system)))
        out.append(Item((CAMERAS, POSITIONS), 'positions', 'Cameras', in_videos=False))
        out.append(Item((CAMERAS, FIELDS_OF_VIEW), 'fields of view', 'Cameras', in_videos=False))
        return out

    def available(self, key, base=CAMERA_SYSTEM):
        """Whether there is something to show for this key in this base system."""
        what, name = key
        if self.transformation(base, CAMERA_SYSTEM) is None:
            return False
        if what in (OBJECT, OBJECT_TRAJECTORY):
            data = self.objects.get(name)
            if data is None or self.transformation(data['coordinate_system'], base) is None:
                return False
            return what == OBJECT or data['dynamic'] or self.moves(data['coordinate_system'], base)
        if what in (SYSTEM, SYSTEM_TRAJECTORY):
            return self.transformation(name, base) is not None and (what == SYSTEM or self.moves(name, base))
        return True

    def frame_range(self):
        """(first, last) frame of the result, or of the dynamic objects if there is none."""
        frames = [np.asarray(self.result.fridx)] if self.result is not None and len(self.result.fridx) else []
        frames += [np.asarray(d['fridx']) for d in self.objects.values() if d['dynamic'] and len(d.get('fridx', []))]
        return (0, 0) if not frames else (int(min(f.min() for f in frames)), int(max(f.max() for f in frames)))

    def _trajectory_frames(self, fridx, window, max_points, frames=None):
        """Frames of a trajectory: all (window None) or those within +- window of fridx; at most max_points."""
        if frames is None:
            first, last = self.frame_range()
            frames = np.arange(first, last + 1)
        if window is not None:
            frames = frames[(frames >= fridx - window) & (frames <= fridx + window)]
        step = max(1, int(np.ceil(len(frames) / max_points)))
        return frames[::step]

    def size(self):
        """A length that fits the scene, for axes and markers: the extent of the LEDs, or of the cameras."""
        leds = self.objects.get(LEDS)
        if leds is not None and len(leds['points']) > 1:
            return float(np.linalg.norm(np.ptp(leds['points'], axis=0)))
        return 0.1 * float(np.linalg.norm(np.ptp(self.rig.centers, axis=0))) or 1.0

    def geometry(self, key, base=CAMERA_SYSTEM, fridx=0, window=None, max_points=4000, axis_length=None,
                 fov_distance=None):
        """Primitives (see module docstring) of one thing in the coordinate system `base` at frame fridx.

        window: trajectories only: frames before and after fridx (None: the whole recording).
        max_points: trajectories are decimated to this number of positions.
        axis_length: length of the axes of coordinate systems (default: size()).
        fov_distance: length of the viewing pyramids (default: to the mean position of what was tracked).
        Returns [] if there is nothing to show (not defined, or no pose at this frame).
        """
        if not self.available(key, base):
            return []
        what, name = key
        if what == OBJECT:
            return self._object(name, base, fridx)
        if what == OBJECT_TRAJECTORY:
            data = self.objects[name]
            own = np.asarray(data['fridx']) if data['dynamic'] else None
            frames = self._trajectory_frames(fridx, window, max_points, own)
            if len(frames) == 0:
                return []
            xyz = self.points_in(name, base, frames)
            return [{'kind': 'polyline', 'xyz': xyz[:, i], 'fridx': frames, 'label': label}
                    for i, label in enumerate(data['point_names']) if np.any(np.isfinite(xyz[:, i, 0]))]
        if what == SYSTEM:
            R, t = self._at(self.transformation(name, base), fridx)
            if not np.all(np.isfinite(t[0])):
                return []
            length = self.size() if axis_length is None else axis_length
            ends = t[0] + length * R[0].T  # rows: the axes of the system in base
            return [{'kind': 'segments', 'xyz': np.stack((np.broadcast_to(t[0], (3, 3)), ends), axis=1),
                     'colors': ['x', 'y', 'z']},
                    {'kind': 'points', 'xyz': t[:1], 'labels': [name]}]
        if what == SYSTEM_TRAJECTORY:
            frames = self._trajectory_frames(fridx, window, max_points)
            if len(frames) == 0:
                return []
            return [{'kind': 'polyline', 'xyz': self._at(self.transformation(name, base), frames)[1],
                     'fridx': frames, 'label': name}]
        return self._cameras(name, base, fridx, fov_distance)

    def _object(self, name, base, fridx):
        data = self.objects[name]
        xyz = self.points_in(name, base, fridx)[0]
        ok = np.all(np.isfinite(xyz), axis=1)
        if not np.any(ok):
            return []
        out = [{'kind': 'points', 'xyz': xyz[ok], 'labels': [n for n, o in zip(data['point_names'], ok) if o]}]
        if data.get('struts'):
            pairs = [(a, b) for strut in data['struts'] for a, b in zip(strut[:-1], strut[1:]) if ok[a] and ok[b]]
            if pairs:
                out.append({'kind': 'segments', 'xyz': xyz[np.array(pairs)], 'colors': None})
        if data['kind'] == 'xyplane' and np.count_nonzero(ok) >= 3:
            corners = plane_rectangle(xyz[ok])
            if corners is not None:
                out.append({'kind': 'polygon', 'xyz': corners})
        if data['kind'] == 'rectangle':
            try:  # complete with three corners; a clicked corner that is off shows next to it
                out.append({'kind': 'polygon', 'xyz': fit_rectangle(xyz[:4]).corners})
            except ValueError:
                pass
        return out

    def _cameras(self, name, base, fridx, fov_distance):
        R, t = self._at(self.transformation(CAMERA_SYSTEM, base), fridx)
        if not np.all(np.isfinite(t[0])):
            return []

        def to_base(x):
            return x @ R[0].T + t[0]

        rig = self.rig
        centers = rig.centers
        if name == POSITIONS:
            length = 2 * self.size()
            ends = centers + length * rig.R[:, 2, :]  # optical axes in camera_system
            return [{'kind': 'points', 'xyz': to_base(centers), 'labels': [f'cam {i + 1}' for i in range(rig.n_cams)]},
                    {'kind': 'segments', 'xyz': np.stack((to_base(centers), to_base(ends)), axis=1), 'colors': None}]
        if self.image_sizes is None:
            return []
        if fov_distance is None:
            fov_distance = self._default_fov_distance()
        segments = []
        for i_cam, (width, height) in enumerate(self.image_sizes):
            corners = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=float)
            rays = rig.virtual_to_rays(i_cam, rig.pixels_to_virtual(i_cam, corners))
            axis = rig.R[i_cam, 2]
            far = centers[i_cam] + rays * (fov_distance / (rays @ axis))[:, None]  # a flat end, at the distance
            segments += [(centers[i_cam], f) for f in far] + [(far[k], far[(k + 1) % 4]) for k in range(4)]
        return [{'kind': 'segments', 'xyz': to_base(np.array(segments)), 'colors': None}]

    def camera_view(self, i_cam, base=CAMERA_SYSTEM, fridx=0, aspect=1.0, image_size=None):
        """How a 3d view has to look at the scene to show what camera i_cam sees, without its lens distortion. The
        whole image fits into the view, centred.

        aspect: width / height of the view. image_size: (width, height) of the video; default: symmetric around the
        optical axis. Returns a dict in the terms of VTK: position, focal_point (at the distance of what was tracked),
        up, view_angle (vertical, degrees), window_center (shift for an optical axis that is not in the middle of the
        image). None if camera_system has no pose in `base` at this frame."""
        tr = self.transformation(CAMERA_SYSTEM, base)
        if tr is None:
            return None
        R, t = self._at(tr, fridx)
        if not np.all(np.isfinite(t[0])):
            return None
        rig = self.rig
        axis_px = rig.virtual_to_pixels(i_cam, np.zeros((1, 2)))[0]  # where the optical axis meets the image
        width, height = 2 * axis_px + 1 if image_size is None else np.asarray(image_size, dtype=float)
        half_height = max(height / 2, width / 2 / aspect)  # of the view, in pixels of the video
        shift = axis_px - (np.array([width, height]) - 1) / 2
        position = rig.centers[i_cam]
        focal_point = position + rig.R[i_cam, 2] * self._default_fov_distance() / 1.2
        return {'position': R[0] @ position + t[0], 'focal_point': R[0] @ focal_point + t[0],
                'up': -R[0] @ rig.R[i_cam, 1],  # y of images goes down
                'view_angle': float(np.rad2deg(2 * np.arctan(half_height / rig.f[i_cam]))),
                'window_center': (float(-shift[0] / (half_height * aspect)), float(shift[1] / half_height))}

    def _default_fov_distance(self):
        centers = self.rig.centers
        if self.result is not None and np.any(np.isfinite(self.result.t[:, 0])):
            target = np.nanmedian(self.result.t, axis=0)
            return float(1.2 * np.mean(np.linalg.norm(centers - target, axis=1)))
        return float(np.linalg.norm(np.ptp(centers, axis=0))) or 1.0


def plane_rectangle(points, margin=0.15):
    """Corners (4, 3) of a rectangle in the plane fitted to points (n, 3), around all of them with a margin (part of
    its size). The first two points give the direction of its sides. None if the points are on a line."""
    points = np.asarray(points, dtype=float)
    center = points.mean(axis=0)
    _, s, vt = np.linalg.svd(points - center)
    if len(points) < 3 or s[1] < 1e-9 * max(s[0], 1e-300):
        return None
    normal = vt[2]
    u = points[1] - points[0]
    u = u - (u @ normal) * normal
    if np.linalg.norm(u) < 1e-12:
        u = vt[0]
    u = u / np.linalg.norm(u)
    v = np.cross(normal, u)
    a, b = (points - center) @ u, (points - center) @ v
    pad = margin * max(np.ptp(a), np.ptp(b))
    return np.array([center + x * u + y * v for x, y in ((a.min() - pad, b.min() - pad), (a.max() + pad, b.min() - pad),
                                                         (a.max() + pad, b.max() + pad), (a.min() - pad, b.max() + pad))])


def project(rig, i_cam, xyz):
    """Points (..., 3) in camera_system -> pixels (..., 2) of the video of camera i_cam. NaN for points behind the
    camera."""
    xyz = np.asarray(xyz, dtype=float)
    flat = xyz.reshape(-1, 3)
    out = np.full((len(flat), 2), np.nan)
    ok = np.all(np.isfinite(flat), axis=1)
    if np.any(ok):
        depth = (flat[ok] @ rig.R[i_cam].T + rig.t[i_cam])[:, 2]
        xy = rig.project_pixels(flat[ok])[i_cam]
        xy[depth <= 0] = np.nan
        out[ok] = xy
    return out.reshape(xyz.shape[:-1] + (2,))
