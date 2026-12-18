"""The scene of a result: its cameras, objects and coordinate systems, and how these move. What can be shown of it, and
how it looks, is in the files of things/; each thing has a key, e.g. ('object', 'leds') or ('system', 'xyplane')."""
import inspect

import numpy as np

from multitrackpy import kinds, plugins, things, transformations as tf
from multitrackpy.naming import CAMERA_SYSTEM, LEDS, TRACKING_LEDS
from multitrackpy.timing import find_frames

OBJECT, SYSTEM = 'object', 'system'  # in the keys of objects and coordinate systems


def object_data(obj):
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

    def all_systems(self):
        """The coordinate systems that there can be, defined or not."""
        known = kinds.systems()
        return known + [system for system in self.fixed if system not in known]

    def systems(self):
        """The coordinate systems that are defined."""
        return [s for s in self.all_systems() if self.transformation(s, CAMERA_SYSTEM) is not None]

    def on_head(self, system):
        """Whether a coordinate system moves with the LEDs."""
        source = self.fixed[system].source if system in self.fixed else kinds.sources().get(system)
        return TRACKING_LEDS in (system, source)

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

    def pose(self, system, base, fridx):
        """(R (k, 3, 3), t (k, 3)) of a coordinate system in `base` at frames (k,): x_base = R @ x_system + t. NaN where
        there is none."""
        tr, fridx = self.transformation(system, base), np.atleast_1d(fridx)
        R, t = np.full((len(fridx), 3, 3), np.nan), np.full((len(fridx), 3), np.nan)
        if tr is not None and tr.dynamic:
            pos = find_frames(tr.fridx, fridx)
            R[pos >= 0], t[pos >= 0] = tr.R[pos[pos >= 0]], tr.t[pos[pos >= 0]]
        elif tr is not None:
            R[:], t[:] = tr.R, tr.t
        return R, t

    def _object_points(self, data, fridx):
        """Points (k, n_points, 3) of an object at frames (k,), in its own coordinate system."""
        fridx = np.atleast_1d(fridx)
        out = np.full((len(fridx), len(data['point_names']), 3), np.nan)
        if data['dynamic']:
            pos = find_frames(data.get('fridx', []), fridx)
            out[pos >= 0] = np.asarray(data['points'])[pos[pos >= 0]]
        else:
            out[:] = np.asarray(data['points'], dtype=float).reshape(-1, 3)
        return out

    def points_in(self, name, base, fridx):
        """Points (k, n_points, 3) of the object `name` at frames (k,) in `base`, NaN where they have no position."""
        data = self.objects[name]
        R, t = self.pose(data['coordinate_system'], base, fridx)
        return np.einsum('kij,kpj->kpi', R, self._object_points(data, fridx)) + t[:, None, :]

    # -----------------------------------------------------------------------------------------------------------------
    # Things that can be shown. One that does not work must not keep the others from being drawn
    @staticmethod
    def _ask(key, question, default=None):
        """question(thing, name), with the Thing and the name that a key stands for."""
        what, name = key
        thing = things.available().get(what)
        return default if thing is None else plugins.call(f"Thing {what}", question, thing, name, default=default)

    def items(self):
        """All things that can be shown, things.Item: each is followed by its children."""
        found = [item for what, thing in things.available().items()
                 for item in plugins.call(f"Thing {what}", lambda: list(thing.items(self)), default=[])]
        keys, children = {item.key for item in found}, {}
        for item in found:
            children.setdefault(item.parent if item.parent in keys else None, []).append(item)

        def branches(parent):
            for item in children.get(parent, ()):
                yield item
                yield from branches(item.key)
        return list(branches(None))

    def available(self, key, base=CAMERA_SYSTEM):
        """Whether there is something to show for this key in this base system."""
        return self.transformation(base, CAMERA_SYSTEM) is not None and self._ask(
            key, lambda thing, name: bool(thing.available(self, name, base)), False)

    def still(self, key, base, window=None):
        """Whether geometry() is the same at all frames."""
        return self._ask(key, lambda thing, name: thing.still(self, name, base, window), False)

    def color(self, key):
        """See things.Thing.color."""
        return self._ask(key, lambda thing, name: thing.color(self, name))

    def geometry(self, key, base=CAMERA_SYSTEM, fridx=0, window=None, **options):
        """What a thing looks like in the coordinate system `base` at frame fridx: a list of primitives, see things/. [] if
        there is nothing to show (not defined, or no pose at this frame).

        window: trajectories only: frames before and after fridx (None: the whole recording).
        options: those that the geometry() of single things has, e.g. axis_length for coordinate systems. They are ignored
        for the others.
        """
        if not self.available(key, base):
            return []

        def geometry(thing, name):
            known = inspect.signature(thing.geometry).parameters if options else ()
            own = {option: value for option, value in options.items() if option in known}
            return things.checked(thing.geometry(self, name, base, fridx, window, **own))
        return self._ask(key, geometry, [])

    def frame_range(self):
        """(first, last) frame of the result, or of the dynamic objects if there is none."""
        frames = [np.asarray(self.result.fridx)] if self.result is not None and len(self.result.fridx) else []
        frames += [np.asarray(d['fridx']) for d in self.objects.values() if d['dynamic'] and len(d.get('fridx', []))]
        return (0, 0) if not frames else (int(min(f.min() for f in frames)), int(max(f.max() for f in frames)))

    def frames_around(self, fridx, window, max_points, frames=None):
        """Frames of a trajectory: all (window None) or those within +- window of fridx; at most max_points. frames: to
        choose from (default: those of the result)."""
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

    def camera_view(self, i_cam, base=CAMERA_SYSTEM, fridx=0, aspect=1.0, image_size=None):
        """How a 3d view has to look at the scene to show what camera i_cam sees, without its lens distortion. The
        whole image fits into the view, centred.

        aspect: width / height of the view. image_size: (width, height) of the video; default: symmetric around the
        optical axis. Returns a dict in the terms of VTK: position, focal_point (at the distance of what was tracked),
        up, view_angle (vertical, degrees), window_center (shift for an optical axis that is not in the middle of the
        image). None if camera_system has no pose in `base` at this frame."""
        R, t = self.pose(CAMERA_SYSTEM, base, fridx)
        if not np.all(np.isfinite(t[0])):
            return None
        rig = self.rig
        axis_px = rig.virtual_to_pixels(i_cam, np.zeros((1, 2)))[0]  # where the optical axis meets the image
        width, height = 2 * axis_px + 1 if image_size is None else np.asarray(image_size, dtype=float)
        half_height = max(height / 2, width / 2 / aspect)  # of the view, in pixels of the video
        shift = axis_px - (np.array([width, height]) - 1) / 2
        position = rig.centers[i_cam]
        focal_point = position + rig.R[i_cam, 2] * self.camera_distance()
        return {'position': R[0] @ position + t[0], 'focal_point': R[0] @ focal_point + t[0],
                'up': -R[0] @ rig.R[i_cam, 1],  # y of images goes down
                'view_angle': float(np.rad2deg(2 * np.arctan(half_height / rig.f[i_cam]))),
                'window_center': (float(-shift[0] / (half_height * aspect)), float(shift[1] / half_height))}

    def camera_distance(self):
        """Mean distance of the cameras from what was tracked, or from each other if nothing was."""
        centers = self.rig.centers
        if self.result is not None and np.any(np.isfinite(self.result.t[:, 0])):
            return float(np.mean(np.linalg.norm(centers - np.nanmedian(self.result.t, axis=0), axis=1)))
        return float(np.linalg.norm(np.ptp(centers, axis=0))) or 1.0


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
