"""Transformations between coordinate systems, and their files (see naming.py).

    tracking_leds -> camera_system   per frame, found by tracking: results.TrackingResult reads and writes it
    camera_system -> world           fixed, from an object of kind xyplane   (world_from_xyplane)
    tracking_leds -> anat            fixed, from an object of kind anatomy   (anat_from_anatomy)

The two fixed ones are rules applied to the points of an object. The object holds the points (the measurement), the
transformation file holds the rule (the convention: where the origin is, the pitch offset, ...) and its result, and
names the object it was made from. So a rule can be changed without touching the object.

    PREFIX_transformation_FROM_to_TO.yml:   from, to, time: fixed, R, t (x_to = R @ x_from + t), rule, made_from

read() gives any transformation of a result; chain() connects them, e.g. anat -> world per frame.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from multitrackpy import frames, markedobjects, naming, provenance, textio
from multitrackpy.naming import ANAT, CAMERA_SYSTEM, TRACKING_LEDS, WORLD
from multitrackpy.results import TRANSFORMATION_FORMAT as FORMAT, TrackingResult

# Pitch offset of anat (degrees), by species: what is called forward lies this much above the line from the eyes to
# the nose. Asked for when the transformation is made, and stored in its rule.
PITCH_OFFSETS = {'none': 0.0, 'rat': 30.0, 'mouse': 40.0}
PITCH_CUSTOM = 'custom'


@dataclass
class Transformation:
    """x_target = R @ x_source + t. Fixed: R (3, 3), t (3,). Dynamic: fridx (n,), R (n, 3, 3), t (n, 3), NaN for
    frames without."""
    source: str
    target: str
    R: np.ndarray
    t: np.ndarray
    fridx: np.ndarray = None  # None: fixed in time
    rule: dict = field(default_factory=dict)  # how a fixed transformation follows from its object
    made_from: str = None  # name of that object
    quality: dict = field(default_factory=dict)

    @property
    def dynamic(self):
        return self.fridx is not None

    def frame(self):
        """frames.Frame of a fixed transformation."""
        if self.dynamic:
            raise ValueError(f"{self.source} -> {self.target} changes with time")
        return frames.Frame(self.R, self.t)

    def inverse(self):
        Rt = np.swapaxes(self.R, -1, -2)
        return Transformation(self.target, self.source, Rt, -np.einsum('...ij,...j->...i', Rt, self.t), self.fridx)

    def apply(self, points):
        """Points (..., 3) in source -> in target. A dynamic transformation gives them for every frame:
        (n, ..., 3)."""
        points = np.asarray(points, dtype=float)
        if not self.dynamic:
            return points @ self.R.T + self.t
        shape = (len(self.fridx),) + (1,) * (points.ndim - 1) + (3,)
        return np.einsum('nij,...j->n...i', self.R, points) + self.t.reshape(shape)


def pitch_rule(pitch_offset='none', degrees=None):
    """Rule of anat: pitch_offset is one of PITCH_OFFSETS, or 'custom' with the angle in degrees. A positive angle
    pitches the anatomical axes up, such that forward points above the line from the eyes to the nose."""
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


def _fixed_points(obj, kind, system):
    """(point names, points (n, 3)) of a marked object (solved) or of what read_points() gives."""
    data = obj if isinstance(obj, dict) else {
        'name': obj.name, 'kind': obj.kind, 'coordinate_system': obj.coordinate_system, 'dynamic': obj.dynamic,
        'point_names': obj.point_names, 'points': None if obj.solution is None else obj.solution['points']}
    if data['points'] is None:
        raise ValueError(f"Object {data['name']} is not solved")
    if data['dynamic'] or data['coordinate_system'] != system:
        raise ValueError(f"This needs an object that is fixed in {system}")
    if data['kind'] != kind:
        raise ValueError(f"Object {data['name']} is of kind {data['kind']}, not {kind}")
    return data['name'], list(data['point_names']), np.asarray(data['points'], dtype=float)


def world_from_xyplane(obj, rig):
    """camera_system -> world from an object of kind xyplane (a markedobjects.MarkedObject that is solved, or the
    dict of markedobjects.read_points).

    The plane is fitted to all solved points; z is its normal and points up, i.e. to the side of the cameras (rig);
    the origin is the first point, x points from the first to the second point (both projected onto the plane).
    """
    name, names, points = _fixed_points(obj, markedobjects.KIND_XYPLANE, CAMERA_SYSTEM)
    solved = np.all(np.isfinite(points), axis=1)
    if len(points) < 2 or not np.all(solved[:2]):
        raise ValueError("The first two points of the xy plane (origin, and direction of x) have to be solved")
    frame, plane = frames.world_from_plane(points[solved], up=rig.centers.mean(axis=0))
    return Transformation(
        CAMERA_SYSTEM, WORLD, frame.R, frame.t, made_from=name,
        rule={'plane': 'fitted to all solved points', 'z': 'normal of the plane, up (towards the cameras)',
              'origin': names[0], 'x_towards': names[1]},
        quality={'plane_distance': {n: round(float(d), 4) for n, d in zip(np.array(names)[solved], plane.distance)},
                 'plane_rms': round(plane.rms, 4)})


def anat_from_anatomy(obj, pitch_offset='none', degrees=None):
    """tracking_leds -> anat from an object of kind anatomy with the points eye_left, eye_right and nose (a solved
    MarkedObject, or the dict of read_points). pitch_offset, degrees: see pitch_rule(). The system is FLU, see
    frames.anatomy_from_eyes_nose."""
    rule = pitch_rule(pitch_offset, degrees)
    name, names, points = _fixed_points(obj, markedobjects.KIND_ANATOMY, TRACKING_LEDS)
    try:
        eyes_nose = points[[names.index(n) for n in markedobjects.ANATOMY_POINTS]]
    except ValueError:
        raise ValueError(f"Object {name} needs the points {', '.join(markedobjects.ANATOMY_POINTS)}")
    if not np.all(np.isfinite(eyes_nose)):
        raise ValueError(f"The points {', '.join(markedobjects.ANATOMY_POINTS)} have to be solved")
    frame = frames.anatomy_from_eyes_nose(*eyes_nose, np.deg2rad(rule['pitch_offset_deg']))
    return Transformation(TRACKING_LEDS, ANAT, frame.R, frame.t, made_from=name,
                          rule={'axes': 'x forward, y left, z up; origin between the eyes', **rule})


def save(transformation, tracking_file):
    """Writes a fixed transformation next to the result (PREFIX_transformation_FROM_to_TO.yml), with the object it
    was made from in its header. tracking_file: main file of the result, or any other file with its prefix. Returns
    the file name."""
    tr = transformation
    if tr.dynamic:
        raise ValueError("Transformations per frame are results of tracking: results.TrackingResult.save")
    prefix = naming.prefix_of(tracking_file)
    filename = naming.transformation_file(prefix, tr.source, tr.target)
    hashed = {}
    if tr.made_from is not None:
        hashed['object'] = naming.object_file(prefix, tr.made_from)
    header = provenance.format_header(provenance.make_header(hashed, relative_to=filename.parent))
    info = {
        'format': FORMAT,
        'version': 1,
        'from': tr.source,
        'to': tr.target,
        'time': 'fixed',
        'convention': f'x_{tr.target} = R @ x_{tr.source} + t',
        'R': np.round(tr.R, 10),
        't': np.round(tr.t, 6),
        'made_from': None if tr.made_from is None else f'./{naming.object_file(prefix, tr.made_from).name}',
        'rule': tr.rule,
        'quality': tr.quality,
    }
    textio.write_yaml(filename, info, header, width=110)
    return filename


def read(filename):
    """Any transformation file of a result: a fixed one, or the poses of a tracking (then with fridx)."""
    filename = Path(filename).with_suffix('.yml')
    info = textio.read_yaml(filename)
    if info.get('format') != FORMAT:
        raise ValueError(f"{filename} does not describe a multitrackpy transformation")
    if info.get('time') == 'dynamic':
        result = TrackingResult.load(filename)
        return Transformation(info['from'], info['to'], result.R, result.t, fridx=result.fridx)
    made_from = info.get('made_from')
    if made_from is not None:
        made_from = naming.object_name(made_from)
    return Transformation(info['from'], info['to'], np.asarray(info['R'], dtype=float).reshape(3, 3),
                          np.asarray(info['t'], dtype=float).reshape(3), rule=info.get('rule') or {},
                          made_from=made_from, quality=info.get('quality') or {})


def chain(transformations, source, target):
    """The transformation source -> target through the given ones (each used forwards or backwards), e.g. anat ->
    world from tracking_leds -> anat, tracking_leds -> camera_system and camera_system -> world. Dynamic if one of
    them is (all dynamic ones have to be for the same frames). Raises ValueError if there is no connection."""
    edges = {}
    for tr in transformations:
        edges[(tr.source, tr.target)] = tr
        edges[(tr.target, tr.source)] = tr.inverse()
    paths = {source: []}
    queue = [source]
    while queue and target not in paths:
        system = queue.pop(0)
        for (a, b), tr in edges.items():
            if a == system and b not in paths:
                paths[b] = paths[system] + [tr]
                queue.append(b)
    if target not in paths:
        raise ValueError(f"No transformation connects {source} with {target}")
    R, t, fridx = np.eye(3), np.zeros(3), None
    for tr in paths[target]:
        if tr.dynamic:
            if fridx is not None and not np.array_equal(fridx, tr.fridx):
                raise ValueError("Transformations per frame are for different frames")
            fridx = tr.fridx
        t = np.einsum('...ij,...j->...i', tr.R, t) + tr.t
        R = tr.R @ R
    return Transformation(source, target, R, t, fridx)
