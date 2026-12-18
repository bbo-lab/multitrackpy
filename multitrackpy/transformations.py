"""Transformations between coordinate systems, and their files (see naming.py).

    tracking_leds -> camera_system   per frame, found by tracking: results.TrackingResult reads and writes it
    camera_system -> xyplane         fixed, from an object of kind xyplane
    tracking_leds -> anat            fixed, from an object of kind anatomy

The fixed ones are rules applied to the points of an object (from_object); the rules are in the files of the kinds (kinds/).
The object holds the points (the measurement), the transformation file holds the rule (the convention: where the origin is,
the pitch offset, ...) and its result, and names the object it was made from. So a rule can be changed without touching the
object.

    PREFIX_transformation_FROM_to_TO.yml:   from, to, axes, time: fixed, unit, R, t (x_to = R @ x_from + t), rule,
                                           made_from

read() gives any transformation of a result; chain() connects them, e.g. anat -> xyplane per frame.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from multitrackpy import frames, kinds, naming, plugins, provenance, textio
from multitrackpy.results import CONVENTION, TRANSFORMATION_FORMAT as FORMAT, TRANSFORMATION_FORMATS, TrackingResult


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
    axes: str = None  # what x, y and z of the target are: 'enu' (east, north, up), 'flu' (forward, left, up)
    unit: str = None  # of t, None: not known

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


def from_object(obj, rig, *option):
    """The transformation that follows from an object by the rule of its kind (see kinds/), e.g. camera_system -> xyplane from
    an xy plane.

    obj: a markedobjects.MarkedObject that is solved, or the dict of markedobjects.read_points.
    option: what the rule needs to know, as a name or as 'custom' and a number, e.g. 'rat' for the pitch offset of an anatomy.
    Raises ValueError if nothing follows from the object (yet).
    """
    data = obj if isinstance(obj, dict) else {
        'name': obj.name, 'kind': obj.kind, 'coordinate_system': obj.coordinate_system, 'dynamic': obj.dynamic,
        'point_names': obj.point_names, 'points': None if obj.solution is None else obj.solution['points']}
    name, kind = data['name'], kinds.of(data['kind'])
    if kind.DEFINES is None:
        raise ValueError(f"No coordinate system follows from {name}, which is of kind {data['kind']}")
    if data['points'] is None:
        raise ValueError(f"Object {name} is not solved")
    if data['dynamic'] or data['coordinate_system'] != kind.LIVES_IN:
        raise ValueError(f"This needs an object that is fixed in {kind.LIVES_IN}")
    missing = [point for point in kind.POINTS if point not in data['point_names']]
    if missing:
        raise ValueError(f"Object {name} needs the points {', '.join(kind.POINTS)}")
    names = list(kind.POINTS) + [point for point in data['point_names'] if point not in kind.POINTS]
    points = np.asarray(data['points'], dtype=float)[[data['point_names'].index(point) for point in names]]
    value = (None, None) if kind.OPTION is None else kind.OPTION.value(*option)
    try:
        frame, rule, quality = kind.system(names, points, rig, value[1])
    except ValueError:
        raise
    except Exception as e:
        plugins.report(f"Kind {kind.name}", e)
        raise ValueError(f"The rule of {kind.name} does not work: {e}") from e
    if kind.OPTION is not None:
        steps = {key: rule[key] for key in rule if key == 'steps'}  # stay last
        rule = {**{key: rule[key] for key in rule if key != 'steps'}, **kind.OPTION.to_rule(value), **steps}
    return Transformation(kind.LIVES_IN, kind.DEFINES, frame.R, frame.t, axes=kind.AXES, rule=rule, made_from=name,
                          quality=quality, unit=data.get('unit') or rig.unit)


def save(transformation, tracking_file, animal=None):
    """Writes a fixed transformation next to the result (PREFIX_transformation_FROM_to_TO.yml), with the object it
    was made from in its header. tracking_file: main file of the result, or any other file with its prefix. animal: that
    carries the LEDs, for transformations from there. Returns the file name."""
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
        **naming.animal_entry(animal if tr.source == naming.TRACKING_LEDS else None),
        **({} if tr.axes is None else {'axes': tr.axes}),
        'time': 'fixed',
        'unit': tr.unit,
        'convention': CONVENTION,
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
    if info.get('format') not in TRANSFORMATION_FORMATS:
        raise ValueError(f"{filename} does not describe a transformation (format: {FORMAT})")
    if info.get('time') == 'dynamic':
        result = TrackingResult.load(filename)
        return Transformation(info['from'], info['to'], result.R, result.t, fridx=result.fridx)
    made_from = info.get('made_from')
    if made_from is not None:
        made_from = naming.object_name(made_from)
    return Transformation(info['from'], info['to'], np.asarray(info['R'], dtype=float).reshape(3, 3),
                          np.asarray(info['t'], dtype=float).reshape(3), rule=info.get('rule') or {},
                          made_from=made_from, quality=info.get('quality') or {}, axes=info.get('axes'),
                          unit=info.get('unit'))


def chain(transformations, source, target):
    """The transformation source -> target through the given ones (each used forwards or backwards), e.g. anat ->
    xyplane from tracking_leds -> anat, tracking_leds -> camera_system and camera_system -> xyplane. Dynamic if one of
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
