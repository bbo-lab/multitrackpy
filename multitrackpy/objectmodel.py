"""Object model: positions of the LEDs in the coordinate system of the tracked object (head stage).

Canonical coordinate system
---------------------------
Models are brought into a canonical coordinate system and LED order, such that building the model twice (or from
different recordings of the same head stage) gives the same model up to measurement noise.

Head stages have their LEDs on straight struts. If the LEDs can be grouped into three struts, the rule is:

 * The outer LED of a strut is the one at the far end, i.e. the three outer LEDs are the strut ends that span the
   largest triangle.
 * The reference strut is the one whose number of LEDs differs from the other two. If all three have the same number,
   it is the strut whose outer LED is opposite the triangle side that differs most in length from the other two.
 * Origin: outer LED of the reference strut.
 * z = 0 is the plane through the three outer LEDs. +z is the side of the inner LEDs.
 * +x is the direction of the reference strut, from its inner towards its outer LED, projected into the plane.
 * y completes the right-handed system (y = z cross x).
 * LED order: reference strut, then the strut on the -y side, then the strut on the +y side. Outer LED first in
   each strut.

For a head stage that is mounted with the reference strut pointing forward and the struts sloping down towards the
head, this is x: forward, y: right, z: down.

Without struts, a general rule is used instead: Origin in the centroid of the LEDs, z along the direction of the
smallest extent of the LED cloud (sign such that the LED furthest from the plane is at +z), +x towards the LED that
is furthest from the centroid, y = z cross x. LEDs are sorted by angle around z, starting from +x.
"""
import itertools
import logging
from dataclasses import dataclass, field

import numpy as np

from multitrackpy import naming, options, textio
from multitrackpy.geometry import kabsch, line_fit, lines_meeting_point, pairwise_dist
from multitrackpy.pose import noncollinear_triples, register_points

logger = logging.getLogger(__name__)

OBJECT_FORMAT = 'behaviortracking-object'  # file format shared with markedobjects.py, and not only for multitrackpy
OBJECT_FORMATS = (OBJECT_FORMAT, 'multitrackpy-object')  # that are read: the second one is its former name
KIND_LEDS = 'leds'


@dataclass
class ObjectModel:
    space_coords: np.ndarray  # (n_leds, 3), calibration units
    struts: list = None  # list of lists of LED indices, outer LED first; None if not known
    led_names: list = None
    unit: str = None
    info: dict = field(default_factory=dict)
    animal: str = None  # name of the animal that carries them, None if it does not matter

    def __post_init__(self):
        self.space_coords = np.asarray(self.space_coords, dtype=float).reshape(-1, 3)
        if self.led_names is None:
            self.led_names = default_led_names(self.n_leds, self.struts)

    @property
    def n_leds(self):
        return self.space_coords.shape[0]

    def hub(self):
        """The point (3,) where the struts meet (closest to the lines through them), None if there are no two struts."""
        lines = [line_fit(self.space_coords[list(strut)]) for strut in self.struts or [] if len(strut) > 1]
        if len(lines) < 2:
            return None
        hub, rms = _lines_meeting_point([line[0] for line in lines], [line[1] for line in lines])
        return hub if np.isfinite(rms) else None

    def to_dict(self):
        """The model as it is stored: in the format of marked objects (markedobjects.py), because the LEDs are an
        object like those, a set of named points that is fixed in time in the coordinate system tracking_leds (which
        they define). It is only found in another way, and has struts in addition."""
        names = [str(name) for name in self.led_names]
        if len(set(names)) != len(names):
            raise ValueError(f"LED names have to be unique: {names}")
        return {
            'format': OBJECT_FORMAT,
            'version': 1,
            'name': naming.LEDS,
            'kind': KIND_LEDS,
            'coordinate_system': naming.TRACKING_LEDS,
            **naming.animal_entry(self.animal),
            'time': 'fixed',
            'unit': self.unit,
            'point_names': names,
            'points': {name: {'coords': [round(float(v), 6) for v in row]} for name, row in zip(names, self.space_coords)},
            'struts': None if self.struts is None else [[int(i) for i in s] for s in self.struts],
            'info': textio.to_builtin(self.info),
        }

    @staticmethod
    def from_dict(data):
        if 'space_coords' in data:  # a model written by hand: just the positions, see README
            coords, names = data['space_coords'], data.get('led_names')
        elif data.get('format') in OBJECT_FORMATS and data.get('kind') == KIND_LEDS:
            points = {str(name): point['coords'] for name, point in data['points'].items()}
            names = [str(name) for name in data.get('point_names') or points]
            coords = [points[name] for name in names]
        else:
            raise ValueError("This is not an object model (LED positions)")
        return ObjectModel(space_coords=np.asarray(coords, dtype=float), struts=data.get('struts'),
                           led_names=names, unit=data.get('unit'), info=data.get('info') or {},
                           animal=data.get('animal'))

    def save(self, filename, header=None):
        """header: entries of a comment header (see provenance.py) that is written before the model."""
        from multitrackpy import provenance
        textio.write_yaml(filename, self.to_dict(), provenance.format_header(header))

    @staticmethod
    def load(filename):
        return ObjectModel.from_dict(textio.read_yaml(filename))


def default_led_names(n_leds, struts=None):
    if struts is None:
        return [f"led{i}" for i in range(n_leds)]
    names = [f"led{i}" for i in range(n_leds)]
    for i_strut, strut in enumerate(struts):
        for k, i_led in enumerate(strut):
            names[i_led] = f"strut{i_strut}_{k}"
    return names


# ---------------------------------------------------------------------------------------------------------------------
# Struts and canonical coordinates
# ---------------------------------------------------------------------------------------------------------------------
def _lines_meeting_point(centers, directions):
    """Point closest to all lines, and the rms distance of the lines from it (inf if the lines are parallel)."""
    hub, dist = lines_meeting_point(np.asarray(centers), np.asarray(directions))
    if not np.all(np.isfinite(hub)):
        return hub, np.inf
    return hub, float(np.sqrt(np.mean(np.square(dist))))


def find_struts(points, n_struts=3, min_leds=2, max_leds=4, collinear_tol=0.12, hub_tol=0.5):
    """Groups LEDs into straight struts. Returns a list of index lists, or None if there is no such grouping.

    Struts are straight (LEDs of a strut are collinear within collinear_tol) and radiate from a common hub (their
    lines pass a common point within hub_tol, all LEDs of a strut on the same side of it). The hub decides the
    grouping where collinearity alone cannot (struts of only two LEDs).
    """
    points = np.asarray(points, dtype=float)
    n = points.shape[0]
    if n < n_struts * min_leds or n > n_struts * max_leds:
        return None

    best, best_cost = None, np.inf
    for labels in itertools.product(range(n_struts), repeat=n - 1):
        labels = (0,) + labels  # first LED is in strut 0: removes most permutations of the same grouping
        groups = [[i for i in range(n) if labels[i] == s] for s in range(n_struts)]
        if any(len(g) < min_leds or len(g) > max_leds for g in groups):
            continue
        if any(groups[s][0] > groups[s + 1][0] for s in range(n_struts - 1)):
            continue
        fits = [line_fit(points[g]) for g in groups]
        if any(f[2] > collinear_tol for f in fits):
            continue
        hub, hub_rms = _lines_meeting_point([f[0] for f in fits], [f[1] for f in fits])
        # All LEDs of a strut are on the same side of the hub
        one_sided = True
        for g, f in zip(groups, fits):
            s = (points[g] - hub) @ f[1]
            if not (np.all(s > 0) or np.all(s < 0)):
                one_sided = False
        if not one_sided or hub_rms > hub_tol:
            continue
        cost = sum(f[2] ** 2 for f in fits) + hub_rms ** 2
        if cost < best_cost:
            best, best_cost = groups, cost
    return best


def _order_struts_outer_first(points, struts):
    """Orders the LEDs of each strut along the strut, outer end first (ends spanning the largest triangle)."""
    ordered = []
    for g in struts:
        c, d, _ = line_fit(points[g])
        ordered.append([g[i] for i in np.argsort((points[g] - c) @ d)])
    best, best_size = None, -np.inf
    for flips in itertools.product((False, True), repeat=len(ordered)):
        cand = [s[::-1] if f else s for s, f in zip(ordered, flips)]
        ends = points[[s[0] for s in cand]]
        size = sum(np.linalg.norm(ends[i] - ends[j]) for i, j in itertools.combinations(range(len(ends)), 2))
        if size > best_size:
            best, best_size = cand, size
    return best


def canonicalize(points, struts=None):
    """Brings model points into the canonical coordinate system and LED order (see module docstring).

    Returns (points, struts, rule, order): rule is 'struts' or 'general', order[i] is the index that the new LED i
    had in the input.
    """
    points = np.asarray(points, dtype=float)
    if struts is None:
        struts = find_struts(points)
    if struts is not None and len(struts) == 3:
        new, new_struts, order = _canonicalize_struts(points, struts)
        return new, new_struts, 'struts', order
    new, order = _canonicalize_general(points)
    return new, None, 'general', order


def _canonicalize_struts(points, struts):
    struts = _order_struts_outer_first(points, struts)
    counts = [len(s) for s in struts]
    unique = [i for i in range(3) if counts.count(counts[i]) == 1]
    outer = points[[s[0] for s in struts]]
    if len(unique) == 1:
        ref = unique[0]
    else:  # Same number of LEDs: outer LED opposite the triangle side that differs most from the other two
        side = np.array([np.linalg.norm(outer[(i + 1) % 3] - outer[(i + 2) % 3]) for i in range(3)])
        ref = int(np.argmax([abs(side[i] - 0.5 * (side[(i + 1) % 3] + side[(i + 2) % 3])) for i in range(3)]))

    origin = outer[ref]
    others = [i for i in range(3) if i != ref]
    z = np.cross(outer[others[0]] - origin, outer[others[1]] - origin)
    z /= np.linalg.norm(z)
    inner = np.array([i for s in struts for i in s[1:]])
    if np.sum((points[inner] - origin) @ z) < 0:
        z = -z
    x = origin - points[struts[ref][-1]]
    x -= (x @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    new = (points - origin) @ np.stack((x, y, z), axis=1)

    if new[struts[others[0]][0], 1] > new[struts[others[1]][0], 1]:
        others = others[::-1]
    order = [i for s in (struts[ref], struts[others[0]], struts[others[1]]) for i in s]
    new_struts, k = [], 0
    for s in (struts[ref], struts[others[0]], struts[others[1]]):
        new_struts.append(list(range(k, k + len(s))))
        k += len(s)
    new = new[order]
    new[np.abs(new) < 1e-12] = 0
    return new, new_struts, np.asarray(order)


def _canonicalize_general(points):
    c = points.mean(axis=0)
    p = points - c
    _, _, vt = np.linalg.svd(p)
    z = vt[2]
    h = p @ z
    if h[np.argmax(np.abs(h))] < 0:
        z = -z
    far = p[np.argmax(np.linalg.norm(p, axis=1))]
    x = far - (far @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    new = p @ np.stack((x, y, z), axis=1)
    order = np.argsort(np.mod(np.arctan2(new[:, 1], new[:, 0]) + 1e-9, 2 * np.pi), kind='stable')
    return new[order], order


# ---------------------------------------------------------------------------------------------------------------------
# Building the model from 3d points (see modelbuilder.py for how they are obtained from blobs)
# ---------------------------------------------------------------------------------------------------------------------
def get_default_model_opts():
    return {
        'triangulation': 'clean',  # Points of a frame: 'clean' (unambiguous rays only) or 'unsorted' (calibcamlib)
        'linedist_thres': 0.1,  # Max distance of camera rays seeing the same LED (calibration units)
        'cluster_dist': 0.2,  # Triangulated candidates closer than this are the same point (calibration units)
        'corr_thres': 0.1,  # Max deviation of a triangulated point from its model LED (calibration units)
        'max_area_ratio': 1.7,  # Blobs larger than this times the median blob area of their frame may be merged LEDs
        'min_points': 4,  # Min number of clean points in a frame to use the frame
        'min_cams': 3,  # A point has to be seen by this many cameras (reflections rarely agree between 3 cameras)
        'n_seeds': 8,  # Number of frames tried as start of the model
        'n_seed_frames': 200,  # Number of frames used to rate a start frame
        'min_led_fraction': 0.08,  # A point has to be found in at least this fraction of the registered frames
        'max_strut_candidates': 20,  # Number of best supported rigid points among which struts are searched
        'collinear_tol': 0.05,  # LEDs of a strut are on a line within this (rms, calibration units)
        'hub_tol': 0.5,  # The lines of the struts pass a common point within this (rms, calibration units)
        'plane_tol': 0.3,  # No rigid point is further than this beyond the plane of the strut ends
        'max_strut_length_ratio': 2.0,  # Longest / shortest distance of a strut end from the hub
        'min_relative_support': 0.4,  # Without struts: an LED is found this often, relative to the best LEDs
        'discover_gate': 2.5,  # Max distance of a blob from a projected rigid point to count as its view (px)
        'discover_radius': 0.1,  # Triangulated points within this radius, over frames, form a rigid point
        'discover_min_fraction': 0.1,  # A rigid point is seen in at least this fraction of the solved frames
        'discover_rounds': 2,  # Rounds of (solve poses, locate rigid points)
        'min_led_dist': 0.25,  # LEDs are at least this far apart (calibration units)
        'max_frames': 3000,  # Max number of frames used
        'n_iter': 6,
    }


OPTIONS = options.Group('object model options', 'model_', get_default_model_opts)


def _registration_pass(point_sets, model, o):
    """Registers all point sets to the model.

    Returns (per model point: its observations in model coordinates, unexplained points in model coordinates,
    number of registered frames).
    """
    noncollinear = noncollinear_triples(model)
    per_led = [[] for _ in range(model.shape[0])]
    leftovers, n_registered = [], 0
    min_inliers = min(4, model.shape[0])
    for p in point_sets:
        R, t, assignment, n_inl = register_points(p, model, o['corr_thres'], noncollinear)
        if n_inl < min_inliers:
            continue
        n_registered += 1
        q = (p - t) @ R  # into model coordinates
        for i_led in np.flatnonzero(assignment >= 0):
            per_led[i_led].append(q[assignment[i_led]])
        unused = np.setdiff1d(np.arange(p.shape[0]), assignment[assignment >= 0])
        if len(unused):
            leftovers.append(q[unused])
    return per_led, leftovers, n_registered


def _led_statistics(per_led, model):
    support = np.array([len(v) for v in per_led])
    new_model = np.array([np.median(v, axis=0) if len(v) else m for v, m in zip(per_led, model)])
    spread = np.array([np.sqrt(np.mean(np.sum((np.asarray(v) - m) ** 2, axis=1))) if len(v) else np.nan
                       for v, m in zip(per_led, new_model)])
    return new_model, support, spread


def build_rigid_points(point_sets, opts=None):
    """Finds the points that move rigidly together in unlabeled 3d point sets of many frames (each (k, 3), any pose).

    No frame needs to show all points: the search starts from one frame, and points that are missing there are added
    when they show up consistently in other frames. Returns (points, support, spread, n registered, n used frames).
    """
    o = options.merge(get_default_model_opts(), opts, name='model options')
    point_sets = [p for p in point_sets if p.shape[0] >= o['min_points']]
    if len(point_sets) < 10:
        raise RuntimeError(f"Only {len(point_sets)} frames with at least {o['min_points']} clean LED points, "
                           f"cannot build an object model. Supply one, or check detection options.")

    counts = np.array([p.shape[0] for p in point_sets])
    logger.info("Object model: frames per number of clean points: "
                + ", ".join(f"{n}: {c}" for n, c in zip(*np.unique(counts, return_counts=True))))

    # Start: the frame, out of a few rich ones, that most other frames can be registered to.
    # (Frames can contain points that are no LEDs, e.g. reflections on the implant. Those do not recur reliably and
    # drop out again below, as do LEDs that are missing in the start frame come in.)
    rich = np.argsort(-counts, kind='stable')[:max(len(point_sets) // 4, 1)]
    seeds = rich[np.unique(np.linspace(0, len(rich) - 1, o['n_seeds']).astype(int))]
    probe = [point_sets[i] for i in np.unique(np.linspace(0, len(point_sets) - 1, o['n_seed_frames']).astype(int))]
    seed_score = [_registration_pass(probe, point_sets[i], o)[2] for i in seeds]
    model = point_sets[seeds[int(np.argmax(seed_score))]].copy()
    logger.info(f"Object model: start frame has {model.shape[0]} points, "
                f"{max(seed_score)}/{len(probe)} probe frames register to it")
    if max(seed_score) < 0.1 * len(probe):
        raise RuntimeError("Object model: found no set of points that is seen consistently over frames. "
                           "Supply a model, or check detection options.")

    support, spread, n_registered = None, None, 0
    for it in range(o['n_iter']):
        per_led, leftovers, n_registered = _registration_pass(point_sets, model, o)
        if n_registered == 0:
            raise RuntimeError("Object model: could not register any frame to the start frame.")
        new_model, support, spread = _led_statistics(per_led, model)
        keep = support >= o['min_led_fraction'] * n_registered
        changed = not np.all(keep) or np.abs(new_model - model).max() > 1e-3
        model, support, spread = new_model[keep], support[keep], spread[keep]

        # LEDs that the model does not know yet
        if leftovers:
            left = np.concatenate(leftovers)
            left = left[pairwise_dist(left, model).min(axis=1) > o['min_led_dist']]
            while len(left) >= max(5, o['min_led_fraction'] * n_registered):
                n_near = (pairwise_dist(left) < o['corr_thres']).sum(axis=1)
                i_best = int(np.argmax(n_near))
                if n_near[i_best] < max(5, o['min_led_fraction'] * n_registered):
                    break
                member = np.linalg.norm(left - left[i_best], axis=1) < o['corr_thres']
                new_led = np.median(left[member], axis=0)
                model = np.vstack((model, new_led))
                support = np.append(support, np.count_nonzero(member))
                spread = np.append(spread, np.nan)
                changed = True
                left = left[np.linalg.norm(left - new_led, axis=1) > o['min_led_dist']]
        logger.info(f"Object model: iteration {it}: {model.shape[0]} LEDs, {n_registered}/{len(point_sets)} frames")
        if not changed:
            break

    return model, support, spread, n_registered, len(point_sets)


def select_strut_leds(points, support, opts=None):
    """Picks, out of rigid points on the object, those that are the LEDs on three struts.

    Besides the strut LEDs, other light sources can be fixed to the head (e.g. the illumination of eye cameras).
    Strut LEDs are recognized by their arrangement: three straight lines of 2-3 LEDs that meet in a common hub, at
    least one of them with 3 LEDs, and with the strut ends being the outermost light sources of the object (no rigid
    point lies beyond the plane through the three ends). Of all such arrangements, the one with the most LEDs is
    taken, and of those the straightest one with the best common hub.

    Returns (indices of the LEDs, struts as lists of indices into points), or (None, None).
    """
    o = options.merge(get_default_model_opts(), opts, name='model options')
    points = np.asarray(points, dtype=float)
    consider = np.argsort(-np.asarray(support), kind='stable')[:o['max_strut_candidates']]
    P = points[consider]
    n = len(P)
    fits = {}
    triples = []
    for g in itertools.combinations(range(n), 3):
        f = line_fit(P[list(g)])
        if f[2] <= o['collinear_tol']:
            triples.append(g)
            fits[g] = f
    pairs = list(itertools.combinations(range(n), 2))
    for g in pairs:
        fits[g] = line_fit(P[list(g)])

    def best_of(strut_lists):
        best, best_cost = None, np.inf
        for combo in itertools.product(*strut_lists):
            if len(set(combo)) < 3 or len(set(i for g in combo for i in g)) < sum(len(g) for g in combo):
                continue
            if any(combo[i] > combo[i + 1] for i in range(2) if len(combo[i]) == len(combo[i + 1])):
                continue  # same struts in another order
            hub, hub_rms = _lines_meeting_point([fits[g][0] for g in combo], [fits[g][1] for g in combo])
            if hub_rms > o['hub_tol']:
                continue
            sides = [(P[list(g)] - hub) @ fits[g][1] for g in combo]
            if not all(np.all(s > 0) or np.all(s < 0) for s in sides):
                continue
            # The strut ends are the outermost light sources: nothing is beyond the plane through the three ends
            ends = np.array([P[g[int(np.argmax(np.abs(s)))]] for g, s in zip(combo, sides)])
            reach = np.linalg.norm(ends - hub, axis=1)
            if reach.max() > o['max_strut_length_ratio'] * reach.min():
                continue
            normal = np.cross(ends[1] - ends[0], ends[2] - ends[0])
            if np.linalg.norm(normal) < 1e-9:
                continue
            normal /= np.linalg.norm(normal)
            if (hub - ends[0]) @ normal < 0:
                normal = -normal
            if np.min((P - ends[0]) @ normal) < -o['plane_tol']:
                continue
            cost = hub_rms ** 2 + sum(fits[g][2] ** 2 for g in combo)
            if cost < best_cost:
                best, best_cost = combo, cost
        return best

    for strut_lists in ((triples, triples, triples), (triples, triples, pairs), (triples, pairs, pairs)):
        combo = best_of(strut_lists)
        if combo is not None:
            struts = [[int(consider[i]) for i in g] for g in combo]
            return np.array(sorted(i for s in struts for i in s)), struts
    return None, None


def finalize_model(points, support, spread, info=None, unit=None, opts=None):
    """Selects the LEDs out of rigid points, brings them into canonical coordinates and makes the ObjectModel."""
    o = options.merge(get_default_model_opts(), opts, name='model options')
    points, support, spread = np.asarray(points, dtype=float), np.asarray(support), np.asarray(spread, dtype=float)
    chosen, struts = select_strut_leds(points, support, o)
    if chosen is None:
        logger.warning("Object model: found no three straight struts among the rigid points. Taking all well "
                       "supported points as LEDs, with the general orientation rule.")
        chosen = np.flatnonzero(support >= o['min_relative_support'] * np.median(np.sort(support)[-4:]))
    else:
        struts = [[int(np.searchsorted(chosen, i)) for i in s] for s in struts]
    others = np.setdiff1d(np.arange(len(points)), chosen)
    if len(others):
        logger.info(f"Object model: {len(chosen)} of {len(points)} rigid points are taken as LEDs "
                    f"(support {support[chosen].tolist()}, others {support[others].tolist()})")

    canon, struts, rule, order = canonicalize(points[chosen], struts)
    R, t = kabsch(points[chosen][order], canon)  # the same transform, for the points that are no LEDs
    full_info = {
        'source': 'auto',
        'orientation_rule': rule,
        'led_support': support[chosen][order].tolist(),
        'led_spread': [None if np.isnan(v) else float(v) for v in spread[chosen][order]],
        'other_rigid_points': (points[others] @ R.T + t).tolist(),
        'other_rigid_points_support': support[others].tolist(),
    }
    if info is not None:
        full_info.update(info)
    return ObjectModel(space_coords=canon, struts=struts, unit=unit, info=full_info)


def build_model(point_sets, opts=None, unit=None):
    """Builds the object model from unlabeled 3d point sets of many frames (each (k, 3), any pose)."""
    points, support, spread, n_registered, n_used = build_rigid_points(point_sets, opts)
    return finalize_model(points, support, spread, unit=unit, opts=opts,
                          info={'n_frames_used': int(n_used), 'n_frames_registered': int(n_registered)})
