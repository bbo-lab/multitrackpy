"""Corrections of single frames by hand, and their file PREFIX_corrections.csv.

A corrected frame has one of

    led      LED views that were marked: LED name, camera, pixel. The pose is solved from them.
    pose     a pose that was chosen, i.e. one of the candidates of an ambiguous frame. The pose itself is stored, not
             the number of the candidate, which can be another one when the recording is tracked again.
    reject   there is no pose

The file is source data: apply() puts the corrections into a result, also into one that was tracked again later
(pipeline.run and pipeline.replace_model do this if the file is there). Corrected frames have the status `manual`,
rejected ones `failed`.

Columns: fridx, action, camera (0-based, -1: none), led (-: none), x, y (led: pixels of the video, 0-based),
pose_x ... pose_rw (pose: as in the pose table). Older files have no pose_rw: pose_rx, pose_ry, pose_rz are a rotation vector.
"""
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from multitrackpy import detection, geometry, options, provenance, results, textio, tracker
from multitrackpy.observations import CameraBlobs, ObservationSource
from multitrackpy.pose import (MATCH_MERGED, PoseCandidate, PoseSolver, get_default_pose_opts,
                               noncollinear_triples)

logger = logging.getLogger(__name__)
LED, POSE, REJECT = 'led', 'pose', 'reject'
_POSE_COLUMNS = ('pose_x', 'pose_y', 'pose_z', 'pose_rx', 'pose_ry', 'pose_rz', 'pose_rw')
MIN_LEDS, MIN_CAMERAS, MIN_VIEWS = 3, 2, 4


@dataclass
class Correction:
    """The correction of one frame."""
    action: str
    marks: dict = field(default_factory=dict)  # led: (camera, LED name) -> (x, y)
    R: np.ndarray = None  # pose
    t: np.ndarray = None

    def copy(self):
        return Correction(self.action, dict(self.marks), self.R, self.t)


def corrections_file(prefix):
    prefix = Path(prefix)
    return prefix.with_name(f"{prefix.name}_corrections.csv")


def save(filename, corrections, header=None):
    """corrections: dict fridx -> Correction."""
    rows = []
    nan2, no_pose = (np.nan,) * 2, (np.nan,) * len(_POSE_COLUMNS)
    for fridx in sorted(corrections):
        c = corrections[fridx]
        if c.action == LED:
            rows += [(fridx, LED, cam, led, *xy, *no_pose) for (cam, led), xy in sorted(c.marks.items())]
        elif c.action == POSE:
            rows.append((fridx, POSE, -1, '-', *nan2, *c.t, *geometry.quaternions(c.R[None])[0]))
        else:
            rows.append((fridx, REJECT, -1, '-', *nan2, *no_pose))
    names = ('fridx', 'action', 'camera', 'led', 'x', 'y') + _POSE_COLUMNS
    decimals = {'x': 2, 'y': 2, **{name: 5 for name in _POSE_COLUMNS}}
    table = []
    for name, values in zip(names, zip(*rows) if rows else [()] * len(names)):
        if rows and name in ('fridx', 'camera'):
            values = textio.format_int(values)
        elif rows and name in decimals:
            values = textio.format_float(values, decimals[name])
        table.append((name, list(values)))
    textio.write_table(filename, table, provenance.format_header(header))


def load(filename):
    """dict fridx -> Correction. Empty if there is no such file."""
    filename = Path(filename)
    if not filename.is_file():
        return {}
    tab = textio.read_table(filename, text_columns=('action', 'led'))
    out = {}
    for i, fridx in enumerate(np.asarray(tab['fridx']).astype(np.int64).tolist()):
        action = str(tab['action'][i])
        if action == LED:
            c = out.setdefault(fridx, Correction(LED))
            c.marks[(int(tab['camera'][i]), str(tab['led'][i]))] = (float(tab['x'][i]), float(tab['y'][i]))
        elif action == POSE:
            values = np.array([tab[name][i] for name in _POSE_COLUMNS if name in tab], dtype=float)
            matrices = geometry.matrices_from_quaternions if 'pose_rw' in tab else geometry.matrices_from_rotation_vectors
            out[fridx] = Correction(POSE, R=matrices(values[None, 3:])[0], t=values[:3])
        elif action == REJECT:
            out[fridx] = Correction(REJECT)
        else:
            raise ValueError(f"{filename}: unknown action {action!r} at frame {fridx}")
    return out


def transform(corrections, old_model, new_model, tol=0.15):
    """Corrections made with one object model, for another model of the same object: poses are converted, and marks
    get the name that their LED has in the new model (names follow the order of the LEDs, so the same name can be
    another LED there).

    Returns (corrections, number of marks on LEDs that the new model does not have: these are left out). Raises
    ValueError if the models do not fit to each other."""
    Rm, tm, _ = tracker.model_transform(old_model, new_model, tol)
    if Rm is None:
        raise ValueError("the object models do not fit to each other")
    distance = geometry.pairwise_dist(np.asarray(old_model.space_coords), new_model.space_coords @ Rm.T + tm)
    nearest = distance.argmin(axis=1)
    names = {str(old): str(new_model.led_names[k]) for old, k, d in zip(old_model.led_names, nearest,
                                                                     distance.min(axis=1)) if d < tol}
    out, n_lost = {}, 0
    for fridx, c in corrections.items():
        c = out[fridx] = c.copy()
        if c.action == POSE:
            c.R, c.t = c.R @ Rm, c.R @ tm + c.t
        n_marks = len(c.marks)
        c.marks = {(cam, names[led]): xy for (cam, led), xy in c.marks.items() if led in names}
        n_lost += n_marks - len(c.marks)
    return out, n_lost


class FrameBlobs(ObservationSource):
    """The blobs of single frames, undistorted when they are asked for (an ObservationSource does this for the whole
    recording first, which takes minutes)."""

    def __init__(self, detections, rig, framemap, max_shift=12.0):
        self.detections, self.rig, self.framemap, self.max_shift = detections, rig, framemap, max_shift
        self.n_cams = rig.n_cams

    def camera_frame(self, i_cam, frame):
        blobs = self.detections.get(i_cam, frame)
        if blobs is None:
            return None
        blobs = np.asarray(blobs, dtype=float)
        uv = self.rig.pixels_to_virtual(i_cam, blobs[:, (detection.X, detection.Y)])
        return CameraBlobs(uv, blobs[:, detection.AREA], blobs[:, detection.N_COMP])


# ---------------------------------------------------------------------------------------------------------------------
def marks_problem(marks, model):
    """Why a pose cannot be solved from marks {(camera, LED name): (x, y)}, None if it can."""
    names = list(model.led_names)
    unknown = sorted({led for _, led in marks if led not in names})
    if unknown:
        return f"the object model has no LED {', '.join(unknown)}"
    leds = sorted({names.index(led) for _, led in marks})
    if len(leds) < MIN_LEDS or len({cam for cam, _ in marks}) < MIN_CAMERAS or len(marks) < MIN_VIEWS:
        return f"mark at least {MIN_LEDS} LEDs, in at least {MIN_CAMERAS} cameras, {MIN_VIEWS} views in total"
    if not np.any(noncollinear_triples(model.space_coords)[np.ix_(leds, leds, leds)]):
        return "the marked LEDs are on a line: mark one of another strut"
    return None


def pose_from_marks(rig, model, marks, initial=()):
    """Pose (R, t, error (px) of each mark) from marked LED views. initial: poses (R, t) to start from, e.g. of the
    neighbor frames. Raises ValueError if the marks do not suffice."""
    problem = marks_problem(marks, model)
    if problem is not None:
        raise ValueError(problem)
    names = list(model.led_names)
    keys = list(marks)
    cams = np.array([cam for cam, _ in keys])
    leds = np.array([names.index(led) for _, led in keys])
    points = np.asarray(model.space_coords, dtype=float)
    uv = np.array([rig.pixels_to_virtual(cam, np.asarray(marks[(cam, led)], dtype=float)[None])[0]
                   for cam, led in keys])

    def residuals(p, R0, t0):
        X = points[leds] @ (geometry.rotvec_to_matrix(p[:3]) @ R0).T + t0 + p[3:]
        Xc = np.einsum('mij,mj->mi', rig.R[cams], X) + rig.t[cams]
        z = np.maximum(Xc[:, 2], 1e-3)  # points behind a camera get a large error
        return (rig.f[cams, None] * Xc[:, :2] / z[:, None] - uv).ravel()

    def fit(R0, t0):
        sol = least_squares(residuals, np.zeros(6), args=(R0, t0), x_scale=np.r_[np.ones(3) * 0.1, np.ones(3)],
                            max_nfev=60)
        error = np.linalg.norm(sol.fun.reshape(-1, 2), axis=1)
        return geometry.rotvec_to_matrix(sol.x[:3]) @ R0, t0 + sol.x[3:], error

    rays = np.array([rig.virtual_to_rays(cam, p[None])[0] for cam, p in zip(cams, uv)])
    starts = [(np.asarray(R), np.asarray(t)) for R, t in initial if np.all(np.isfinite(t))]
    multi = [led for led in np.unique(leds) if len(set(cams[leds == led])) > 1]
    if len(multi) >= 3 and np.any(noncollinear_triples(points)[np.ix_(multi, multi, multi)]):
        seen = np.array([geometry.lines_meeting_point(rig.centers[cams[leds == led]], rays[leds == led])[0]
                         for led in multi])
        starts.append(geometry.kabsch(points[multi], seen))
    fits = [fit(*start) for start in starts]
    if not fits or min(geometry.rms(error) for _, _, error in fits) > 3.0:  # no start was close: try all around
        center = geometry.lines_meeting_point(rig.centers[cams], rays)[0]
        for R0 in Rotation.random(40, random_state=0).as_matrix():
            fits.append(fit(R0, center - R0 @ points[leds].mean(axis=0)))
    return min(fits, key=lambda fitted: geometry.rms(fitted[2]))


def solve(correction, solver, model, obs=None, initial=()):
    """Pose of a corrected frame as a pose.PoseCandidate, None for a rejected one. Raises ValueError if there is none.

    solver: pose.PoseSolver. obs: pose.FrameObservations of the frame, if there are detections: the LEDs that are
    not marked are then matched to the blobs near them, as in tracking, as long as the marks still fit.
    """
    if correction.action == REJECT:
        return None
    gate = solver.opts['gate']
    if correction.action == LED:
        R, t, error = pose_from_marks(solver.rig, model, correction.marks, initial)
    else:
        R, t, error = correction.R, correction.t, None
    refined = None if obs is None else solver.refine(R, t, obs, wide=False)
    if refined is not None and error is not None:
        names = list(model.led_names)
        match = solver.evaluate(*refined, obs).match
        projected = solver.rig.project_virtual(model.space_coords @ refined[0].T + refined[1])[0]
        for ((cam, led), xy), e in zip(correction.marks.items(), error):
            k, uv, limit = names.index(led), solver.rig.pixels_to_virtual(cam, xy), max(gate, e + 1.0)
            if match[cam, k] == MATCH_MERGED:  # marked at the centre of a blob that it shares with other LEDs
                blob = np.nanargmin(np.linalg.norm(obs.uv[cam] - uv, axis=1))
                limit += obs.rad[cam, blob] + solver.opts['merge_slack']
            if np.linalg.norm(projected[cam, k] - uv) > limit:
                refined = None  # other blobs pull the pose away from what was marked: the marks count
                break
    if refined is not None:
        R, t = refined
    elif correction.action == POSE and obs is not None:
        raise ValueError("the chosen pose does not fit to the blobs of this frame")
    if obs is None:
        cand = PoseCandidate(R=R, t=t, score=np.nan, n_obs=np.nan, n_single=np.nan, n_leds=np.nan,
                             n_leds_multi=np.nan, n_unexplained=np.nan)
    else:
        cand = solver.evaluate(R, t, obs)
        if correction.action == POSE and not cand.valid:
            raise ValueError("the chosen pose does not explain the blobs of this frame")
    if error is not None and refined is None:
        cand.rms = geometry.rms(error)  # of the marks
    return cand


def neighbor_poses(result, i, max_gap=200):
    """The closest poses before and after position i of a result, as starting points."""
    ok = np.isfinite(result.t[:, 0])
    out = [(result.R[i], result.t[i])] if ok[i] else []
    for j in (np.arange(i - 1, max(i - max_gap, 0) - 1, -1), np.arange(i + 1, min(i + max_gap, len(ok)))):
        j = j[ok[j]]
        if len(j):
            out.append((result.R[j[0]], result.t[j[0]]))
    return out


def set_frame(result, i, cand, status):
    """Puts a pose.PoseCandidate (None: no pose) into position i of a result. update_jumps() has to follow."""
    result.R[i], result.t[i] = (np.nan, np.nan) if cand is None else (cand.R, cand.t)
    result.status[i] = status
    for name, values in result.quality.items():
        values[i] = np.nan if cand is None else getattr(cand, name, np.nan)
    if result.match is not None:
        result.match[i] = 0 if cand is None or cand.match is None else cand.match
    c, k = result.candidates, result.candidates_row(i)
    if k is not None:  # which of the candidates this is, if it is one
        c.selected[k] = -1
        if cand is not None:
            distance = [geometry.max_displacement(result.model.space_coords, cand.R, cand.t, R, t)
                        if np.isfinite(t[0]) else np.inf for R, t in zip(c.R[k], c.t[k])]
            if min(distance) < get_default_pose_opts()['same_pose_dist']:
                c.selected[k] = int(np.argmin(distance))


def update_jumps(result, positions):
    """Sets the jump flag again for the frames at these positions of a result and for their neighbors. Frames that
    were set by hand are not flagged: they were looked at."""
    decided = np.flatnonzero(np.isfinite(result.t[:, 0]))
    positions = np.asarray(positions, dtype=int)
    result.flags[positions] &= 0xFF & ~results.FLAG_JUMP
    if len(decided) == 0:
        return
    j = np.searchsorted(decided, positions)
    near = np.unique(np.clip(np.concatenate([j + k for k in (-2, -1, 0, 1, 2)]), 0, len(decided) - 1))
    jumps = tracker.find_jumps(result.elapsed, result.R, result.t, result.model.space_coords, decided,
                               tracking_opts(result), only=near)
    frames = decided[near]
    result.flags[frames] &= 0xFF & ~results.FLAG_JUMP
    result.flags[frames[jumps[near] & (result.status[frames] != results.STATUS_MANUAL)]] |= results.FLAG_JUMP


def tracking_opts(result):
    """The tracking options that a result was made with."""
    return options.merge(tracker.get_default_tracking_opts(), result.meta.get('tracking_opts'), strict=False)


def solver_of(result, rig):
    """pose.PoseSolver with the LEDs and the options that a result was made with."""
    return PoseSolver(rig, result.model.space_coords,
                      options.merge(get_default_pose_opts(), result.meta.get('pose_opts'), strict=False))


def position(result, fridx):
    """Position of a frame in a result. Raises ValueError if the result does not have it."""
    i = result.index(fridx)
    if i is None:
        raise ValueError("the result does not have this frame")
    return i


def apply_frame(result, fridx, correction, solver, source=None):
    """Puts the correction of one frame into a result. source: observations.ObservationSource (or FrameBlobs), None
    without detections. Raises ValueError if that is not possible; the result is then unchanged. Returns the
    position of the frame."""
    i = position(result, fridx)
    obs = None if source is None else source.observations(fridx)
    cand = solve(correction, solver, result.model, obs, neighbor_poses(result, i))
    set_frame(result, i, cand, results.STATUS_FAILED if cand is None else results.STATUS_MANUAL)
    update_jumps(result, [i])
    return i


def is_applied(result, fridx, correction, solver):
    """Whether a frame was set by hand and has a pose that fits to its correction. Without detections, it should be
    left as it is: solved again from the marks alone, it would be less exact."""
    i = result.index(fridx)
    if i is None or correction.action == REJECT or result.status[i] != results.STATUS_MANUAL \
            or not np.isfinite(result.t[i, 0]):
        return False
    R, t, points = result.R[i], result.t[i], result.model.space_coords
    if correction.action == POSE:
        return geometry.max_displacement(points, R, t, correction.R, correction.t) < solver.opts['same_pose_dist']
    if marks_problem(correction.marks, result.model) is not None:
        return False
    names, limit = list(result.model.led_names), solver.opts['gate'] + solver.opts['merge_slack']
    error = pose_from_marks(solver.rig, result.model, correction.marks, [(R, t)])[2]
    projected = solver.rig.project_virtual(points @ R.T + t)[0]
    return all(np.linalg.norm(projected[cam, names.index(led)] - solver.rig.pixels_to_virtual(cam, xy)) <= limit + e
               for ((cam, led), xy), e in zip(correction.marks.items(), error))


def apply(result, corrections, solver, source=None):
    """Puts all corrections into a result. Returns {fridx: reason} of those that could not be applied (these frames
    stay as they were tracked)."""
    failed = {}
    for fridx in sorted(corrections):
        try:
            apply_frame(result, fridx, corrections[fridx], solver, source)
        except ValueError as e:
            failed[fridx] = str(e)
            logger.warning(f"Correction of frame {fridx} not applied: {e}")
    return failed


# ---------------------------------------------------------------------------------------------------------------------
# Tracking again
# ---------------------------------------------------------------------------------------------------------------------
def _continue(solver, obs, R, t, gap, opts):
    """The pose (pose.PoseCandidate) of a frame that continues a known pose `gap` frames away, None if none does."""
    found = solver.solve(obs, prior=(R, t), search=True).candidates
    if not found:
        return None
    distance = [solver.pose_distance(R, t, c.R, c.t) for c in found]
    best = int(np.argmin(distance))
    return found[best] if distance[best] <= opts['max_step_base'] + opts['max_step'] * gap else None


def track_again(result, fridx, solver, source):
    """Tracks one frame as if it had not been corrected: next to the poses of its neighbors, or from scratch. For
    frames whose correction is taken back. Returns the position of the frame."""
    i = position(result, fridx)
    o, obs = tracking_opts(result), source.observations(fridx)
    ok = np.isfinite(result.t[:, 0])
    ok[i] = False
    cand, status = None, results.STATUS_FAILED
    others = np.flatnonzero(ok)
    if len(others):
        nearest = others[np.argmin(np.abs(result.elapsed[others] - result.elapsed[i]))]
        gap = abs(int(result.elapsed[nearest] - result.elapsed[i]))
        if gap <= o['neighbor_max_gap']:
            cand = _continue(solver, obs, result.R[nearest], result.t[nearest], gap, o)
    found = solver.solve(obs)
    if cand is not None:
        status = results.STATUS_RESOLVED if found.ambiguous else results.STATUS_OK
    elif found.ambiguous:
        status = results.STATUS_AMBIGUOUS
    elif found.best is not None:
        cand, status = found.best, results.STATUS_OK
    set_frame(result, i, cand, status)
    update_jumps(result, [i])
    return i


def track_around(result, fridx, solver, source, max_frames=200, keep=(), n_agree=5, cancelled=lambda: False):
    """Follows the pose of a (corrected) frame forwards and backwards, for a wrong or missing stretch around it.

    In each direction this ends after max_frames, at a frame of `keep` (corrected frames), after n_agree successive
    frames whose pose in the result is the same already, or if the pose cannot be followed for longer than the
    tracking option neighbor_max_gap. Returns the changes {position in the result: pose.PoseCandidate}; the result
    is not changed: see set_poses()."""
    start = position(result, fridx)
    if not np.isfinite(result.t[start, 0]):
        raise ValueError("this frame has no pose to start from")
    o, keep, changes = tracking_opts(result), set(keep) - {fridx}, {}
    same = solver.opts['same_pose_dist']
    for step in (1, -1):
        R, t, last, agree, i = result.R[start], result.t[start], start, 0, start + step
        while 0 <= i < len(result.fridx) and not cancelled():
            now = int(result.fridx[i])
            gap = abs(int(result.elapsed[i] - result.elapsed[last]))
            if abs(now - fridx) > max_frames or now in keep or gap > o['neighbor_max_gap']:
                break
            cand = _continue(solver, source.observations(now), R, t, gap, o)
            if cand is not None:
                if np.isfinite(result.t[i, 0]) and solver.pose_distance(cand.R, cand.t, result.R[i], result.t[i]) < same:
                    agree += 1
                    if agree >= n_agree:
                        break
                else:
                    agree = 0
                    changes[i] = cand
                R, t, last = cand.R, cand.t, i
            i += step
    return changes


def set_poses(result, changes):
    """Puts the changes of track_around() into a result, as frames that were decided by their neighbors."""
    for i, cand in changes.items():
        set_frame(result, i, cand, results.STATUS_RESOLVED)
    if changes:
        update_jumps(result, sorted(changes))


def add_to_header(header, filename):
    """Header entries of a result that corrections were applied to: names the corrections file."""
    named = provenance.make_header({'corrections': filename}, relative_to=Path(filename).parent)
    return {**(header or {}), **named}


def save_next_to(prefix, corrections, result):
    """Writes the corrections file of a result, and names it in the header of the result (which is to be saved after
    this). Returns the file name."""
    filename = corrections_file(prefix)
    save(filename, corrections, provenance.make_header(
        carry=provenance.entries(result.header, 'calibration', 'leds'), relative_to=filename.parent))
    result.header = add_to_header(result.header, filename)
    return filename
