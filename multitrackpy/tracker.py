"""Tracking over frames: a pose per frame from the blobs, then decisions on ambiguous frames from their neighbors."""
import logging
from dataclasses import dataclass, fields

import numpy as np

from multitrackpy import options, parallel
from multitrackpy.geometry import max_displacement
from multitrackpy.pose import PoseSolver, get_default_pose_opts, register_points
from multitrackpy.progress import Progress
from multitrackpy.results import (FLAG_AMBIGUOUS, FLAG_JUMP, STANDARD_QUALITY, STATUS_AMBIGUOUS, STATUS_FAILED,
                                  STATUS_OK, STATUS_RESOLVED, KnownPoses, PoseCandidates, TrackingResult)

logger = logging.getLogger(__name__)


def get_default_tracking_opts():
    return {
        'search_interval': 1,  # Search from scratch every this many frames (1: always; larger is faster, but
        # ambiguities are only noticed in searched frames). Frames without a usable previous pose always search.
        'prior_max_gap': 5,  # Use the last unambiguous pose as a hypothesis for at most this many frames
        'neighbor_max_gap': 100,  # Ambiguous frames are decided by unambiguous frames at most this many frames away
        'max_step': 0.3,  # Max LED displacement between consecutive frames (calibration units) ...
        'max_step_base': 0.3,  # ... plus this, independent of the frame distance
        'chunk_size': 2000,  # Frames per work package
    }


OPTIONS = options.Group('tracking options', 'track_', get_default_tracking_opts)


def _tracking_opts(tracking_opts):
    return options.merge(get_default_tracking_opts(), tracking_opts, name='tracking options')


# ---------------------------------------------------------------------------------------------------------------------
# Per-frame solving (parallel over chunks of frames)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class FrameSolutions:
    """What the pose solver found in each of n frames: up to K candidate poses, best first (unused entries NaN)."""
    R: np.ndarray  # (n, K, 3, 3)
    t: np.ndarray  # (n, K, 3)
    n_cand: np.ndarray  # (n,) number of candidates
    ambiguous: np.ndarray  # (n,) bool: several candidates explain the frame about equally well
    n_cams: np.ndarray = None  # (n,) cameras with a usable frame
    match: np.ndarray = None  # (n, K, n_cams, n_leds) pose.MATCH_*
    quality: dict = None  # STANDARD_QUALITY -> (n, K)

    @staticmethod
    def empty(n, K, n_cams, n_leds):
        return FrameSolutions(
            R=np.full((n, K, 3, 3), np.nan), t=np.full((n, K, 3), np.nan), n_cand=np.zeros(n, dtype=np.int8),
            ambiguous=np.zeros(n, dtype=bool), n_cams=np.zeros(n, dtype=np.int8),
            match=np.zeros((n, K, n_cams, n_leds), dtype=np.int8),
            quality={key: np.full((n, K), np.nan, dtype=np.float32) for key in STANDARD_QUALITY})

    @staticmethod
    def concatenate(parts):
        out = {f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(FrameSolutions)
               if f.name != 'quality'}
        return FrameSolutions(quality={key: np.concatenate([p.quality[key] for p in parts])
                                       for key in STANDARD_QUALITY}, **out)

    def __len__(self):
        return len(self.n_cand)

    @property
    def solved(self):
        """(n,) bool: frames with exactly one pose that explains them."""
        return (self.n_cand > 0) & ~self.ambiguous


class _ChunkSolver:
    """What a worker process needs to solve frames."""

    def __init__(self, source, model_points, pose_opts, tracking_opts, init):
        self.source, self.opts, self.init = source, tracking_opts, init
        self.solver = PoseSolver(source.rig, model_points, pose_opts)

    def solve(self, fridxs):
        solver, o, init = self.solver, self.opts, self.init
        out = FrameSolutions.empty(len(fridxs), solver.opts['max_alternatives'], solver.rig.n_cams, solver.n_leds)
        if init is not None:
            pos, has_init = init.lookup(fridxs)

        prior, prior_frame = None, None
        for i, (fridx, frame) in enumerate(zip(fridxs, self.source.framemap.elapsed[fridxs])):
            obs = self.source.observations(fridx)
            out.n_cams[i] = np.count_nonzero(obs.cam_valid)
            if prior is not None and frame - prior_frame > o['prior_max_gap']:
                prior = None
            res = None
            if init is not None and has_init[i]:
                # A pose is known from an earlier tracking: it only has to be refined. That earlier tracking has
                # already decided between alternatives, so no search is needed, unless the pose does not hold.
                res = solver.solve(obs, prior=(init.R[pos[i]], init.t[pos[i]]), search=False)
                if res.best is None:
                    res = None
            if res is None:
                search = prior is None or i % o['search_interval'] == 0
                res = solver.solve(obs, prior=prior, search=search)
                if not search and (res.best is None):
                    res = solver.solve(obs, prior=None, search=True)
            out.n_cand[i] = len(res.candidates)
            out.ambiguous[i] = res.ambiguous
            for k, cand in enumerate(res.candidates):
                out.R[i, k], out.t[i, k], out.match[i, k] = cand.R, cand.t, cand.match
                for key in STANDARD_QUALITY:
                    out.quality[key][i, k] = getattr(cand, key)
            if res.best is not None and not res.ambiguous:
                prior, prior_frame = (res.best.R, res.best.t), frame
        return out


def _solve_chunk(chunk_solver, fridxs):
    return chunk_solver.solve(fridxs)


def solve_frames(source, model_points, fridxs, pose_opts=None, tracking_opts=None, n_cpu=1, progress=True,
                 init=None):
    """Solves all frames independently (apart from using the previous pose as an additional hypothesis).

    source: observations.ObservationSource. model_points: (n_leds, 3). init: results.KnownPoses, see track().
    Returns FrameSolutions.
    """
    o = _tracking_opts(tracking_opts)
    fridxs = np.asarray(fridxs, dtype=np.int64)
    chunks = [fridxs[i:i + o['chunk_size']] for i in range(0, len(fridxs), o['chunk_size'])]
    context = (_ChunkSolver, (source, model_points, pose_opts, o, init))
    parts = []
    with Progress(len(fridxs), "Solving poses", progress) as bar:
        for part in parallel.imap(_solve_chunk, chunks, n_cpu, context=context):
            parts.append(part)
            bar.update(len(part))
    return FrameSolutions.concatenate(parts)


# ---------------------------------------------------------------------------------------------------------------------
# Decisions over time
# ---------------------------------------------------------------------------------------------------------------------
def resolve_ambiguities(solutions, elapsed, model_points, tracking_opts=None):
    """Chooses one candidate per frame. Returns (selected candidate index (-1: none), status, flags).

    elapsed (n,): when the frames are, counted in frames (timing.elapsed_frames).

    Unambiguous frames take their best candidate. Ambiguous frames take the candidate that continues the closest
    decided frame, if one candidate clearly does so and the others do not. Decided ambiguous frames then serve as
    neighbors themselves, so a run of ambiguous frames is decided from both of its ends inwards.
    """
    o = _tracking_opts(tracking_opts)
    s = solutions
    n = len(elapsed)
    has_pose = s.n_cand > 0
    ambiguous = s.ambiguous & has_pose
    selected = np.where(has_pose & ~ambiguous, 0, -1)
    status = np.where(selected == 0, STATUS_OK, STATUS_FAILED).astype(np.int8)
    status[ambiguous] = STATUS_AMBIGUOUS
    flags = np.where(ambiguous, FLAG_AMBIGUOUS, 0).astype(np.uint8)

    def limit(gap):
        return o['max_step_base'] + o['max_step'] * abs(gap)

    def distance(i, k, i2, k2):
        return max_displacement(model_points, s.R[i, k], s.t[i, k], s.R[i2, k2], s.t[i2, k2])

    for order in (range(n), range(n - 1, -1, -1)):
        anchor = None
        for i in order:
            if selected[i] >= 0:
                anchor = i
                continue
            if not ambiguous[i] or anchor is None:
                continue
            gap = int(elapsed[i] - elapsed[anchor])
            if abs(gap) > o['neighbor_max_gap']:
                continue
            dist = np.array([distance(i, k, anchor, selected[anchor]) for k in range(s.n_cand[i])])
            k_best = int(np.argmin(dist))
            second = np.min(np.delete(dist, k_best)) if len(dist) > 1 else np.inf
            if dist[k_best] <= limit(gap) and (second > limit(gap) or second >= 3 * dist[k_best]):
                selected[i] = k_best
                status[i] = STATUS_RESOLVED
                anchor = i

    idx, sel = np.arange(n), np.maximum(selected, 0)
    decided = np.flatnonzero(selected >= 0)
    flags[decided[find_jumps(elapsed, s.R[idx, sel], s.t[idx, sel], model_points, decided, o)]] |= FLAG_JUMP
    return selected, status, flags


def find_jumps(elapsed, R, t, model_points, decided, tracking_opts=None, only=None):
    """Poses that fit to neither neighbor: far from both the previous and the next pose.

    elapsed: as in resolve_ambiguities(). R, t: one pose per frame. decided: increasing positions of the frames that have a pose. only: look at
    these elements of decided (default: all). Returns a bool per element of decided."""
    o = _tracking_opts(tracking_opts)
    jumps = np.zeros(len(decided), dtype=bool)
    for j in range(len(decided)) if only is None else only:
        i, far = decided[j], []
        for jj in (j - 1, j + 1):
            if 0 <= jj < len(decided):
                i2 = decided[jj]
                gap = abs(int(elapsed[i2] - elapsed[i]))
                if gap <= o['prior_max_gap']:
                    far.append(max_displacement(model_points, R[i], t[i], R[i2], t[i2]) >
                               o['max_step_base'] + o['max_step'] * gap)
        jumps[j] = len(far) == 2 and all(far)
    return jumps


def track(source, model, fridxs=None, pose_opts=None, tracking_opts=None, n_cpu=1, progress=True, meta=None,
          init=None):
    """Tracks the object model over the given frames (default: all frames of the frame map).

    source: observations.ObservationSource (blobs of all cameras per frame).
    init: optional results.KnownPoses (for this model), e.g. of an earlier tracking. Frames that have one are only
    refined from it; they are searched from scratch only if that pose does not hold.
    Returns a results.TrackingResult.
    """
    framemap = source.framemap
    if fridxs is None:
        fridxs = np.arange(framemap.n_frames)
    fridxs = np.asarray(fridxs, dtype=np.int64)
    sol = solve_frames(source, model.space_coords, fridxs, pose_opts, tracking_opts, n_cpu, progress, init)
    selected, status, flags = resolve_ambiguities(sol, framemap.elapsed[fridxs], model.space_coords, tracking_opts)

    n = len(fridxs)
    idx, sel = np.arange(n), np.maximum(selected, 0)
    ok = selected >= 0
    R = np.where(ok[:, None, None], sol.R[idx, sel], np.nan)
    t = np.where(ok[:, None], sol.t[idx, sel], np.nan)
    quality = {key: np.where(ok, sol.quality[key][idx, sel], np.nan).astype(np.float32) for key in STANDARD_QUALITY}
    match = np.where(ok[:, None, None], sol.match[idx, sel], 0).astype(np.int8)

    # Keep all candidates of ambiguous frames, e.g. for manual decisions
    amb = np.flatnonzero(flags & FLAG_AMBIGUOUS)
    candidates = PoseCandidates(index=amb, fridx=fridxs[amb], R=sol.R[amb], t=sol.t[amb],
                                score=sol.quality['score'][amb], selected=selected[amb])
    full_meta = {'pose_opts': options.merge(get_default_pose_opts(), pose_opts, name='pose options'),
                 'tracking_opts': _tracking_opts(tracking_opts),
                 'detection_opts': source.detection_opts}
    if meta is not None:
        full_meta.update(meta)
    return TrackingResult(fridx=fridxs, R=R, t=t, status=status, flags=flags, quality=quality, match=match,
                          n_cams=sol.n_cams, model=model,
                          times=framemap.times[fridxs], time_unit=framemap.time_unit,
                          candidates=candidates, meta=full_meta)


# ---------------------------------------------------------------------------------------------------------------------
# Changing the object model of an existing tracking
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class ModelComparison:
    """Two models of the same object after rigid alignment: x_old = R @ x_new + t. R and t are None if the models do
    not fit to each other."""
    R: np.ndarray
    t: np.ndarray
    n_old: int
    n_new: int
    pairs: list  # (name in the old model, name in the new model) of the LEDs in common
    distance: np.ndarray  # (len(pairs),) between the two LEDs of a pair, after the alignment
    only_old: list  # names of the LEDs that the other model does not have
    only_new: list
    identical: bool  # the same LEDs at the same coordinates in the same order: nothing to align
    tol: float
    unit: str = None

    @property
    def fits(self):
        return self.R is not None

    def lines(self, old='old model', new='new model'):
        """The differences as text. old, new: what the two models are called."""
        unit = f" {self.unit}" if self.unit else ''
        out = [f"LEDs: {self.n_old} in the {old}, {self.n_new} in the {new}, {len(self.pairs)} in common (within "
               f"{self.tol:g}{unit} after rigid alignment)"]
        if not self.fits:
            return out
        d, worst = self.distance, int(np.argmax(self.distance))
        out.append(f"Distance of these after alignment: mean {d.mean():.3f}, rms {np.sqrt(np.mean(d ** 2)):.3f}, "
                   f"largest {d[worst]:.3f}{unit} ({' / '.join(dict.fromkeys(self.pairs[worst]))})")
        for names, model in ((self.only_old, old), (self.only_new, new)):
            if names:
                out.append(f"Only in the {model}: {', '.join(names)}")
        angle = np.degrees(np.arccos(np.clip((np.trace(self.R) - 1) / 2, -1, 1)))
        out.append(f"Alignment: rotation by {angle:.2f} deg, shift by {np.linalg.norm(self.t):.3f}{unit}")
        return out


def compare_models(old_model, new_model, tol=0.15, min_leds=4):
    """Aligns two models of the same object (ModelComparison). They may differ in coordinate system, LED order and
    number of LEDs, as long as at least min_leds LEDs are at the same place (within tol) in both."""
    old, new = np.asarray(old_model.space_coords), np.asarray(new_model.space_coords)
    Rm, tm, assignment, n_common = register_points(old, new, tol)
    k_new = np.flatnonzero(assignment >= 0)
    k_old = assignment[k_new]
    if Rm is None or n_common < min(min_leds, len(old), len(new)):
        Rm = tm = None
    distance = np.full(len(k_new), np.nan) if Rm is None else np.linalg.norm(
        new[k_new] @ Rm.T + tm - old[k_old], axis=1)
    names_old, names_new = [str(n) for n in old_model.led_names], [str(n) for n in new_model.led_names]
    return ModelComparison(
        Rm, tm, len(old), len(new), [(names_old[i], names_new[k]) for i, k in zip(k_old, k_new)], distance,
        [n for i, n in enumerate(names_old) if i not in k_old], [n for k, n in enumerate(names_new) if k not in k_new],
        old.shape == new.shape and np.allclose(old, new, rtol=0, atol=1e-4), tol, new_model.unit)


def model_transform(old_model, new_model, tol=0.15, min_leds=4):
    """Rigid transform between two models of the same object: x_old = Rm @ x_new + tm, see compare_models().
    Returns (Rm, tm, n_common), or (None, None, n_common) if they do not fit."""
    c = compare_models(old_model, new_model, tol, min_leds)
    return c.R, c.t, len(c.pairs)


def transfer_poses(result, new_model, tol=0.15):
    """Poses of an existing result, expressed for another model of the same object, as `init` for track().

    With x_old = Rm @ x_new + tm: X_world = R_old @ x_old + t_old = (R_old @ Rm) @ x_new + (R_old @ tm + t_old).
    Returns (results.KnownPoses, n_common); the poses are None if the models do not fit to each other.
    """
    Rm, tm, n_common = model_transform(result.model, new_model, tol)
    if Rm is None:
        return None, n_common
    old = result.known_poses()
    return KnownPoses(old.fridx, old.R @ Rm, old.R @ tm + old.t), n_common
