"""Tracking over frames: a pose per frame from the blobs, then decisions on ambiguous frames from their neighbors."""
import logging
from dataclasses import dataclass, fields

import numpy as np

from multitrackpy import options, parallel
from multitrackpy.geometry import max_displacement
from multitrackpy.pose import PoseSolver, get_default_pose_opts, register_points
from multitrackpy.progress import Progress
from multitrackpy.results import (FLAG_AMBIGUOUS, FLAG_JUMP, STATUS_AMBIGUOUS, STATUS_FAILED, STATUS_OK,
                                  STATUS_RESOLVED, KnownPoses, PoseCandidates, TrackingResult)

logger = logging.getLogger(__name__)

# Quality measures of a pose candidate (attributes of pose.PoseCandidate) that go into the result
QUALITY_KEYS = ('score', 'n_obs', 'n_single', 'n_leds', 'n_leds_multi', 'rms', 'n_unexplained')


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
    quality: dict = None  # QUALITY_KEYS -> (n, K)

    @staticmethod
    def empty(n, K, n_cams, n_leds):
        return FrameSolutions(
            R=np.full((n, K, 3, 3), np.nan), t=np.full((n, K, 3), np.nan), n_cand=np.zeros(n, dtype=np.int8),
            ambiguous=np.zeros(n, dtype=bool), n_cams=np.zeros(n, dtype=np.int8),
            match=np.zeros((n, K, n_cams, n_leds), dtype=np.int8),
            quality={key: np.full((n, K), np.nan, dtype=np.float32) for key in QUALITY_KEYS})

    @staticmethod
    def concatenate(parts):
        out = {f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(FrameSolutions)
               if f.name != 'quality'}
        return FrameSolutions(quality={key: np.concatenate([p.quality[key] for p in parts]) for key in QUALITY_KEYS},
                              **out)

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

        prior, prior_fridx = None, None
        for i, fridx in enumerate(fridxs):
            obs = self.source.observations(fridx)
            out.n_cams[i] = np.count_nonzero(obs.cam_valid)
            if prior is not None and fridx - prior_fridx > o['prior_max_gap']:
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
                for key in QUALITY_KEYS:
                    out.quality[key][i, k] = getattr(cand, key)
            if res.best is not None and not res.ambiguous:
                prior, prior_fridx = (res.best.R, res.best.t), fridx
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
def resolve_ambiguities(solutions, fridxs, model_points, tracking_opts=None):
    """Chooses one candidate per frame. Returns (selected candidate index (-1: none), status, flags).

    Unambiguous frames take their best candidate. Ambiguous frames take the candidate that continues the closest
    decided frame, if one candidate clearly does so and the others do not. Decided ambiguous frames then serve as
    neighbors themselves, so a run of ambiguous frames is decided from both of its ends inwards.
    """
    o = _tracking_opts(tracking_opts)
    s = solutions
    n = len(fridxs)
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
            gap = int(fridxs[i] - fridxs[anchor])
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
    flags[decided[find_jumps(fridxs, s.R[idx, sel], s.t[idx, sel], model_points, decided, o)]] |= FLAG_JUMP
    return selected, status, flags


def find_jumps(fridxs, R, t, model_points, decided, tracking_opts=None, only=None):
    """Poses that fit to neither neighbor: far from both the previous and the next pose.

    R, t: one pose per frame of fridxs. decided: increasing positions of the frames that have a pose. only: look at
    these elements of decided (default: all). Returns a bool per element of decided."""
    o = _tracking_opts(tracking_opts)
    jumps = np.zeros(len(decided), dtype=bool)
    for j in range(len(decided)) if only is None else only:
        i, far = decided[j], []
        for jj in (j - 1, j + 1):
            if 0 <= jj < len(decided):
                i2 = decided[jj]
                gap = abs(int(fridxs[i2] - fridxs[i]))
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
    selected, status, flags = resolve_ambiguities(sol, fridxs, model.space_coords, tracking_opts)

    n = len(fridxs)
    idx, sel = np.arange(n), np.maximum(selected, 0)
    ok = selected >= 0
    R = np.where(ok[:, None, None], sol.R[idx, sel], np.nan)
    t = np.where(ok[:, None], sol.t[idx, sel], np.nan)
    quality = {key: np.where(ok, sol.quality[key][idx, sel], np.nan).astype(np.float32) for key in QUALITY_KEYS}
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
                          times=None if framemap.times is None else framemap.times[fridxs],
                          candidates=candidates, meta=full_meta)


# ---------------------------------------------------------------------------------------------------------------------
# Changing the object model of an existing tracking
# ---------------------------------------------------------------------------------------------------------------------
def model_transform(old_model, new_model, tol=0.15, min_leds=4):
    """Rigid transform between two models of the same object: x_old = Rm @ x_new + tm.

    The models may differ in coordinate system, LED order and number of LEDs, as long as at least min_leds LEDs are
    at the same place (within tol) in both. Returns (Rm, tm, n_common), or (None, None, n_common) if they do not fit.
    """
    old, new = np.asarray(old_model.space_coords), np.asarray(new_model.space_coords)
    Rm, tm, assignment, n_common = register_points(old, new, tol)
    if Rm is None or n_common < min(min_leds, len(old), len(new)):
        return None, None, n_common
    return Rm, tm, n_common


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
