"""Tracking over frames: per-frame poses, resolution of ambiguous frames from their neighbors, result files."""
import logging
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from multitrackpy import detection, objectmodel, provenance
from multitrackpy.pose import PoseSolver, get_default_pose_opts, register_points
from multitrackpy.progress import Progress

logger = logging.getLogger(__name__)

# Frame status
STATUS_FAILED = 0  # No pose (R, t are NaN)
STATUS_OK = 1  # Unambiguous pose
STATUS_RESOLVED = 2  # Ambiguous frame, decided by neighboring frames
STATUS_AMBIGUOUS = 3  # Ambiguous frame that could not be decided (R, t are NaN, candidates are kept)
STATUS_NAMES = {STATUS_FAILED: 'failed', STATUS_OK: 'ok', STATUS_RESOLVED: 'resolved', STATUS_AMBIGUOUS: 'ambiguous'}

# Flags (bit mask)
FLAG_AMBIGUOUS = 1  # Several clearly different poses explained the frame about equally well
FLAG_JUMP = 2  # Pose is far from the poses of both neighboring frames

QUALITY_COLUMNS = ('score', 'n_obs', 'n_single', 'n_leds', 'n_leds_multi', 'rms', 'n_unexplained')
QUALITY_DECIMALS = {'score': 2, 'n_obs': 0, 'n_single': 0, 'n_leds': 0, 'n_leds_multi': 0, 'rms': 2,
                    'n_unexplained': 0, 'detection_type': 0, 'legacy_error': 1, 'legacy_error3d': 4}
POSITION_COLUMNS = ('x', 'y', 'z')
ROTATION_COLUMNS = ('rx', 'ry', 'rz')
COLUMN_DESCRIPTIONS = {
    'fridx': 'frame index, 0-based',
    'time': 'frame time (only if frame times were given)',
    'status': '0: failed, 1: ok, 2: ambiguous frame decided by its neighbors, 3: ambiguous and undecided',
    'flags': 'bit mask, 1: frame was ambiguous, 2: pose jumps relative to both neighboring frames',
    'n_cams': 'cameras with a usable frame',
    'x, y, z': 'position of the model origin in world coordinates (calibration units)',
    'rx, ry, rz': 'rotation vector model -> world (rad)',
    'score': 'LED views (LED x camera) explained by the pose, weighted by their fit',
    'n_obs': 'LED views matched',
    'n_single': 'LED views matched with a blob of their own',
    'n_leds': 'different LEDs matched',
    'n_leds_multi': 'LEDs matched in at least two cameras',
    'rms': 'rms reprojection error (px)',
    'n_unexplained': 'blobs near the object that the pose does not explain',
    'detection_type': 'legacy mode only, as in MTT files; 0: image fit from the previous frame, 1: triangulation and '
                      'distance matching (python detection v1), 2: image fit from the following frame',
    'legacy_error': 'legacy mode only; mean image error of the fit (types 0, 2; not in pixels)',
    'legacy_error3d': 'legacy mode only; largest 3d distance of a matched LED to its triangulated point (type 1)',
    'match': 'optional; per camera (separated by |) one digit per LED, 0: not found, 1: found, 2: found in a blob '
             'shared with other LEDs',
}


def get_default_output_opts():
    return {
        'decimals_position': 4,  # Decimal digits of x, y, z (calibration units; 4: 1 um for a calibration in cm)
        'decimals_rotation': 5,  # Decimal digits of the rotation vector (rad; 5: < 1 um at 5 cm from the origin)
        'decimals_time': 6,  # Decimal digits of the frame times
        'match': False,  # Write which LED was found in which camera (larger files; can be recomputed)
    }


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


@dataclass
class TrackingResult:
    """Poses per frame. X_world = R[i] @ x_model + t[i]. Failed frames are NaN."""
    fridx: np.ndarray  # (n,) 0-based frame index
    R: np.ndarray  # (n, 3, 3)
    t: np.ndarray  # (n, 3)
    status: np.ndarray  # (n,) STATUS_*
    flags: np.ndarray  # (n,) bit mask of FLAG_*
    quality: dict  # QUALITY_COLUMNS -> (n,)
    # (n, n_cams, n_leds) 0: LED not found in camera, 1: found, 2: found in a blob shared with others. None if loaded
    # from a file that was written without it.
    match: np.ndarray
    n_cams: np.ndarray  # (n,) number of cameras with a usable frame
    model: objectmodel.ObjectModel
    times: np.ndarray = None  # (n,) time of each frame, if frame times were given
    candidates: dict = field(default_factory=dict)  # Alternative poses of ambiguous frames: index, fridx, R, t, score
    meta: dict = field(default_factory=dict)
    output_opts: dict = None  # Options the file was written with (if loaded); defaults of save()
    header: dict = None  # Comment header of the files: version and the files the result was made from (provenance.py)

    def led_positions(self):
        """World positions of all LEDs, (n, n_leds, 3)."""
        return np.einsum('nij,lj->nli', self.R, self.model.space_coords) + self.t[:, None, :]

    def summary(self):
        n = len(self.fridx)
        parts = [f"{STATUS_NAMES[s]}: {np.count_nonzero(self.status == s)}" for s in STATUS_NAMES]
        return f"{n} frames - " + ", ".join(parts) + f", jump flags: {np.count_nonzero(self.flags & FLAG_JUMP)}"

    def save(self, filename, output_opts=None):
        """Writes the poses as tab separated text, such that results can be kept under version control.

        filename: the pose table (e.g. X_poses.csv). Next to it, X_poses.yml (description of the table, object model,
        options and sources) and X_poses_candidates.csv (candidate poses of ambiguous frames) are written.
        All three start with the comment header (lines starting with #, see provenance.py), if the result has one.
        """
        header = provenance.format_header(self.header)
        o = get_default_output_opts()
        o.update(self.output_opts or {})
        o.update(output_opts or {})
        csv_file, info_file, cand_file = result_files(filename)
        dp, dr = int(o['decimals_position']), int(o['decimals_rotation'])

        columns = [('fridx', _fmt_int(self.fridx))]
        if self.times is not None:
            columns.append(('time', _fmt_float(self.times, o['decimals_time'])))
        columns += [('status', _fmt_int(self.status)), ('flags', _fmt_int(self.flags)),
                    ('n_cams', _fmt_int(self.n_cams))]
        rvec = rotation_vectors(self.R)
        columns += [(name, _fmt_float(self.t[:, k], dp)) for k, name in enumerate(POSITION_COLUMNS)]
        columns += [(name, _fmt_float(rvec[:, k], dr)) for k, name in enumerate(ROTATION_COLUMNS)]
        # Standard quality columns first, then any others (e.g. of the legacy mode)
        keys = [key for key in QUALITY_COLUMNS if key in self.quality]
        keys += [key for key in self.quality if key not in QUALITY_COLUMNS]
        columns += [(key, _fmt_float(self.quality[key], QUALITY_DECIMALS.get(key, 3))) for key in keys]
        if o['match'] and self.match is not None:
            columns.append(('match', _fmt_match(self.match)))
        _write_table(csv_file, columns, header)

        c = self.candidates
        if len(c.get('fridx', ())):
            i_frame, i_cand = np.nonzero(np.all(np.isfinite(c['t']), axis=2))
            rvec = rotation_vectors(c['R'][i_frame, i_cand])
            t = c['t'][i_frame, i_cand]
            columns = [('fridx', _fmt_int(c['fridx'][i_frame])), ('candidate', _fmt_int(i_cand)),
                       ('selected', _fmt_int(c['selected'][i_frame] == i_cand))]
            columns += [(name, _fmt_float(t[:, k], dp)) for k, name in enumerate(POSITION_COLUMNS)]
            columns += [(name, _fmt_float(rvec[:, k], dr)) for k, name in enumerate(ROTATION_COLUMNS)]
            columns.append(('score', _fmt_float(c['score'][i_frame, i_cand], QUALITY_DECIMALS['score'])))
        else:
            columns = [(name, []) for name in ('fridx', 'candidate', 'selected') + POSITION_COLUMNS +
                       ROTATION_COLUMNS + ('score',)]
        _write_table(cand_file, columns, header)

        info = {
            'format': 'multitrackpy-poses',
            'version': 2,
            'files': {'poses': csv_file.name, 'candidates': cand_file.name},
            'convention': 'X_world = R @ x_model + t, with t = (x, y, z) and R = rotation matrix of the rotation '
                          'vector (rx, ry, rz) (axis * angle in rad, as in cv2.Rodrigues or '
                          'scipy.spatial.transform.Rotation.from_rotvec). World: calibration coordinate system and '
                          'units. fridx is 0-based. Frames without pose are nan.',
            'columns': COLUMN_DESCRIPTIONS,
            'status': dict(STATUS_NAMES),
            'flag_bits': {'ambiguous': FLAG_AMBIGUOUS, 'jump': FLAG_JUMP},
            'output_opts': o,
            'model': self.model.to_dict(),
            'meta': self.meta,
        }
        with open(info_file, 'w') as f:
            f.write(header)
            yaml.safe_dump(objectmodel._to_builtin(info), f, sort_keys=False, default_flow_style=None,  # noqa
                           width=110)

    @staticmethod
    def load(filename):
        csv_file, info_file, cand_file = result_files(filename)
        with open(info_file, 'r') as f:
            info = yaml.safe_load(f)
        if info.get('format') != 'multitrackpy-poses':
            raise ValueError(f"{info_file} does not describe a multitrackpy pose file")
        model = objectmodel.ObjectModel.from_dict(info['model'])
        tab = _read_table(csv_file)
        n = len(tab['fridx'])
        known = set(('fridx', 'time', 'status', 'flags', 'n_cams', 'match') + POSITION_COLUMNS + ROTATION_COLUMNS +
                    QUALITY_COLUMNS)
        match = None
        if 'match' in tab:
            match = _parse_match(tab['match'], model.n_leds)

        cand = _read_table(cand_file) if cand_file.is_file() else {'fridx': np.zeros(0)}
        fridx = tab['fridx'].astype(np.int64)
        cand_fridx = np.unique(cand['fridx'].astype(np.int64))
        m = len(cand_fridx)
        K = int(cand['candidate'].max()) + 1 if m else 1
        candidates = {'index': np.searchsorted(fridx, cand_fridx), 'fridx': cand_fridx,
                      'R': np.full((m, K, 3, 3), np.nan), 't': np.full((m, K, 3), np.nan),
                      'score': np.full((m, K), np.nan, dtype=np.float32), 'selected': np.full(m, -1)}
        if m:
            i_frame, i_cand = np.searchsorted(cand_fridx, cand['fridx'].astype(np.int64)), cand['candidate'].astype(int)
            candidates['t'][i_frame, i_cand] = np.stack([cand[k] for k in POSITION_COLUMNS], axis=1)
            candidates['R'][i_frame, i_cand] = rotation_matrices(np.stack([cand[k] for k in ROTATION_COLUMNS],
                                                                          axis=1))
            candidates['score'][i_frame, i_cand] = cand['score']
            sel = cand['selected'] > 0
            candidates['selected'][i_frame[sel]] = i_cand[sel]

        return TrackingResult(
            fridx=fridx, R=rotation_matrices(np.stack([tab[k] for k in ROTATION_COLUMNS], axis=1)),
            t=np.stack([tab[k] for k in POSITION_COLUMNS], axis=1).reshape(n, 3),
            status=tab['status'].astype(np.int8), flags=tab['flags'].astype(np.uint8),
            quality={key: tab[key].astype(np.float32) if key in tab else np.full(n, np.nan, dtype=np.float32)
                     for key in list(QUALITY_COLUMNS) + [k for k in tab if k not in known]},
            match=match, n_cams=tab['n_cams'].astype(np.int8), model=model, times=tab.get('time'),
            candidates=candidates, meta=info.get('meta') or {}, output_opts=info.get('output_opts'),
            header=provenance.read_header(csv_file))


# ---------------------------------------------------------------------------------------------------------------------
# Text tables
# ---------------------------------------------------------------------------------------------------------------------
def result_files(filename):
    """(pose table, description, candidate table) for the name of a pose table."""
    filename = Path(filename)
    return filename, filename.with_suffix('.yml'), filename.with_name(filename.stem + '_candidates.csv')


def rotation_vectors(R):
    """Rotation matrices (n, 3, 3) -> rotation vectors (n, 3). NaN stays NaN."""
    R = np.asarray(R, dtype=float).reshape(-1, 3, 3)
    rvec = np.full((R.shape[0], 3), np.nan)
    ok = np.all(np.isfinite(R), axis=(1, 2))
    if np.any(ok):
        rvec[ok] = Rotation.from_matrix(R[ok]).as_rotvec()
    return rvec


def rotation_matrices(rvec):
    """Rotation vectors (n, 3) -> rotation matrices (n, 3, 3). NaN stays NaN."""
    rvec = np.asarray(rvec, dtype=float).reshape(-1, 3)
    R = np.full((rvec.shape[0], 3, 3), np.nan)
    ok = np.all(np.isfinite(rvec), axis=1)
    if np.any(ok):
        R[ok] = Rotation.from_rotvec(rvec[ok]).as_matrix()
    return R


def _fmt_int(values):
    return np.char.mod('%d', np.asarray(values).astype(np.int64))


def _fmt_float(values, decimals):
    # Rounding first and adding 0 avoids "-0.0000"
    return np.char.mod(f'%.{int(decimals)}f', np.round(np.asarray(values, dtype=float), int(decimals)) + 0.0)


def _fmt_match(match):
    """(n, n_cams, n_leds) -> strings like 11201100|00111111|...: one digit per LED, cameras separated by |."""
    n, n_cams, n_leds = match.shape
    chars = np.full((n, n_cams * (n_leds + 1) - 1), ord('|'), dtype=np.uint8)
    for i_cam in range(n_cams):
        chars[:, i_cam * (n_leds + 1):i_cam * (n_leds + 1) + n_leds] = match[:, i_cam] + ord('0')
    return np.ascontiguousarray(chars).view(f'S{chars.shape[1]}').ravel().astype(str)


def _parse_match(strings, n_leds):
    n = len(strings)
    if n == 0:
        return np.zeros((0, 0, n_leds), dtype=np.int8)
    width = len(strings[0])
    chars = np.array(strings, dtype=f'S{width}').view(np.uint8).reshape(n, width)
    n_cams = (width + 1) // (n_leds + 1)
    return np.stack([chars[:, i * (n_leds + 1):i * (n_leds + 1) + n_leds] for i in range(n_cams)],
                    axis=1).astype(np.int8) - ord('0')


def _write_table(filename, columns, header=''):
    with open(filename, 'w', newline='\n') as f:
        f.write(header)
        f.write('\t'.join(name for name, _ in columns) + '\n')
        for row in zip(*[values for _, values in columns]):
            f.write('\t'.join(row) + '\n')


def _read_table(filename):
    """Tab separated table -> dict of columns (float, except for the match column).

    The file may start with comment lines (#); the first other line holds the column names."""
    n_comments = 0
    with open(filename, 'r') as f:
        line = f.readline()
        while line.startswith('#'):
            n_comments += 1
            line = f.readline()
        names = line.rstrip('\n').split('\t')
        has_data = bool(f.readline().strip())
    numeric = [i for i, name in enumerate(names) if name != 'match']
    if not has_data:
        return {name: np.zeros(0) for name in names}
    skip = n_comments + 1
    data = np.loadtxt(filename, delimiter='\t', skiprows=skip, usecols=numeric, ndmin=2, comments=None)
    table = {names[i]: data[:, k] for k, i in enumerate(numeric)}
    if 'match' in names:
        table['match'] = np.loadtxt(filename, delimiter='\t', skiprows=skip, usecols=[names.index('match')],
                                    dtype=str, ndmin=1, comments=None)
    return table


# ---------------------------------------------------------------------------------------------------------------------
# Per-frame solving (parallel over chunks of frames)
# ---------------------------------------------------------------------------------------------------------------------
_worker = {}


def _init_worker(detections, rig, model_points, framemap, pose_opts, tracking_opts, init=None):
    _worker.update(detections=detections, framemap=framemap, tracking_opts=tracking_opts, init=init,
                   solver=PoseSolver(rig, model_points, pose_opts))


def frame_observations(solver, detections, framemap, fridx):
    blobs = framemap.get_blobs(detections, fridx)
    uv = [None if b is None else b[1] for b in blobs]
    rad = [None if b is None else np.sqrt(b[0][:, detection.AREA] / np.pi) for b in blobs]
    return solver.make_observations(uv, rad)


def _solve_chunk(fridxs):
    solver, o = _worker['solver'], _worker['tracking_opts']
    n, K = len(fridxs), solver.opts['max_alternatives']
    out = {
        'R': np.full((n, K, 3, 3), np.nan), 't': np.full((n, K, 3), np.nan),
        'ambiguous': np.zeros(n, dtype=bool), 'n_cand': np.zeros(n, dtype=np.int8),
        'n_cams': np.zeros(n, dtype=np.int8),
        'match': np.zeros((n, K, solver.rig.n_cams, solver.n_leds), dtype=np.int8),
    }
    for key in QUALITY_COLUMNS:
        out[key] = np.full((n, K), np.nan, dtype=np.float32)

    init = _worker.get('init')
    if init is not None:
        pos = np.searchsorted(init['fridx'], fridxs)
        pos[pos >= len(init['fridx'])] = 0
        has_init = (init['fridx'][pos] == fridxs) & np.isfinite(init['t'][pos, 0])

    prior, prior_fridx = None, None
    for i, fridx in enumerate(fridxs):
        obs = frame_observations(solver, _worker['detections'], _worker['framemap'], fridx)
        out['n_cams'][i] = np.count_nonzero(obs.cam_valid)
        if prior is not None and fridx - prior_fridx > o['prior_max_gap']:
            prior = None
        res = None
        if init is not None and has_init[i]:
            # A pose is known from an earlier tracking: it only has to be refined. That earlier tracking has
            # already decided between alternatives, so no search is needed, unless the pose does not hold.
            res = solver.solve(obs, prior=(init['R'][pos[i]], init['t'][pos[i]]), search=False)
            if res.best is None:
                res = None
        if res is None:
            search = prior is None or i % o['search_interval'] == 0
            res = solver.solve(obs, prior=prior, search=search)
            if not search and (res.best is None):
                res = solver.solve(obs, prior=None, search=True)
        out['n_cand'][i] = len(res.candidates)
        out['ambiguous'][i] = res.ambiguous
        for k, cand in enumerate(res.candidates):
            out['R'][i, k], out['t'][i, k], out['match'][i, k] = cand.R, cand.t, cand.match
            for key in QUALITY_COLUMNS:
                out[key][i, k] = getattr(cand, key)
        if res.best is not None and not res.ambiguous:
            prior, prior_fridx = (res.best.R, res.best.t), fridx
    return out


def solve_frames(detections, rig, model, framemap, fridxs, pose_opts=None, tracking_opts=None, n_cpu=1,
                 progress=True, init=None):
    """Solves all frames independently (apart from using the previous pose as an additional hypothesis).

    init: {'fridx': (m,) sorted, 'R': (m, 3, 3), 't': (m, 3)} poses to start from (NaN: none), see track().
    """
    o = get_default_tracking_opts()
    if tracking_opts is not None:
        o.update(tracking_opts)
    fridxs = np.asarray(fridxs, dtype=np.int64)
    chunks = [fridxs[i:i + o['chunk_size']] for i in range(0, len(fridxs), o['chunk_size'])]
    initargs = (detections, rig, model.space_coords, framemap, pose_opts, o, init)
    parts = []
    with Progress(len(fridxs), "Solving poses", progress) as bar:
        if n_cpu > 1 and len(chunks) > 1:
            with Pool(n_cpu, initializer=_init_worker, initargs=initargs) as pool:
                for part in pool.imap(_solve_chunk, chunks):
                    parts.append(part)
                    bar.update(len(part['ambiguous']))
        else:
            _init_worker(*initargs)
            for chunk in chunks:
                parts.append(_solve_chunk(chunk))
                bar.update(len(parts[-1]['ambiguous']))
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


# ---------------------------------------------------------------------------------------------------------------------
# Decisions over time
# ---------------------------------------------------------------------------------------------------------------------
def _led_distance(model, R1, t1, R2, t2):
    return float(np.linalg.norm((model @ R1.T + t1) - (model @ R2.T + t2), axis=1).max())


def resolve_ambiguities(raw, fridxs, model_points, tracking_opts=None):
    """Chooses one candidate per frame. Returns (selected candidate index (-1: none), status, flags).

    Unambiguous frames take their best candidate. Ambiguous frames take the candidate that continues the closest
    decided frame, if one candidate clearly does so and the others do not. Decided ambiguous frames then serve as
    neighbors themselves, so a run of ambiguous frames is decided from both of its ends inwards.
    """
    o = get_default_tracking_opts()
    if tracking_opts is not None:
        o.update(tracking_opts)
    n = len(fridxs)
    has_pose = raw['n_cand'] > 0
    ambiguous = raw['ambiguous'] & has_pose
    selected = np.where(has_pose & ~ambiguous, 0, -1)
    status = np.where(selected == 0, STATUS_OK, STATUS_FAILED).astype(np.int8)
    status[ambiguous] = STATUS_AMBIGUOUS
    flags = np.where(ambiguous, FLAG_AMBIGUOUS, 0).astype(np.uint8)

    def limit(gap):
        return o['max_step_base'] + o['max_step'] * abs(gap)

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
            Ra, ta = raw['R'][anchor, selected[anchor]], raw['t'][anchor, selected[anchor]]
            dist = np.array([_led_distance(model_points, raw['R'][i, k], raw['t'][i, k], Ra, ta)
                             for k in range(raw['n_cand'][i])])
            k_best = int(np.argmin(dist))
            second = np.min(np.delete(dist, k_best)) if len(dist) > 1 else np.inf
            if dist[k_best] <= limit(gap) and (second > limit(gap) or second >= 3 * dist[k_best]):
                selected[i] = k_best
                status[i] = STATUS_RESOLVED
                anchor = i

    # Poses that fit to neither neighbor
    decided = np.flatnonzero(selected >= 0)
    for j, i in enumerate(decided):
        far = []
        for jj in (j - 1, j + 1):
            if 0 <= jj < len(decided):
                i2 = decided[jj]
                gap = int(fridxs[i2] - fridxs[i])
                if abs(gap) <= o['prior_max_gap']:
                    far.append(_led_distance(model_points, raw['R'][i, selected[i]], raw['t'][i, selected[i]],
                                             raw['R'][i2, selected[i2]], raw['t'][i2, selected[i2]]) > limit(gap))
        if len(far) == 2 and all(far):
            flags[i] |= FLAG_JUMP
    return selected, status, flags


def track(detections, rig, model, framemap, fridxs=None, pose_opts=None, tracking_opts=None, n_cpu=1, progress=True,
          meta=None, init=None):
    """Tracks the object model over the given frames (default: all frames of the frame map).

    init: optional {'fridx', 'R', 't'} poses (for this model) of an earlier tracking. Frames that have one are only
    refined from it; they are searched from scratch only if that pose does not hold.
    """
    if fridxs is None:
        fridxs = np.arange(framemap.n_frames)
    fridxs = np.asarray(fridxs, dtype=np.int64)
    detections.set_rig(rig, n_cpu=n_cpu)
    raw = solve_frames(detections, rig, model, framemap, fridxs, pose_opts, tracking_opts, n_cpu, progress, init)
    selected, status, flags = resolve_ambiguities(raw, fridxs, model.space_coords, tracking_opts)

    n = len(fridxs)
    idx, sel = np.arange(n), np.maximum(selected, 0)
    ok = selected >= 0
    R = np.where(ok[:, None, None], raw['R'][idx, sel], np.nan)
    t = np.where(ok[:, None], raw['t'][idx, sel], np.nan)
    quality = {key: np.where(ok, raw[key][idx, sel], np.nan).astype(np.float32) for key in QUALITY_COLUMNS}
    match = np.where(ok[:, None, None], raw['match'][idx, sel], 0).astype(np.int8)

    # Keep all candidates of ambiguous frames, e.g. for manual decisions
    amb = np.flatnonzero(flags & FLAG_AMBIGUOUS)
    candidates = {
        'index': amb, 'fridx': fridxs[amb], 'R': raw['R'][amb], 't': raw['t'][amb], 'score': raw['score'][amb],
        'selected': selected[amb],
    }
    pose_opts_full = get_default_pose_opts()
    if pose_opts is not None:
        pose_opts_full.update(pose_opts)
    tracking_opts_full = get_default_tracking_opts()
    if tracking_opts is not None:
        tracking_opts_full.update(tracking_opts)
    full_meta = {'pose_opts': pose_opts_full, 'tracking_opts': tracking_opts_full,
                 'detection_opts': detections.opts}
    if meta is not None:
        full_meta.update(meta)
    return TrackingResult(fridx=fridxs, R=R, t=t, status=status, flags=flags, quality=quality, match=match,
                          n_cams=raw['n_cams'], model=model,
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
    Returns (init, n_common); init is None if the models do not fit to each other.
    """
    Rm, tm, n_common = model_transform(result.model, new_model, tol)
    if Rm is None:
        return None, n_common
    order = np.argsort(result.fridx)
    R, t = result.R[order], result.t[order]
    return {'fridx': np.asarray(result.fridx)[order], 'R': R @ Rm, 't': R @ tm + t}, n_common


# ---------------------------------------------------------------------------------------------------------------------
# Object model from detections
# ---------------------------------------------------------------------------------------------------------------------
def build_model_from_detections(detections, rig, framemap, fridxs=None, model_opts=None, pose_opts=None, unit=None,
                                n_cpu=1):
    """Builds the object model automatically from (a sample of) detected frames.

    1. Clean blobs (single, seen by several cameras, unambiguous) are triangulated per frame, and the points that
       move rigidly together over the frames give a first, usually incomplete, rigid model.
    2. With this model, the pose in each frame is solved. Knowing the poses, every blob of every frame is a ray in
       object coordinates, and all light sources that are fixed to the object show up as points where rays of many
       frames meet - also those that are hardly ever seen cleanly in a single frame. This is repeated with the
       completed set of points.
    3. Of these rigid points, the LEDs on the three struts are selected, and brought into canonical coordinates.
    """
    o = objectmodel.get_default_model_opts()
    if model_opts is not None:
        o.update(model_opts)
    detections.set_rig(rig, n_cpu=n_cpu)
    if fridxs is None:
        fridxs = usable_fridxs(detections, framemap)
    fridxs = np.asarray(fridxs)
    if len(fridxs) > o['max_frames']:
        fridxs = fridxs[np.linspace(0, len(fridxs) - 1, o['max_frames']).astype(int)]

    point_sets = []
    for fridx in fridxs:
        blobs = framemap.get_blobs(detections, int(fridx))
        point_sets.append(objectmodel.triangulate_clean(rig, [None if b is None else b[1] for b in blobs],
                                                        [None if b is None else b[0] for b in blobs], o))
    points, support, spread, n_registered, n_used = objectmodel.build_rigid_points(point_sets, o)
    info = {'fridx_range': [int(fridxs[0]), int(fridxs[-1])], 'n_frames_sampled': int(len(fridxs)),
            'n_frames_clean': int(n_used), 'n_frames_registered': int(n_registered)}

    for i_round in range(o['discover_rounds']):
        raw = solve_frames(detections, rig, objectmodel.ObjectModel(points), framemap, fridxs, pose_opts,
                           {'search_interval': 1}, n_cpu=n_cpu, progress=False)
        good = np.flatnonzero((raw['n_cand'] > 0) & ~raw['ambiguous'])
        if len(good) < 10:
            logger.warning(f"Object model: only {len(good)} frames could be solved with the first rigid model, "
                           f"the model is not completed from poses.")
            break
        points, support, spread = locate_rigid_points(detections, rig, framemap, fridxs[good], raw['R'][good, 0],
                                                      raw['t'][good, 0], points, o)
        info['n_frames_solved'] = int(len(good))
        logger.info(f"Object model: round {i_round}: {len(good)}/{len(fridxs)} frames solved, "
                    f"{len(points)} rigid points, seen in {support.tolist()} frames")
    return objectmodel.finalize_model(points, support, spread, info=info, unit=unit, opts=o)


def locate_rigid_points(detections, rig, framemap, fridxs, R, t, points, opts):
    """Locates light sources that are fixed to the object, from frames with known pose.

    points: (K, 3) known rigid points in object coordinates. Further ones are discovered.
    Returns (points, support: number of frames in which each point is seen, spread: rms distance of the rays of its
    views from the point).
    """
    from scipy.spatial import cKDTree
    o = opts
    solver = PoseSolver(rig, points)
    n = len(fridxs)
    all_obs, found = [], []
    for i, fridx in enumerate(fridxs):
        obs = frame_observations(solver, detections, framemap, int(fridx))
        all_obs.append(obs)
        found.append((solver.triangulate(obs) - t[i]) @ R[i])

    # Discover: places in object coordinates where triangulated points of many frames accumulate
    min_count = max(10, o['discover_min_fraction'] * n)
    left = np.concatenate(found)
    left = left[np.linalg.norm(left, axis=1) < 10 * max(np.linalg.norm(points, axis=1).max(), 1)]
    points = np.asarray(points, dtype=float)
    while len(left) >= min_count:
        far = cKDTree(points).query(left)[0] > o['min_led_dist']
        left = left[far]
        if len(left) < min_count:
            break
        tree = cKDTree(left)
        counts = tree.query_ball_point(left, o['discover_radius'], return_length=True)
        i_best = int(np.argmax(counts))
        if counts[i_best] < min_count:
            break
        points = np.vstack((points, np.median(left[tree.query_ball_point(left[i_best], o['discover_radius'])],
                                              axis=0)))

    # Locate: each point is where the rays of its views meet. Twice, with a narrowing gate; then statistics only.
    support, spread, rank = None, None, None
    for gate, update in ((2 * o['discover_gate'], True), (o['discover_gate'], True), (o['discover_gate'], False)):
        K = len(points)
        A, b = np.zeros((K, 3, 3)), np.zeros((K, 3))
        support, sq_sum, n_views = np.zeros(K, dtype=int), np.zeros(K), np.zeros(K, dtype=int)
        together = np.zeros((K, K), dtype=int)  # views (camera frames) in which two points are both seen
        for i, obs in enumerate(all_obs):
            P, z = rig.project_virtual(points @ R[i].T + t[i])
            with np.errstate(invalid='ignore'):
                D = np.linalg.norm(P[:, :, None, :] - obs.uv[:, None, :, :], axis=-1)
            D[~np.isfinite(D)] = np.inf
            D[z <= 0] = np.inf
            nb = D.argmin(axis=2)
            seen = np.take_along_axis(D, nb[:, :, None], axis=2)[:, :, 0] <= gate
            c_idx, k_idx = np.nonzero(seen)
            if len(c_idx) == 0:
                continue
            if rank is not None and len(c_idx) > 1:
                # A blob is the view of one point only: of the best established one that claims it. This removes
                # ghost points, which arise where rays to two different LEDs happen to cross, and own no blob.
                order = np.argsort(rank[k_idx], kind='stable')
                _, first = np.unique((c_idx * D.shape[2] + nb[c_idx, k_idx])[order], return_index=True)
                win = order[first]
                seen = np.zeros_like(seen)
                seen[c_idx[win], k_idx[win]] = True
                c_idx, k_idx = c_idx[win], k_idx[win]
            support += seen.any(axis=0)
            together += seen.T.astype(int) @ seen.astype(int)
            rays =np.array([obs.rays[c][nb[c, k]] for c, k in zip(c_idx, k_idx)]) @ R[i]
            origins = (rig.centers[c_idx] - t[i]) @ R[i]
            Pm = np.eye(3)[None] - rays[:, :, None] * rays[:, None, :]
            np.add.at(A, k_idx, Pm)
            np.add.at(b, k_idx, np.einsum('nij,nj->ni', Pm, origins))
            np.add.at(sq_sum, k_idx, np.sum(np.einsum('nij,nj->ni', Pm, points[k_idx] - origins) ** 2, axis=1))
            np.add.at(n_views, k_idx, 1)
        spread = np.sqrt(sq_sum / np.maximum(n_views, 1))
        keep = (support >= min_count) & (n_views >= 3)
        if update:
            points = np.array([np.linalg.solve(A[k], b[k]) for k in np.flatnonzero(keep)]).reshape(-1, 3)
            # Two points that ended up in the same place are one
            order = np.argsort(-support[keep], kind='stable')
            chosen = []
            for k in order:
                if all(np.linalg.norm(points[k] - points[c]) > o['min_led_dist'] for c in chosen):
                    chosen.append(k)
            points = points[sorted(chosen)]
            rank = np.argsort(np.argsort(-support[keep][sorted(chosen)], kind='stable'))  # 0: best established
        else:
            keep &= ~_merged_led_phantoms(points, n_views, together, o)
            points, support, spread = points[keep], support[keep], spread[keep]
    return points, support, spread


def _merged_led_phantoms(points, n_views, together, o):
    """Finds rigid "points" that are only the common blob of two LEDs that merge in the image.

    Two LEDs that often merge into one blob produce an apparent light source between them. It gives itself away by
    never being seen together with its two LEDs in the same image: where they are separate, it is not there.
    """
    K = len(points)
    phantom = np.zeros(K, dtype=bool)
    for m in range(K):
        for a in range(K):
            for b in range(a + 1, K):
                if m == a or m == b or n_views[m] == 0:
                    continue
                ab = points[b] - points[a]
                s = (points[m] - points[a]) @ ab / (ab @ ab)
                if not 0.1 < s < 0.9 or np.linalg.norm(points[m] - points[a] - s * ab) > 1.5 * o['discover_radius']:
                    continue
                if together[m, a] < 0.2 * n_views[m] and together[m, b] < 0.2 * n_views[m]:
                    phantom[m] = True
    return phantom


def usable_fridxs(detections, framemap, min_cams=2):
    """Frame indices for which at least min_cams cameras have a processed frame."""
    n_ok = np.zeros(framemap.n_frames, dtype=int)
    for i_cam in range(framemap.n_cams):
        f0 = framemap.frame0[:, i_cam]
        ok = f0 >= 0
        ok[ok] = detections.status[i_cam][f0[ok]] == detection.STATUS_OK
        n_ok += ok
    return np.flatnonzero(n_ok >= min_cams)
