"""Tracking results: poses per frame, and the text files they are stored in.

Independent of how the poses were found: every tracking method returns a TrackingResult.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np

from multitrackpy import geometry, options, provenance, textio
from multitrackpy.objectmodel import ObjectModel

# Frame status
STATUS_FAILED = 0  # No pose (R, t are NaN)
STATUS_OK = 1  # Unambiguous pose
STATUS_RESOLVED = 2  # Ambiguous frame, decided by neighboring frames
STATUS_AMBIGUOUS = 3  # Ambiguous frame that could not be decided (R, t are NaN, candidates are kept)
STATUS_MANUAL = 4  # Pose set by hand (from marked LEDs, or by choosing among the candidates of an ambiguous frame)
STATUS_NAMES = {STATUS_FAILED: 'failed', STATUS_OK: 'ok', STATUS_RESOLVED: 'resolved', STATUS_AMBIGUOUS: 'ambiguous',
                STATUS_MANUAL: 'manual'}

# Flags (bit mask)
FLAG_AMBIGUOUS = 1  # Several clearly different poses explained the frame about equally well
FLAG_JUMP = 2  # Pose is far from the poses of both neighboring frames

POSITION_COLUMNS = ('x', 'y', 'z')
ROTATION_COLUMNS = ('rx', 'ry', 'rz')


class QualityColumn(NamedTuple):
    decimals: int  # Decimal digits in the pose table
    description: str


# Quality measures of a pose, one column of the pose table each. Which of them a result has depends on the tracking
# method. Columns that are not listed here are written with 3 decimal digits and without description; a method
# that brings its own can add them with describe_quality_column().
QUALITY_COLUMNS = {
    'score': QualityColumn(2, 'LED views (LED x camera) explained by the pose, weighted by their fit'),
    'n_obs': QualityColumn(0, 'LED views matched'),
    'n_single': QualityColumn(0, 'LED views matched with a blob of their own'),
    'n_leds': QualityColumn(0, 'different LEDs matched'),
    'n_leds_multi': QualityColumn(0, 'LEDs matched in at least two cameras'),
    'rms': QualityColumn(2, 'rms reprojection error (px)'),
    'n_unexplained': QualityColumn(0, 'blobs near the object that the pose does not explain'),
    'detection_type': QualityColumn(
        0, 'legacy mode only, as in MTT files; 0: image fit from the previous frame, 1: triangulation and '
           'distance matching (python detection v1), 2: image fit from the following frame'),
    'legacy_error': QualityColumn(
        1, 'legacy mode only; mean image error of the fit (types 0, 2; not in pixels)'),
    'legacy_error3d': QualityColumn(
        4, 'legacy mode only; largest 3d distance of a matched LED to its triangulated point (type 1)'),
}
# Columns that every table read from a file has (NaN if the file did not have them)
STANDARD_QUALITY = ('score', 'n_obs', 'n_single', 'n_leds', 'n_leds_multi', 'rms', 'n_unexplained')


def describe_quality_column(name, decimals, description):
    QUALITY_COLUMNS[name] = QualityColumn(int(decimals), description)


def column_descriptions():
    return {
        'fridx': 'frame index, 0-based',
        'time': 'frame time (only if frame times were given)',
        'status': '0: failed, 1: ok, 2: ambiguous frame decided by its neighbors, 3: ambiguous and undecided, '
                  '4: set by hand',
        'flags': 'bit mask, 1: frame was ambiguous, 2: pose jumps relative to both neighboring frames',
        'n_cams': 'cameras with a usable frame',
        'x, y, z': 'position of the model origin in world coordinates (calibration units)',
        'rx, ry, rz': 'rotation vector model -> world (rad)',
        **{name: column.description for name, column in QUALITY_COLUMNS.items()},
        'match': 'optional; per camera (separated by |) one digit per LED, 0: not found, 1: found, 2: found in a '
                 'blob shared with other LEDs',
    }


def get_default_output_opts():
    return {
        'decimals_position': 4,  # Decimal digits of x, y, z (calibration units; 4: 1 um for a calibration in cm)
        'decimals_rotation': 5,  # Decimal digits of the rotation vector (rad; 5: < 1 um at 5 cm from the origin)
        'decimals_time': 6,  # Decimal digits of the frame times
        'match': False,  # Write which LED was found in which camera (larger files; can be recomputed)
    }


@dataclass
class KnownPoses:
    """Poses of some frames that are known before tracking, e.g. from an earlier tracking. NaN: none."""
    fridx: np.ndarray  # (m,) increasing
    R: np.ndarray  # (m, 3, 3)
    t: np.ndarray  # (m, 3)

    def lookup(self, fridxs):
        """For each of fridxs: (index into the known poses, whether there is a pose)."""
        fridxs = np.asarray(fridxs)
        if len(self.fridx) == 0:
            return np.zeros(len(fridxs), dtype=int), np.zeros(len(fridxs), dtype=bool)
        pos = np.searchsorted(self.fridx, fridxs)
        pos[pos >= len(self.fridx)] = 0
        return pos, (self.fridx[pos] == fridxs) & np.isfinite(self.t[pos, 0])


@dataclass
class PoseCandidates:
    """The alternative poses of ambiguous frames (m frames, up to K poses each, best score first; NaN: none)."""
    index: np.ndarray  # (m,) position of the frame in the result
    fridx: np.ndarray  # (m,)
    R: np.ndarray  # (m, K, 3, 3)
    t: np.ndarray  # (m, K, 3)
    score: np.ndarray  # (m, K)
    selected: np.ndarray  # (m,) index of the pose that was chosen, -1: none

    def __len__(self):
        return len(self.fridx)


@dataclass
class TrackingResult:
    """Poses per frame. X_world = R[i] @ x_model + t[i]. Failed frames are NaN."""
    fridx: np.ndarray  # (n,) 0-based frame index
    R: np.ndarray  # (n, 3, 3)
    t: np.ndarray  # (n, 3)
    status: np.ndarray  # (n,) STATUS_*
    flags: np.ndarray  # (n,) bit mask of FLAG_*
    quality: dict  # name of a quality measure (see QUALITY_COLUMNS) -> (n,)
    # (n, n_cams, n_leds) 0: LED not found in camera, 1: found, 2: found in a blob shared with others. None if the
    # method does not provide it, or if loaded from a file that was written without it.
    match: np.ndarray
    n_cams: np.ndarray  # (n,) number of cameras with a usable frame
    model: ObjectModel
    times: np.ndarray = None  # (n,) time of each frame, if frame times were given
    candidates: PoseCandidates = None  # Alternative poses of ambiguous frames
    meta: dict = field(default_factory=dict)
    output_opts: dict = None  # Options the file was written with (if loaded); defaults of save()
    header: dict = None  # Comment header of the files: version and the files the result was made from (provenance.py)

    def led_positions(self):
        """World positions of all LEDs, (n, n_leds, 3)."""
        return np.einsum('nij,lj->nli', self.R, self.model.space_coords) + self.t[:, None, :]

    def transforms(self):
        """The poses as bbo.geometry.RigidTransform (model -> world), NaN for frames without pose."""
        return geometry.rigid_transforms(self.R, self.t)

    def known_poses(self):
        """The poses as starting points for another tracking (see tracker.track)."""
        order = np.argsort(self.fridx)
        return KnownPoses(np.asarray(self.fridx)[order], self.R[order], self.t[order])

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
        o = options.merge(options.merge(get_default_output_opts(), self.output_opts, strict=False), output_opts,
                          name='output options')
        csv_file, info_file, cand_file = result_files(filename)
        dp, dr = int(o['decimals_position']), int(o['decimals_rotation'])
        fmt_int, fmt_float = textio.format_int, textio.format_float

        def pose_columns(R, t):
            rvec = geometry.rotation_vectors(R)
            return ([(name, fmt_float(t[:, k], dp)) for k, name in enumerate(POSITION_COLUMNS)] +
                    [(name, fmt_float(rvec[:, k], dr)) for k, name in enumerate(ROTATION_COLUMNS)])

        columns = [('fridx', fmt_int(self.fridx))]
        if self.times is not None:
            columns.append(('time', fmt_float(self.times, o['decimals_time'])))
        columns += [('status', fmt_int(self.status)), ('flags', fmt_int(self.flags)),
                    ('n_cams', fmt_int(self.n_cams))]
        columns += pose_columns(self.R, self.t)
        # Standard quality columns first, then any others
        keys = [key for key in STANDARD_QUALITY if key in self.quality]
        keys += [key for key in self.quality if key not in STANDARD_QUALITY]
        columns += [(key, fmt_float(self.quality[key], QUALITY_COLUMNS[key].decimals if key in QUALITY_COLUMNS else 3))
                    for key in keys]
        if o['match'] and self.match is not None:
            columns.append(('match', _format_match(self.match)))
        textio.write_table(csv_file, columns, header)

        c = self.candidates
        if c is not None and len(c):
            i_frame, i_cand = np.nonzero(np.all(np.isfinite(c.t), axis=2))
            columns = [('fridx', fmt_int(c.fridx[i_frame])), ('candidate', fmt_int(i_cand)),
                       ('selected', fmt_int(c.selected[i_frame] == i_cand))]
            columns += pose_columns(c.R[i_frame, i_cand], c.t[i_frame, i_cand])
            columns.append(('score', fmt_float(c.score[i_frame, i_cand], QUALITY_COLUMNS['score'].decimals)))
        else:
            columns = [(name, []) for name in ('fridx', 'candidate', 'selected') + POSITION_COLUMNS +
                       ROTATION_COLUMNS + ('score',)]
        textio.write_table(cand_file, columns, header)

        info = {
            'format': 'multitrackpy-poses',
            'version': 2,
            'files': {'poses': csv_file.name, 'candidates': cand_file.name},
            # The result in terms of coordinate systems: this file is the transformation, its table is in 'poses'
            'transformation': {
                'from': 'tracking_leds', 'to': 'camera_system', 'time': 'dynamic', 'table': csv_file.name,
                'convention': 'x_camera_system = R @ x_tracking_leds + t, per row of the table: t = (x, y, z), R = '
                              'rotation matrix of the rotation vector (rx, ry, rz). tracking_leds: coordinate system of '
                              'the object model, camera_system: that of the calibration.',
            },
            'convention': 'X_world = R @ x_model + t, with t = (x, y, z) and R = rotation matrix of the rotation '
                          'vector (rx, ry, rz) (axis * angle in rad, as in cv2.Rodrigues or '
                          'scipy.spatial.transform.Rotation.from_rotvec). World: calibration coordinate system and '
                          'units. fridx is 0-based. Frames without pose are nan.',
            'columns': column_descriptions(),
            'status': dict(STATUS_NAMES),
            'flag_bits': {'ambiguous': FLAG_AMBIGUOUS, 'jump': FLAG_JUMP},
            'output_opts': o,
            'model': self.model.to_dict(),
            'meta': self.meta,
        }
        textio.write_yaml(info_file, info, header, width=110)

    @staticmethod
    def load(filename):
        csv_file, info_file, cand_file = result_files(filename)
        info = textio.read_yaml(info_file)
        if info.get('format') != 'multitrackpy-poses':
            raise ValueError(f"{info_file} does not describe a multitrackpy pose file")
        model = ObjectModel.from_dict(info['model'])
        tab = textio.read_table(csv_file, text_columns=('match',))
        n = len(tab['fridx'])
        known = set(('fridx', 'time', 'status', 'flags', 'n_cams', 'match') + POSITION_COLUMNS + ROTATION_COLUMNS +
                    STANDARD_QUALITY)
        match = _parse_match(tab['match'], model.n_leds) if 'match' in tab else None

        def poses(table):
            return (geometry.rotation_matrices(np.stack([table[k] for k in ROTATION_COLUMNS], axis=1)),
                    np.stack([table[k] for k in POSITION_COLUMNS], axis=1))

        cand = textio.read_table(cand_file) if cand_file.is_file() else {'fridx': np.zeros(0)}
        fridx = tab['fridx'].astype(np.int64)
        cand_fridx = np.unique(cand['fridx'].astype(np.int64))
        m = len(cand_fridx)
        K = int(cand['candidate'].max()) + 1 if m else 1
        candidates = PoseCandidates(
            index=np.searchsorted(fridx, cand_fridx), fridx=cand_fridx, R=np.full((m, K, 3, 3), np.nan),
            t=np.full((m, K, 3), np.nan), score=np.full((m, K), np.nan, dtype=np.float32), selected=np.full(m, -1))
        if m:
            i_frame, i_cand = np.searchsorted(cand_fridx, cand['fridx'].astype(np.int64)), cand['candidate'].astype(int)
            candidates.R[i_frame, i_cand], candidates.t[i_frame, i_cand] = poses(cand)
            candidates.score[i_frame, i_cand] = cand['score']
            sel = cand['selected'] > 0
            candidates.selected[i_frame[sel]] = i_cand[sel]

        R, t = poses(tab)
        return TrackingResult(
            fridx=fridx, R=R, t=t.reshape(n, 3),
            status=tab['status'].astype(np.int8), flags=tab['flags'].astype(np.uint8),
            quality={key: tab[key].astype(np.float32) if key in tab else np.full(n, np.nan, dtype=np.float32)
                     for key in list(STANDARD_QUALITY) + [k for k in tab if k not in known]},
            match=match, n_cams=tab['n_cams'].astype(np.int8), model=model, times=tab.get('time'),
            candidates=candidates, meta=info.get('meta') or {}, output_opts=info.get('output_opts'),
            header=provenance.read_header(csv_file))


def result_files(filename):
    """(pose table, description, candidate table) for the name of a pose table, or of its description (yml)."""
    filename = Path(filename)
    if filename.suffix == '.yml':
        filename = filename.with_suffix('.csv')
    return filename, filename.with_suffix('.yml'), filename.with_name(filename.stem + '_candidates.csv')


def _format_match(match):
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
