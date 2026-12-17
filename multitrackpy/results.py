"""Tracking results: poses per frame, and the text files they are stored in.

Independent of how the poses were found: every tracking method returns a TrackingResult.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np

from multitrackpy import geometry, naming, options, provenance, textio
from multitrackpy.objectmodel import ObjectModel
from multitrackpy.timing import FRAMES, US, elapsed_frames, find_frames

TRANSFORMATION_FORMAT = 'behaviortracking-transformation'  # shared with transformations.py, and not only for multitrackpy
TRANSFORMATION_FORMATS = (TRANSFORMATION_FORMAT, 'multitrackpy-transformation')  # that are read: the second one is its former name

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

CONVENTION = 'x_to = R @ x_from + t'  # of all transformation files, with the names in their entries 'from' and 'to'

POSITION_COLUMNS = ('x', 'y', 'z')
ROTATION_COLUMNS = ('rx', 'ry', 'rz', 'rw')  # quaternion, as in bbo.geometry.RigidTransform.as_map
# Entry 'pose' of the main file: the columns of t, and those of R under the name of the representation. Files without
# this entry hold rotation vectors
ROTATIONS = {'quat': geometry.matrices_from_quaternions, 'rotvec': geometry.matrices_from_rotation_vectors}
POSE_ENTRY = {'t': POSITION_COLUMNS, 'quat': ROTATION_COLUMNS}
POSE_ENTRY_BEFORE = {'t': POSITION_COLUMNS, 'rotvec': ('rx', 'ry', 'rz')}


class QualityColumn(NamedTuple):
    decimals: int  # Decimal digits in the pose table
    description: str
    high_is_bad: bool = False


# Quality measures of a pose, one column of the pose table each. Which of them a result has depends on the tracking
# method. Columns that are not listed here are written with 3 decimal digits and without description; a method
# that brings its own can add them with describe_quality_column().
QUALITY_COLUMNS = {
    'score': QualityColumn(2, 'LED views (LED x camera) explained by the pose, weighted by their fit'),
    'n_obs': QualityColumn(0, 'LED views matched'),
    'n_single': QualityColumn(0, 'LED views matched with a blob of their own'),
    'n_leds': QualityColumn(0, 'different LEDs matched'),
    'n_leds_multi': QualityColumn(0, 'LEDs matched in at least two cameras'),
    'rms': QualityColumn(2, 'rms reprojection error (px)', high_is_bad=True),
    'n_unexplained': QualityColumn(0, 'blobs near the object that the pose does not explain', high_is_bad=True),
}
# The measures of a pose.PoseCandidate (its attributes). Every table read from a file has these columns, NaN if the
# file did not have them
STANDARD_QUALITY = tuple(QUALITY_COLUMNS)
# Those of the legacy method are here and not in its module: its results can be read without it
QUALITY_COLUMNS.update({
    'detection_type': QualityColumn(
        0, 'legacy mode only, as in MTT files; 0: image fit from the previous frame, 1: triangulation and '
           'distance matching (python detection v1), 2: image fit from the following frame'),
    'legacy_error': QualityColumn(
        1, 'legacy mode only; mean image error of the fit (types 0, 2; not in pixels)', high_is_bad=True),
    'legacy_error3d': QualityColumn(
        4, 'legacy mode only; largest 3d distance of a matched LED to its triangulated point (type 1)',
        high_is_bad=True),
})


def describe_quality_column(name, decimals, description, high_is_bad=False):
    QUALITY_COLUMNS[name] = QualityColumn(int(decimals), description, high_is_bad)


def column_descriptions(names):
    """What the columns of these names in the tables are: name -> description. For those that hold codes, a dict with the
    description and what the values or bits mean."""
    known = {
        'fridx': 'frame index: position in the time base, 0-based',
        'time_us': 'time of the frame in microseconds, from the time base',
        'time_frames': 'time of the frame, counted in frames: frame i of a camera is at i + its frame offset',
        'time': 'time of the frame, from the time base, in the unit of the files with frame times',  # older results
        'status': {'description': 'whether there is a pose, and how it was found', 'values': dict(STATUS_NAMES)},
        'flags': {'description': 'what is special about the frame, sum of the bits',
                  'bits': {FLAG_AMBIGUOUS: 'ambiguous', FLAG_JUMP: 'jump'}},
        'candidate': 'index of the candidate pose of the frame, 0-based',
        'selected': {'description': 'whether this candidate is the pose of the frame',
                     'values': {0: 'not selected', 1: 'selected'}},
        'n_cams': 'cameras with a usable frame',
        **{name: 'translation, nan without pose' for name in POSITION_COLUMNS},
        **{name: 'rotation, nan without pose' for name in ROTATION_COLUMNS},
        **{name: column.description for name, column in QUALITY_COLUMNS.items()},
        'match': 'per camera (separated by |) one digit per LED, 0: not found, 1: found, 2: found in a blob shared with '
                 'other LEDs',
    }
    return {name: known.get(name, '') for name in names}


def get_default_output_opts():
    return {
        'decimals_position': 4,  # Decimal digits of x, y, z (calibration units; 4: 1 um for a calibration in cm)
        'decimals_rotation': 5,  # Decimal digits of the quaternion (5: < 1 um at 5 cm from the origin)
        'match': False,  # Write which LED was found in which camera (larger files; can be recomputed)
    }


OPTIONS = options.Group('output options (pose table)', 'out_', get_default_output_opts)


@dataclass
class KnownPoses:
    """Poses of some frames that are known before tracking, e.g. from an earlier tracking. NaN: none."""
    fridx: np.ndarray  # (m,) increasing
    R: np.ndarray  # (m, 3, 3)
    t: np.ndarray  # (m, 3)

    def lookup(self, fridxs):
        """For each of fridxs: (index into the known poses, whether there is a pose)."""
        pos = find_frames(self.fridx, fridxs)
        known = pos >= 0
        known[known] = np.isfinite(self.t[pos[known], 0])
        return pos, known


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
    times: np.ndarray = None  # (n,) time of each frame (see timing.py). None: counted in frames, without offsets
    time_unit: str = None  # timing.US or FRAMES. None: not known, for older results with files with frame times
    candidates: PoseCandidates = None  # Alternative poses of ambiguous frames
    meta: dict = field(default_factory=dict)
    output_opts: dict = None  # Options the file was written with (if loaded); defaults of save()
    header: dict = None  # Comment header of the files: version and the files the result was made from (provenance.py)

    def __post_init__(self):
        if self.times is None:  # also results of versions that did not write generated times
            self.times, self.time_unit = np.asarray(self.fridx, dtype=float), FRAMES
        self.elapsed = elapsed_frames(self.times, self.fridx)  # (n,) when the frames are, counted in frames

    def index(self, fridx):
        """Position of a frame in the result, None if the result does not have it."""
        pos = int(find_frames(self.fridx, fridx)[0])
        return pos if pos >= 0 else None

    def candidates_row(self, i):
        """Row of `candidates` for position i of the result, None if this frame has none."""
        rows = [] if self.candidates is None else np.flatnonzero(self.candidates.index == i)
        return int(rows[0]) if len(rows) else None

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

    def name_leds(self, leds_file):
        """Has the files of this result name leds_file (next to them) as the one with its LEDs."""
        named = provenance.make_header({'leds': leds_file}, relative_to=leds_file.parent)
        header = dict(self.header or named)
        version = header.pop('header_version', named['header_version'])  # stays the last entry
        self.header = {**header, **provenance.entries(named, 'leds'), 'header_version': version}
        self.meta = {**self.meta, 'leds': f'./{leds_file.name}'}

    def save(self, filename, output_opts=None):
        """Writes the poses as text, such that results can be kept under version control.

        The poses are the transformation tracking_leds -> camera_system per frame, and are stored as such (see
        naming.py): filename is the main file, PREFIX_transformation_tracking_leds_to_camera_system.yml (what the
        table holds, options and sources). Next to it its tables are written, tab separated: .csv with one pose per
        frame, and _candidates.csv with the candidate poses of ambiguous frames. All three start with the comment
        header (lines starting with #, see provenance.py), if the result has one.

        The LEDs are not part of these files: they are the object PREFIX_object_leds.yml, which meta['leds'] names.
        A result that does not say where its LEDs are stored gets them written there.
        """
        o = options.merge(options.merge(get_default_output_opts(), self.output_opts, strict=False), output_opts,
                          name='output options')
        csv_file, info_file, cand_file = result_files(filename)
        if not self.meta.get('leds'):
            leds_file = naming.object_file(naming.prefix_of(info_file), naming.LEDS)
            self.model.save(leds_file, provenance.make_header(carry=provenance.entries(self.header, 'calibration'),
                                                              relative_to=leds_file.parent))
            self.name_leds(leds_file)
        header = provenance.format_header(self.header)
        dp, dr = int(o['decimals_position']), int(o['decimals_rotation'])
        fmt_int, fmt_float = textio.format_int, textio.format_float

        def pose_columns(R, t):
            quat = geometry.quaternions(R)
            return ([(name, fmt_float(t[:, k], dp)) for k, name in enumerate(POSITION_COLUMNS)] +
                    [(name, fmt_float(quat[:, k], dr)) for k, name in enumerate(ROTATION_COLUMNS)])

        columns = [('fridx', fmt_int(self.fridx)), ('time', fmt_float(self.times, 6)) if self.time_unit is None else
                   (f'time_{self.time_unit}', fmt_int(np.rint(self.times)))]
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
        descriptions = {'table': column_descriptions([name for name, _ in columns])}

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
        descriptions['candidates'] = column_descriptions([name for name, _ in columns])

        info = {
            'format': TRANSFORMATION_FORMAT,
            'version': 1,
            'from': naming.TRACKING_LEDS,
            'to': naming.CAMERA_SYSTEM,
            **naming.animal_entry(self.model.animal),
            'time': 'dynamic',
            'unit': self.model.unit,
            'files': {'table': csv_file.name, 'candidates': cand_file.name},
            'convention': CONVENTION,
            'pose': POSE_ENTRY,
            'columns': descriptions,
            'output_opts': o,
            'meta': self.meta,
        }
        textio.write_yaml(info_file, info, header, width=110)

    @staticmethod
    def load(filename):
        """Reads a result from its main file (PREFIX_transformation_tracking_leds_to_camera_system.yml), its tables
        and the LEDs that it names."""
        csv_file, info_file, cand_file = result_files(filename)
        info = textio.read_yaml(info_file)
        if info.get('format') not in TRANSFORMATION_FORMATS or info.get('time') != 'dynamic':
            raise ValueError(f"{info_file} does not describe poses (a transformation per frame) of multitrackpy")
        file_header = provenance.read_header(info_file) or {}
        leds = (info.get('meta') or {}).get('leds')
        if not leds:
            raise ValueError(f"{info_file} does not name its LEDs (meta: leds)")
        model = ObjectModel.load(provenance.find(info_file, leds, file_header.get('dep-hash_leds')))
        tab = textio.read_table(csv_file, text_columns=('match',))
        n = len(tab['fridx'])
        pose = info.get('pose') or POSE_ENTRY_BEFORE
        rotation = next((name for name in ROTATIONS if name in pose), None)
        if rotation is None:
            raise ValueError(f"{info_file}: pose needs the columns of one of {', '.join(ROTATIONS)}, it has {list(pose)}")
        known = {'fridx', 'time', 'time_us', 'time_frames', 'status', 'flags', 'n_cams', 'match', *pose['t'],
                 *pose[rotation], *STANDARD_QUALITY}
        match = _parse_match(tab['match'], model.n_leds) if 'match' in tab else None
        meta = info.get('meta') or {}
        time_unit = next((unit for unit in (US, FRAMES) if f'time_{unit}' in tab), None)
        times = tab.get('time' if time_unit is None else f'time_{time_unit}')
        if 'time' in tab and not meta.get('time_files'):  # version 4.1.0: counted from the first frame of camera 1
            time_unit, times = FRAMES, times + (meta.get('frame_offsets') or [0])[0]

        def poses(table):
            return (ROTATIONS[rotation](np.stack([table[k] for k in pose[rotation]], axis=1)),
                    np.stack([table[k] for k in pose['t']], axis=1))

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
            match=match, n_cams=tab['n_cams'].astype(np.int8), model=model, times=times, time_unit=time_unit,
            candidates=candidates, meta=meta, output_opts=info.get('output_opts'), header=file_header or None)


def result_files(filename):
    """(pose table, main file, candidate table) for the name of the main file (yml) of a result, or of its pose
    table (csv)."""
    filename = Path(filename).with_suffix('.csv')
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
