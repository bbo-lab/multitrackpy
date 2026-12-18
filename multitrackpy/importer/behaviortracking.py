"""Tracking from a dataset file of the framework behaviortracking (pip install bbo-behaviortracking):

    python -m multitrackpy --importer behaviortracking DATASET.yml [GROUP/NAME]

GROUP/NAME is an entry of `results` of a camera group in the dataset; it can be left out if only one names multitrackpy as
its program:

    camera_groups:
        ohcams:
            calibration_path: ...
            videos: {cam1: {video_path: ..., times_path: ..., offset_ms: 5}, ...}     # in the order of the calibration
            results:
                multitrackpy_M1:
                    program: multitrackpy
                    prefix_path: tracking/M1_260902            # --out
                    animal: M1                                 # --animal
                    options: {frames: [0, 20000], method: new, pose_gate: 3.0, model_path: leds.yml}

What the dataset gives: calibration, videos, where to write, the times of the frames or the frame offsets, and the animal.
`options` are the other arguments of the command line, with their names (model_path and detections_dir_path for the two
that are paths). Arguments that are given on the command line in addition win against them.

The times of the result are those of the camera group: with the offsets of its videos, without the offset of the group, which
the framework adds when it reads the result. So the group offset can be changed without tracking again. Frame indices are
those of the first camera.

An entry that has a result already is not tracked again. It needs another prefix_path, or its files have to be removed.
"""
import hashlib

import behaviortracking
import yaml

from multitrackpy import naming
from multitrackpy.paths import decode_path

PROGRAM = 'multitrackpy'
FROM_DATASET = ('out', 'frame_offsets', 'time_files', 'time_unit', 'time_offsets_us', 'time_base', 'animal')
PATHS = {'model_path': 'model', 'detections_dir_path': 'detections_dir'}  # keys of options -> arguments


def _entry(file, entry):
    """(dataset, GROUP/NAME, entry of results, its camera group)"""
    ds = behaviortracking.load(file)
    ours = [name for name, e in ds.results.items() if '/' in name]
    if entry is None:
        named = [name for name in ours if ds.results[name].get('program') == PROGRAM]
        if len(named) != 1:
            raise ValueError(f"{ds.file}: say which entry of results to use, GROUP/NAME. "
                             f"{'Several name' if named else 'None names'} {PROGRAM} as program. There are "
                             f"{', '.join(ours) or 'none in a camera group'}")
        entry, = named
    fitting = [name for name in ours if entry in (name, name.rpartition('/')[2])]
    if len(fitting) != 1:
        raise ValueError(f"{ds.file}: {entry} {'could be each of ' + ', '.join(fitting) if fitting else 'is no entry of results'}"
                         f" of a camera group. There are {', '.join(ours) or 'none'}")
    name, = fitting
    found = ds.results[name]
    if found.get('program', PROGRAM) != PROGRAM:
        raise ValueError(f"{ds.file}: {name} is made by {found['program']}, not by {PROGRAM}")
    if 'prefix' not in found:
        raise ValueError(f"{ds.file}: {name} needs prefix_path, which says where the result is written")
    return ds, name, found, ds.camera_groups[name.rpartition('/')[0]]


def result_file(file, entry=None):
    """The main file of the result of an entry: PREFIX_transformation_tracking_leds_to_camera_system.yml"""
    return naming.tracking_file(_entry(file, entry)[2]['prefix'].path)


def arguments(file, entry=None, parser=None):
    ds, name, found, group = _entry(file, entry)
    where = f"{ds.file}, {name}"
    videos = list(group.videos.values())
    if group.calibration is None or not videos:
        raise ValueError(f"{where}: the camera group needs calibration_path and videos")
    for video in videos:
        if video.pipelines:
            raise ValueError(f"{where}: {video.name} has a pipeline, which tracking cannot apply yet")
    given = {'out': found['prefix'].path, **_times(videos, group, where)}
    if 'animal' in found:
        given['animal'] = found['animal']
    existing = naming.tracking_file(given['out'])
    if existing.exists():
        raise ValueError(f"{where} has a result already: {existing}\n{_compare(existing, group, given)}\nTo track again, "
                         f"remove its files or give the entry another prefix_path.")

    for key, value in found.get('options', {}).items():
        argument = PATHS.get(key, key)
        action = None if parser is None else parser._option_string_actions.get(f'--{argument}')
        if argument in FROM_DATASET or argument in given or (parser is not None and action is None):
            known = [] if parser is None else sorted(
                PATHS.get(option[2:], option[2:]) for option in parser._option_string_actions
                if option.startswith('--') and option[2:] not in FROM_DATASET + ('help', 'importer'))
            reason = "comes from the dataset itself" if argument in FROM_DATASET else "is there twice" if action else "is unknown"
            raise ValueError(f"{where}: the option {key} {reason}." + (f" Options are {', '.join(known)}" if known else ''))
        given[argument] = value

    tokens = [str(group.calibration.path)] + [str(video.file.path) for video in videos]
    for argument, value in given.items():
        action = None if parser is None else parser._option_string_actions.get(f'--{argument}')
        if isinstance(value, bool) and (action is None or action.nargs == 0):  # a switch
            tokens += [f'--{argument}'] if value else []
            continue
        values = value if isinstance(value, (list, tuple)) else [value]
        tokens += [f'--{argument}'] + [str(int(v)) if isinstance(v, bool) else str(getattr(v, 'path', v)) for v in values]
    return tokens


def _times(videos, group, where):
    """The arguments that say when the frames of the videos are: files with times and offsets to them, or frame offsets."""
    timed = [video for video in videos if 'times' in video.settings]
    if not timed:
        offsets = [_frames(video, where) for video in videos]
        return {'frame_offsets': offsets} if any(offsets) else {}
    if len(timed) < len(videos):
        raise ValueError(f"{where}: some videos have times and some do not. All need them, or none")
    files = [video.settings['times'] for video in videos]
    if not all(isinstance(file, behaviortracking.File) for file in files):
        raise ValueError(f"{where}: times of the videos have to be in files (times_path) to track with them")
    units = {file.unit for file in files} - {None}
    if len(units) > 1:
        raise ValueError(f"{where}: the dataset names different units for the files with times ({', '.join(sorted(units))}). "
                         f"Name them in the files instead, with a column like t_us")
    offsets = [video.offset_us - group.offset_us for video in videos]
    return {'time_files': [file.path for file in files], **({'time_unit': units.pop()} if units else {}),
            **({'time_offsets_us': offsets} if any(offsets) else {})}


def _frames(video, where):
    """The offset of a video without times in whole frames."""
    offset = video.settings.get('offset')
    if offset is None or offset.value == 0:
        return 0
    if offset.unit != 'frames' and video.fps is None:
        raise ValueError(f"{where}: {video.name} has an offset in {offset.unit}, but no times and no fps")
    frames = float(offset.value if offset.unit == 'frames' else offset.to('s') * video.fps)
    if abs(frames - round(frames)) > 1e-6:
        raise ValueError(f"{where}: the offset of {video.name} is {frames:g} frames. Without files with times, cameras "
                         f"can only be apart by whole frames")
    return round(frames)


def _compare(existing, group, given):
    """Says whether a result that is there was made from what the dataset names now."""
    try:
        with open(existing, encoding='utf-8') as f:
            meta = yaml.safe_load(f).get('meta') or {}
        here, n = existing.parent, len(group.videos)
        with open(group.calibration.path, 'rb') as f:
            calibration = hashlib.sha256(f.read()).hexdigest()

        def paths(stored):
            return None if stored is None else [decode_path(path, here) for path in stored]

        def numbers(values):
            return [0] * n if values is None else [int(v) for v in values]

        different = [what for what, old, new in (
            ('the calibration', meta.get('calibration_sha256'), calibration),
            ('the videos', paths(meta.get('videos')), [video.file.path for video in group.videos.values()]),
            ('the files with times', paths(meta.get('time_files')), given.get('time_files')),
            ('the unit of the times', meta.get('time_unit'), given.get('time_unit')),
            ('the time offsets', numbers(meta.get('time_offsets_us')), numbers(given.get('time_offsets_us'))),
            ('the frame offsets', numbers(meta.get('frame_offsets')), numbers(given.get('frame_offsets'))),
        ) if old != new]
    except (OSError, ValueError, AttributeError, TypeError, yaml.YAMLError) as e:
        return f"It cannot be compared with what the dataset says now ({e})."
    if different:
        return f"It was made from something else than the dataset says now: {', '.join(different)} differ."
    return "It was made from the calibration, videos, times and offsets that the dataset names."
