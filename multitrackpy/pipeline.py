"""Complete run: videos + calibration -> LED detections -> object model -> poses.

This module only connects the components and decides where files go:
    detection.py      videos -> blobs per camera frame (detections file)
    observations.py   blobs + calibration + frame map -> what all cameras saw at a frame index
    modelbuilder.py   observations -> object model
    methods/          recording + object model -> poses (results.TrackingResult)
    provenance.py     comment headers that record what a result was made from
"""
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from multitrackpy import (corrections as corr, detection, methods, modelbuilder, naming, objectmodel, options, pose,
                          provenance, results, tracker)
from multitrackpy.cameras import CameraRig
from multitrackpy.objectmodel import ObjectModel
from multitrackpy.observations import ObservationSource
from multitrackpy.paths import decode_path, encode_path, move_path
from multitrackpy.progress import message
from multitrackpy.results import STATUS_MANUAL, TrackingResult
from multitrackpy.sources import Sources
from multitrackpy.timing import make_framemap

logger = logging.getLogger(__name__)


@dataclass
class OutputFiles:
    """The files of a run with output prefix `out` (see naming.py)."""
    name: str  # last part of the prefix
    detections_dir: Path
    detections: Path  # <name>_detections.h5 (large, binary)
    model: Path  # <out>_object_leds.yml: the object model
    poses: Path  # <out>_transformation_tracking_leds_to_camera_system.yml: the poses (with its tables, .csv and
    #              _candidates.csv)

    @staticmethod
    def for_prefix(out, detections_dir=None):
        out = decode_path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        det_dir = out.parent if detections_dir is None else decode_path(detections_dir)
        det_dir.mkdir(parents=True, exist_ok=True)
        return OutputFiles(out.name, det_dir, det_dir / f"{out.name}_detections.h5",
                           naming.object_file(out, naming.LEDS), naming.tracking_file(out))


def option_groups():
    """The arguments of run() that are options of one of its components: name -> options.Group."""
    groups = {'detection_opts': detection.OPTIONS, 'model_opts': objectmodel.OPTIONS, 'pose_opts': pose.OPTIONS,
              'tracking_opts': tracker.OPTIONS, 'output_opts': results.OPTIONS}
    for method in methods.available().values():
        groups.update(method.option_groups)
    return groups


def run(calibration, videos, out, model=None, frame_offsets=None, time_files=None, time_base_file=None,
        interpolate=True, frames=None, n_cpu=1, detection_opts=None, pose_opts=None, tracking_opts=None,
        model_opts=None, model_frames=3000, output_opts=None, sensor_offsets=None, detections_dir=None,
        method='new', progress=True, time_unit=None, time_offsets_us=None, animal=None, **method_opts):
    """Tracks an LED head stage in synchronized (or timed) multi camera videos.

    calibration: calibcam calibration file (yml).
    videos: one video per calibrated camera, in the order of the calibration.
    out: prefix of the output files (see naming.py): <out>_detections.h5 (reused if present), the LEDs as
        <out>_object_leds.yml, and the poses as <out>_transformation_tracking_leds_to_camera_system.yml with its
        tables (.csv and _candidates.csv, tab separated; see results.TrackingResult.save).
    model: object model file. If None, the model is built automatically.
    frame_offsets: per camera, number of frames that the camera started late, for synchronized cameras.
    time_files: per camera, a file with the time of each video frame (instead of frame_offsets), see timing.load_times.
    time_unit: of the numbers in files with times that do not name it: 'us', 'ms', 's', ... (bbo.units).
    time_offsets_us: per camera, microseconds that are added to the times of its file, if the files do not share their
        zero.
    time_base_file: times that define fridx if time_files are given (default: times of the first camera, with its offset).
    interpolate: interpolate LED coordinates between camera frames if time_files are given.
    frames: (start, stop) range of fridx to track, 0-based, stop exclusive (default: everything).
    model_frames: number of frames, spread over the whole recording, that an automatic model is built from.
    output_opts: see results.get_default_output_opts() (e.g. decimal digits of the pose table).
    sensor_offsets: (x, y) per camera, or one (x, y) for all: position of the first video pixel on the full sensor
        that the calibration refers to. Default: taken from the video metadata (ccv header) through svidreader.
    detections_dir: directory for <name>_detections.h5 (large, binary), if it should not be next to the model and
        the poses, e.g. because those are kept in a git repository. Default: same directory as the other files.
    method: 'new', or 'legacy' for the tracking as it was done with the MATLAB tool multitrack (see
        methods/legacy.py). The legacy method works on the images, so it reads every frame again and does not use
        detections (apart from building an automatic model).
    animal: name of the animal that carries the LEDs, if there are several. It is written into the files that belong to it.
    method_opts: options of single methods, e.g. legacy_opts (see methods.legacy.get_default_legacy_opts()).
    progress: False - no output; True - messages and plain frame counters; 'bar' - tqdm progress bars for the
        detection and for the poses.

    Paths may contain bbo.path_management placeholders. Returns a results.TrackingResult.
    """
    unknown = [name for name in method_opts if name not in option_groups()]
    if unknown:
        raise TypeError(f"run() got unknown arguments: {', '.join(unknown)}")
    naming.animal_entry(animal)  # checks the name
    _warn_if_too_few_cores(n_cpu)
    method = methods.get(method)
    calibration = decode_path(calibration)
    videos = [decode_path(v) for v in videos]
    files = OutputFiles.for_prefix(out, detections_dir)

    # The recording: videos, calibration, and which camera frames belong together
    n_frames, video_offsets, _ = detection.read_video_info(videos)
    sensor_offsets, offset_source = _sensor_offsets(sensor_offsets, video_offsets)
    message(progress, f"Sensor offsets of the videos ({offset_source}): {sensor_offsets.astype(int).tolist()}")
    rig = CameraRig.load(calibration, sensor_offsets)
    if rig.n_cams != len(videos):
        raise ValueError(f"Calibration has {rig.n_cams} cameras, but {len(videos)} videos were given")
    framemap = make_framemap(n_frames, frame_offsets, time_files, time_base_file, interpolate, time_unit=time_unit,
                             time_offsets_us=time_offsets_us)
    if framemap.time_unit is None:
        raise ValueError("The files with frame times do not name their unit: give it (time_unit, --time_unit), or name "
                         "the column with the times after it, like t_us")
    recording = methods.Recording(videos, n_frames, rig, framemap, cache_dir=files.detections_dir, name=files.name)
    fridxs = _frame_range(frames, framemap.n_frames)

    # 1. Detection, for the frames that need blobs: those of an automatic model, and those that are tracked if the
    # method works on blobs
    model_fridxs = None
    if model is None:
        model_fridxs = np.unique(np.linspace(0, framemap.n_frames - 1, min(model_frames, framemap.n_frames))
                                 .astype(int))
    if method.uses_blobs or model is None:
        need = framemap.cam_frames(fridxs) if method.uses_blobs else [np.zeros(0, dtype=int)] * rig.n_cams
        if model_fridxs is not None:
            need = [np.union1d(a, b) for a, b in zip(need, framemap.cam_frames(model_fridxs))]
        detections = detection.detect_to_file(files.detections, videos, need, detection_opts, n_cpu=n_cpu,
                                              progress=progress, sensor_offsets=sensor_offsets, n_frames=n_frames)
        recording.source = ObservationSource(detections, rig, framemap, n_cpu=n_cpu, progress=progress)

    # 2. Object model
    model_source = None
    if model is None:
        model_obj = modelbuilder.build_model(recording.source, model_fridxs, model_opts, pose_opts,
                                             unit=rig.unit, n_cpu=n_cpu)
    elif isinstance(model, ObjectModel):
        model_obj = model
    else:
        model_source = decode_path(model)
        model_obj = ObjectModel.load(model_source)
    model_obj.unit, model_obj.animal = model_obj.unit or rig.unit, animal
    corrected = _carry_corrections(files.poses, files.poses, model_obj)
    video_deps = {f'video{i}': v for i, v in enumerate(videos)}
    time_deps = {f'time{i}': decode_path(f) for i, f in enumerate(time_files or [])}
    if time_files is not None and time_base_file is not None:
        time_deps['time_base'] = decode_path(time_base_file)
    _save_model(model_obj, files.model, calibration, model_source, hashed=time_deps, sized=video_deps)
    message(progress, f"Object model with {model_obj.n_leds} LEDs ({model_obj.info.get('source', 'supplied')}), "
                      f"struts: {model_obj.struts}")

    # 3. Poses
    pose_deps = {'calibration': calibration, 'leds': files.model}
    if recording.source is not None:
        pose_deps['detections'] = files.detections
    pose_deps.update(time_deps)
    # Files in the folder of the poses (the model, possibly the detections) are named relative to it
    here = files.poses.parent
    header = provenance.make_header(pose_deps, video_deps, relative_to=here)
    meta = {
        'versions': provenance.versions(),
        'calibration': encode_path(calibration, here),
        'calibration_sha256': header['dep-hash_calibration'],
        'videos': [encode_path(v, here) for v in videos],
        'detections': None if recording.source is None else encode_path(files.detections, here),
        'leds': encode_path(files.model, here),
        'method': method.name,
        'n_frames': int(framemap.n_frames),
        'frame_offsets': None if frame_offsets is None else [int(v) for v in frame_offsets],
        'time_files': None if time_files is None else [encode_path(decode_path(f), here) for f in time_files],
        'time_base_file': None if time_base_file is None else encode_path(decode_path(time_base_file), here),
        'time_unit': time_unit,
        'time_offsets_us': None if time_offsets_us is None else [int(v) for v in time_offsets_us],
        'interpolate': bool(framemap.interpolate),
        'sensor_offsets': sensor_offsets.tolist(),
        'sensor_offsets_source': offset_source,
    }
    opts = {'pose_opts': pose_opts, 'tracking_opts': tracking_opts, **method_opts}
    result = method.track(recording, model_obj, fridxs, opts, n_cpu=n_cpu, progress=progress, meta=meta)
    result.header = header
    _apply_corrections(result, corrected, files.poses, rig, recording.source, progress)
    result.save(files.poses, output_opts)
    for line in [result.summary()] + method.summary(result) + [f"Saved {files.poses}"]:
        message(progress, line)
    return result


def replace_model(poses, model, out=None, use_old_poses=True, detections=None, calibration=None, pose_opts=None,
                  tracking_opts=None, output_opts=None, n_cpu=1, progress=True):
    """Tracks again with another object model, reusing the detections of an existing result. No video is read.

    poses: the existing result (<prefix>_transformation_tracking_leds_to_camera_system.yml).
    model: new object model (file or objectmodel.ObjectModel), e.g. a corrected or re-oriented one.
    out: prefix of the new files (<out>_object_leds.yml, <out>_transformation_tracking_leds_to_camera_system.*).
        Default: the prefix of `poses`, i.e. the existing model and poses are replaced (keep them under version
        control).
    use_old_poses: if the new model is the old one in another coordinate system and/or with LEDs changed (at least
        four LEDs have to be at the same place in both), the old poses are converted and only refined, which is
        faster and keeps the decisions of the old tracking. Frames where that does not hold are searched as usual.
    detections, calibration: files to use if they are no longer where the existing result says.
    pose_opts, tracking_opts, output_opts: changes to the options of the existing result.

    Returns a results.TrackingResult.
    """
    poses = decode_path(poses).with_suffix('.yml')
    old = TrackingResult.load(poses)
    meta = dict(old.meta)
    if not methods.get(meta.get('method', 'new')).uses_blobs:
        raise ValueError(f"This result was made with the {meta['method']} method, which works on the videos and "
                         f"has no detections to reuse. Run the tracking again with the new model instead.")
    if naming.tracking_file(naming.prefix_of(poses)) != poses:
        raise ValueError(f"{poses} is not named like {naming.tracking_file('<prefix>').name}")
    files = OutputFiles.for_prefix(naming.prefix_of(poses) if out is None else out)

    model_source = None if isinstance(model, ObjectModel) else decode_path(model)
    model_obj = model if model_source is None else ObjectModel.load(model_source)
    corrected = _carry_corrections(poses, files.poses, model_obj)

    # Files that the existing result names: relative to its folder, or moved next to it
    old_folder, here = poses.parent, files.poses.parent
    made_from = Sources(old, poses, calibration=calibration, detections=detections, strict=True)
    calibration, rig = made_from.calibration, made_from.rig
    model_obj.unit, model_obj.animal = model_obj.unit or rig.unit, old.model.animal
    for key in ('videos', 'time_files'):
        if meta.get(key):
            meta[key] = [move_path(v, old_folder, here) for v in meta[key]]
    if meta.get('time_base_file'):
        meta['time_base_file'] = move_path(meta['time_base_file'], old_folder, here)
    source = ObservationSource(made_from.detections, rig, made_from.framemap, n_cpu=n_cpu, progress=progress)

    init, n_common = None, 0
    if use_old_poses:
        init, n_common = tracker.transfer_poses(old, model_obj)
        message(progress, f"New model has {n_common} LEDs in common with the old one: " +
                ("old poses are converted and refined" if init is not None else
                 "models do not fit to each other, tracking from scratch"))

    # Options of the existing result (possibly written by another version), with the changes
    p_opts = options.merge(options.merge(pose.get_default_pose_opts(), meta.get('pose_opts'), strict=False), pose_opts,
                           name='pose options')
    t_opts = options.merge(options.merge(tracker.get_default_tracking_opts(), meta.get('tracking_opts'),
                                         strict=False), tracking_opts, name='tracking options')
    for key in ('pose_opts', 'tracking_opts', 'detection_opts'):
        meta.pop(key, None)
    # Comment headers. The recording is the same: the entries of videos and frame times are taken over.
    if old.header:
        recorded = provenance.move_entries(provenance.entries(old.header, *provenance.RECORDING), old_folder, here)
    else:
        recorded = {f'dep-file_video{i}': v for i, v in enumerate(meta.get('videos') or [])}
    _save_model(model_obj, files.model, calibration, model_source, carry=recorded)
    det_file = made_from.detections_file
    header = provenance.make_header({'calibration': calibration, 'leds': files.model, 'detections': det_file},
                                    carry=recorded, relative_to=here)
    meta.update({'versions': provenance.versions(),
                 'calibration': encode_path(calibration, here), 'calibration_sha256': header['dep-hash_calibration'],
                 'detections': encode_path(det_file, here), 'leds': encode_path(files.model, here),
                 'model_replaced': {'leds_in_common': int(n_common), 'old_poses_used': init is not None}})
    result = tracker.track(source, model_obj, old.fridx, p_opts, t_opts, n_cpu=n_cpu, progress=progress, meta=meta,
                           init=init)
    result.header = header
    result.output_opts = old.output_opts  # same table layout and decimal digits as before, unless changed
    _apply_corrections(result, corrected, files.poses, rig, source, progress)
    result.save(files.poses, output_opts)
    message(progress, result.summary())
    message(progress, f"Saved {files.poses}")
    return result


def apply_corrections(poses, track_around=0, detections=None, calibration=None, progress=True):
    """Puts the corrections file of a result (PREFIX_corrections.csv, see corrections.py) into its poses, e.g. after
    the file was edited. No video is read.

    poses: the result (<prefix>_transformation_tracking_leds_to_camera_system.yml); it is written again.
    track_around: follow the pose of each corrected frame for up to this many frames in both directions, where the
        poses there do not agree with it (0: change the corrected frames only).
    detections, calibration: files to use if they are no longer where the result says.

    Frames that are marked as set by hand but are no longer in the file are tracked again. (Frames that were
    rejected cannot be told from failed ones: those stay without pose.)

    The detections may be missing, unless poses have to be tracked: around corrections, or for frames that are no
    longer in the file (ValueError, nothing is written). New corrections then give a pose from the marks alone;
    poses that fit to their correction already stay as they are. Returns the results.TrackingResult.
    """
    poses = decode_path(poses).with_suffix('.yml')
    file = corr.corrections_file(naming.prefix_of(poses))
    if not file.is_file():
        raise FileNotFoundError(f"{file} not found: there are no corrections for {poses.name}")
    result, corrected = TrackingResult.load(poses), corr.load(file)
    made_from = Sources(result, poses, calibration=calibration, detections=detections, strict=True,
                        need_detections=detections is not None)
    solver = corr.solver_of(result, made_from.rig)
    source = None if made_from.detections is None else corr.FrameBlobs(made_from.detections, made_from.rig,
                                                                       made_from.framemap)
    taken_back = [f for f in result.fridx[result.status == STATUS_MANUAL].tolist() if f not in corrected]
    done = set()  # corrections that the poses have already
    if source is None:
        reason = "the detections, which were not found" if made_from.missing else "detections, which this result has not"
        if track_around > 0:
            raise ValueError(f"Tracking around corrections needs {reason}")
        if taken_back:
            raise ValueError(f"Frames {', '.join(map(str, taken_back))} were set by hand, but are not in {file.name}. "
                             f"Tracking them again needs {reason}")
        done = {fridx for fridx, c in corrected.items() if corr.is_applied(result, fridx, c, solver)}
        message(progress, f"Without detections: {len(done)} poses that fit to their correction stay as they are, others "
                          f"are solved from the marks alone")
    for fridx in taken_back:
        corr.track_again(result, fridx, solver, source)
    failed = corr.apply(result, {f: c for f, c in corrected.items() if f not in done}, solver, source)
    n_followed = 0
    if track_around > 0:
        for fridx, c in sorted(corrected.items()):
            if c.action != corr.REJECT and fridx not in failed:
                changes = corr.track_around(result, fridx, solver, source, track_around, keep=corrected)
                corr.set_poses(result, changes)
                n_followed += len(changes)
    result.header = corr.add_to_header(result.header, file)
    result.save(poses)
    message(progress, f"{len(corrected) - len(failed)} of {len(corrected)} corrections applied"
                      + (f", {n_followed} frames around them tracked again" if track_around > 0 else ''))
    for fridx, reason in failed.items():
        message(progress, f"Frame {fridx} not corrected: {reason}")
    message(progress, result.summary())
    message(progress, f"Saved {poses}")
    return result


# ---------------------------------------------------------------------------------------------------------------------
def _carry_corrections(old_poses, new_poses, new_model):
    """The corrections of an existing result, for tracking again with new_model: {} if there are none. To be called
    before anything is written, because the LEDs of the existing result are needed."""
    old_prefix, new_prefix = naming.prefix_of(old_poses), naming.prefix_of(new_poses)
    file, target = corr.corrections_file(old_prefix), corr.corrections_file(new_prefix)
    if target != file and target.is_file():
        raise ValueError(f"{target} exists already: it belongs to the result that would be replaced. Remove it, or "
                         f"use another output prefix.")
    corrected = corr.load(file)
    if not corrected:
        return {}
    leds = naming.object_file(old_prefix, naming.LEDS)
    if not leds.is_file():
        raise ValueError(f"{file} belongs to the LEDs in {leds.name}, which is missing. Move the corrections away to "
                         f"track without them.")
    try:
        corrected, n_lost = corr.transform(corrected, ObjectModel.load(leds), new_model)
    except ValueError as e:
        raise ValueError(f"{file} cannot be used with the new LEDs: {e}. Move the corrections away to track without "
                         f"them.")
    if n_lost:
        logger.warning(f"{n_lost} marks of {file.name} are on LEDs that the new model does not have: left out")
    return corrected


def _apply_corrections(result, corrected, poses, rig, source, progress):
    """Puts corrections into a new result, and writes them next to it."""
    if not corrected:
        return
    failed = corr.apply(result, corrected, corr.solver_of(result, rig), source)
    file = corr.save_next_to(naming.prefix_of(poses), corrected, result)
    message(progress, f"{len(corrected) - len(failed)} of {len(corrected)} corrections applied ({file.name})")


def _warn_if_too_few_cores(n_cpu):
    if hasattr(os, 'sched_getaffinity') and n_cpu > len(os.sched_getaffinity(0)):
        logger.warning(f"n_cpu is {n_cpu}, but this process may only use {len(os.sched_getaffinity(0))} CPU core(s) "
                       f"(CPU affinity, e.g. set by the job scheduler): the workers will share them.")


def _sensor_offsets(given, video_offsets):
    """Sensor offsets (n_cams, 2) to use and where they are from: those of the videos, unless others are given."""
    if given is None:
        return video_offsets, 'video metadata'
    n_cams = len(video_offsets)
    given = np.asarray(given, dtype=float)
    if given.size not in (2, 2 * n_cams):
        raise ValueError(f"sensor_offsets needs 2 values, or 2 per video, got {given.size}")
    given = np.broadcast_to(given.reshape(-1, 2), (n_cams, 2)).copy()
    if not np.array_equal(given, video_offsets):
        logger.warning(f"Given sensor offsets {given.tolist()} differ from those in the video metadata "
                       f"{video_offsets.tolist()}")
    return given, 'given'


def _frame_range(frames, n_frames):
    start, stop = (0, n_frames) if frames is None else frames
    stop = n_frames if stop is None or stop < 0 else min(stop, n_frames)
    fridxs = np.arange(max(start, 0), stop)
    if len(fridxs) == 0:
        raise ValueError(f"No frames to track in range {start}-{stop} ({n_frames} frames)")
    return fridxs


def _save_model(model, model_file, calibration, model_source=None, hashed=None, sized=None, carry=None):
    """Writes the model of a run, with a header that names the calibration, the recording (hashed, sized, carry: see
    provenance.make_header) and, if it is a copy, the file it is from."""
    deps = {'calibration': calibration, **(hashed or {})}
    if model_source is not None and model_source != model_file:
        deps['leds_source'] = model_source
    model.save(model_file, provenance.make_header(deps, sized, carry=carry, relative_to=Path(model_file).parent))
