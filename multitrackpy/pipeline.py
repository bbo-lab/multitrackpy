"""Complete run: videos + calibration -> LED detections -> object model -> poses."""
import logging
import os
from pathlib import Path

import numpy as np

from multitrackpy import detection, objectmodel, provenance, timing, tracker
from multitrackpy.cameras import CameraRig

logger = logging.getLogger(__name__)


def decode_path(path):
    """Resolves placeholders like {storage} in a path (bbo.path_management)."""
    from bbo import path_management
    return Path(path_management.decode_path(Path(path).as_posix() if not isinstance(path, str) else path))


def encode_path(path):
    """Replaces machine specific parts of a path by placeholders like {storage} (bbo.path_management)."""
    from bbo import path_management
    return str(path_management.encode_path(Path(path).as_posix()))


def make_framemap(n_frames, frame_offsets=None, time_files=None, time_base_file=None, interpolate=True):
    if frame_offsets is not None and time_files is not None:
        raise ValueError("Give either frame offsets or frame time files, not both")
    if time_files is not None:
        if len(time_files) != len(n_frames):
            raise ValueError(f"Got {len(time_files)} time files for {len(n_frames)} videos")
        times = [timing.load_times(decode_path(f)) for f in time_files]
        time_base = None if time_base_file is None else timing.load_times(decode_path(time_base_file))
        return timing.FrameMap.from_times(times, n_frames, time_base, interpolate=interpolate)
    if frame_offsets is not None:
        return timing.FrameMap.from_offsets(n_frames, frame_offsets)
    return timing.FrameMap.synchronized(n_frames)


def run(calibration, videos, out, model=None, frame_offsets=None, time_files=None, time_base_file=None,
        interpolate=True, frames=None, n_cpu=1, detection_opts=None, pose_opts=None, tracking_opts=None,
        model_opts=None, model_frames=3000, output_opts=None, sensor_offsets=None, detections_dir=None,
        method='new', legacy_opts=None, progress=True):
    """Tracks an LED head stage in synchronized (or timed) multi camera videos.

    calibration: calibcam calibration file (yml).
    videos: one video per calibrated camera, in the order of the calibration.
    out: prefix of the output files: <out>_detections.h5 (reused if present), <out>_model.yml, <out>_poses.csv
        (tab separated; with <out>_poses.yml and <out>_poses_candidates.csv, see tracker.TrackingResult.save).
    model: object model file. If None, the model is built automatically.
    frame_offsets: per camera, number of frames that the camera started late.
    time_files: per camera, a file with the time of each video frame (instead of frame_offsets).
    time_base_file: times that define fridx if time_files are given (default: times of the first camera).
    interpolate: interpolate LED coordinates between camera frames if time_files are given.
    frames: (start, stop) range of fridx to track, 0-based, stop exclusive (default: everything).
    model_frames: number of frames, spread over the whole recording, that an automatic model is built from.
    output_opts: see tracker.get_default_output_opts() (e.g. decimal digits of the pose table).
    sensor_offsets: (x, y) per camera, or one (x, y) for all: position of the first video pixel on the full sensor
        that the calibration refers to. Default: taken from the video metadata (ccv header) through svidreader.
    detections_dir: directory for <name>_detections.h5 (large, binary), if it should not be next to the model and
        the poses, e.g. because those are kept in a git repository. Default: same directory as the other files.
    method: 'new', or 'legacy' for the tracking as it was done with the MATLAB tool multitrack (see matlabmode.py).
        The legacy method works on the images, so it reads every frame again and does not use detections (apart
        from building an automatic model). legacy_opts: see matlabmode.get_default_legacy_opts().
    progress: False - no output; True - messages and plain frame counters; 'bar' - tqdm progress bars for the
        detection and for the poses.

    Paths may contain bbo.path_management placeholders. Returns a tracker.TrackingResult.
    """
    if hasattr(os, 'sched_getaffinity') and n_cpu > len(os.sched_getaffinity(0)):
        logger.warning(f"n_cpu is {n_cpu}, but this process may only use {len(os.sched_getaffinity(0))} CPU core(s) "
                       f"(CPU affinity, e.g. set by the job scheduler): the workers will share them.")
    calibration = decode_path(calibration)
    videos = [decode_path(v) for v in videos]
    out = decode_path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    det_dir = out.parent if detections_dir is None else decode_path(detections_dir)
    det_dir.mkdir(parents=True, exist_ok=True)
    det_file = det_dir / f"{out.name}_detections.h5"
    model_file = out.parent / f"{out.name}_model.yml"
    pose_file = out.parent / f"{out.name}_poses.csv"

    d_opts = detection.get_default_detection_opts()
    if detection_opts is not None:
        d_opts.update(detection_opts)

    n_frames, video_offsets, _ = detection.read_video_info(videos)
    if sensor_offsets is None:
        sensor_offsets, offset_source = video_offsets, 'video metadata'
    else:
        sensor_offsets = np.asarray(sensor_offsets, dtype=float)
        if sensor_offsets.size not in (2, 2 * len(videos)):
            raise ValueError(f"sensor_offsets needs 2 values, or 2 per video, got {sensor_offsets.size}")
        sensor_offsets = np.broadcast_to(sensor_offsets.reshape(-1, 2), (len(videos), 2)).copy()
        offset_source = 'given'
        if not np.array_equal(sensor_offsets, video_offsets):
            logger.warning(f"Given sensor offsets {sensor_offsets.tolist()} differ from those in the video metadata "
                           f"{video_offsets.tolist()}")
    if progress:
        print(f"Sensor offsets of the videos ({offset_source}): {sensor_offsets.astype(int).tolist()}")
    rig = CameraRig.load(calibration, sensor_offsets)
    if rig.n_cams != len(videos):
        raise ValueError(f"Calibration has {rig.n_cams} cameras, but {len(videos)} videos were given")
    framemap = make_framemap(n_frames, frame_offsets, time_files, time_base_file, interpolate)

    start, stop = (0, framemap.n_frames) if frames is None else frames
    stop = framemap.n_frames if stop is None or stop < 0 else min(stop, framemap.n_frames)
    fridxs = np.arange(max(start, 0), stop)
    if len(fridxs) == 0:
        raise ValueError(f"No frames to track in range {start}-{stop} ({framemap.n_frames} frames)")

    model_fridxs = None
    if model is None:
        model_fridxs = np.unique(np.linspace(0, framemap.n_frames - 1, min(model_frames, framemap.n_frames))
                                 .astype(int))

    if method not in ('new', 'legacy'):
        raise ValueError(f"Unknown method {method}")
    legacy = method == 'legacy'

    # 1. Detection (frames that are already in the detection file are not read again)
    detections = None
    if not (legacy and model is not None):  # the legacy method needs detections only for an automatic model
        if det_file.is_file():
            detections = detection.Detections.load(det_file)
            if detections.n_frames != [int(n) for n in n_frames] or detections.opts != d_opts:
                logger.warning(f"{det_file} was made from other videos or with other options, detecting again.")
                detections = None
        n_before = None if detections is None else sum(len(detections.processed_frames(i))
                                                       for i in range(rig.n_cams))
        need = [np.zeros(0, dtype=int)] * rig.n_cams if legacy else framemap.cam_frames(fridxs)
        if model_fridxs is not None:
            need = [np.union1d(a, b) for a, b in zip(need, framemap.cam_frames(model_fridxs))]
        detections = detection.detect_videos(videos, need, d_opts, n_cpu=n_cpu, detections=detections,
                                             progress=progress)
        detections.sensor_offsets = sensor_offsets  # Blobs are in video pixels; offsets are stored for reference
        if n_before != sum(len(detections.processed_frames(i)) for i in range(rig.n_cams)):
            detections.save(det_file)
        detections.set_rig(rig, n_cpu=n_cpu, progress=progress)

    # 2. Object model
    if model is None:
        model_obj = tracker.build_model_from_detections(detections, rig, framemap, model_fridxs, model_opts,
                                                        pose_opts, unit=rig.camerasystem.unit, n_cpu=n_cpu)
    elif isinstance(model, objectmodel.ObjectModel):
        model_obj = model
    else:
        model_obj = objectmodel.ObjectModel.load(decode_path(model))
    # Comment headers of the result files: version, and the files they were made from
    video_deps = {f'video{i}': v for i, v in enumerate(videos)}
    model_deps = {'calibration': calibration}
    if model is not None and not isinstance(model, objectmodel.ObjectModel) and decode_path(model) != model_file:
        model_deps['model_source'] = decode_path(model)
    model_obj.save(model_file, provenance.make_header(model_deps, video_deps))
    pose_deps = {'calibration': calibration, 'model': model_file}
    if detections is not None:
        pose_deps['detections'] = det_file
    header = provenance.make_header(pose_deps, video_deps)
    if progress:
        print(f"Object model with {model_obj.n_leds} LEDs ({model_obj.info.get('source', 'supplied')}), "
              f"struts: {model_obj.struts}")

    # 3. Poses
    meta = {
        'versions': provenance.versions(),
        'calibration': encode_path(calibration),
        'calibration_sha256': header['dep-hash_calibration'],
        'videos': [encode_path(v) for v in videos],
        'detections': None if detections is None else encode_path(det_file),
        'model': encode_path(model_file),
        'method': method,
        'n_frames': int(framemap.n_frames),
        'frame_offsets': None if frame_offsets is None else [int(v) for v in frame_offsets],
        'time_files': None if time_files is None else [encode_path(decode_path(f)) for f in time_files],
        'time_base_file': None if time_base_file is None else encode_path(decode_path(time_base_file)),
        'interpolate': bool(framemap.interpolate),
        'sensor_offsets': sensor_offsets.tolist(),
        'sensor_offsets_source': offset_source,
    }
    if legacy:
        from multitrackpy import matlabmode
        l_opts = matlabmode.get_default_legacy_opts()
        l_opts.update(legacy_opts or {})
        # The median frames take a while to read; they are kept next to the detections
        med_file = det_dir / f"{out.name}_legacy_medframes.npz"
        medframes = None
        if med_file.is_file():
            with np.load(med_file) as f:
                if int(f['n_sample']) == l_opts['median_frames'] and list(f['n_frames']) == [int(n) for n in n_frames]:
                    medframes = [f[f'cam{i}'] for i in range(rig.n_cams)]
        if medframes is None:
            medframes = matlabmode.median_frames(videos, n_frames, l_opts['median_frames'], progress)
            np.savez_compressed(med_file, n_sample=l_opts['median_frames'], n_frames=np.asarray(n_frames),
                                **{f'cam{i}': m for i, m in enumerate(medframes)})
        result = matlabmode.track(videos, rig, model_obj, framemap, fridxs, l_opts, medframes=medframes,
                                  n_cpu=n_cpu, progress=progress, meta=meta)
    else:
        result = tracker.track(detections, rig, model_obj, framemap, fridxs, pose_opts, tracking_opts, n_cpu=n_cpu,
                               progress=progress, meta=meta)
    result.header = header
    result.save(pose_file, output_opts)
    if progress:
        print(result.summary())
        if legacy:
            types = result.quality['detection_type']
            print("Detection types - " + ", ".join(f"{name}: {int(np.count_nonzero(types == k))}" for k, name in
                                                   ((1, 'python v1'), (0, 'forward'), (2, 'reverse'))))
        print(f"Saved {pose_file}")
    return result


def replace_model(poses, model, out=None, use_old_poses=True, detections=None, calibration=None, pose_opts=None,
                  tracking_opts=None, output_opts=None, n_cpu=1, progress=True):
    """Tracks again with another object model, reusing the detections of an existing result. No video is read.

    poses: pose table of the existing result (<prefix>_poses.csv).
    model: new object model (file or objectmodel.ObjectModel), e.g. a corrected or re-oriented one.
    out: prefix of the new <out>_model.yml and <out>_poses.csv. Default: the prefix of `poses`, i.e. the existing
        model and poses are replaced (keep them under version control).
    use_old_poses: if the new model is the old one in another coordinate system and/or with LEDs changed (at least
        four LEDs have to be at the same place in both), the old poses are converted and only refined, which is
        faster and keeps the decisions of the old tracking. Frames where that does not hold are searched as usual.
    detections, calibration: files to use if they are no longer where the existing result says.
    pose_opts, tracking_opts, output_opts: changes to the options of the existing result.

    Returns a tracker.TrackingResult.
    """
    poses = decode_path(poses)
    old = tracker.TrackingResult.load(poses)
    meta = dict(old.meta)
    if meta.get('method') == 'legacy':
        raise ValueError("This result was made with the legacy method, which works on the videos and has no "
                         "detections to reuse. Run the tracking again with the new model instead.")
    if not poses.name.endswith('_poses.csv'):
        raise ValueError(f"{poses} is not named <prefix>_poses.csv")
    out = poses.parent / poses.name[:-len('_poses.csv')] if out is None else decode_path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model_file = out.parent / f"{out.name}_model.yml"
    pose_file = out.parent / f"{out.name}_poses.csv"

    det_file = decode_path(meta['detections'] if detections is None else detections)
    calibration = decode_path(meta['calibration'] if calibration is None else calibration)
    dets = detection.Detections.load(det_file)
    sensor_offsets = np.asarray(meta.get('sensor_offsets', dets.sensor_offsets), dtype=float)
    rig = CameraRig.load(calibration, sensor_offsets)
    framemap = make_framemap(dets.n_frames, meta.get('frame_offsets'), meta.get('time_files'),
                             meta.get('time_base_file'), meta.get('interpolate', True))
    dets.set_rig(rig, n_cpu=n_cpu, progress=progress)

    model_obj = model if isinstance(model, objectmodel.ObjectModel) else objectmodel.ObjectModel.load(
        decode_path(model))
    init, n_common = None, 0
    if use_old_poses:
        init, n_common = tracker.transfer_poses(old, model_obj)
        if progress:
            print(f"New model has {n_common} LEDs in common with the old one: " +
                  ("old poses are converted and refined" if init is not None else
                   "models do not fit to each other, tracking from scratch"))

    p_opts, t_opts = dict(meta.get('pose_opts') or {}), dict(meta.get('tracking_opts') or {})
    p_opts.update(pose_opts or {})
    t_opts.update(tracking_opts or {})
    for key in ('pose_opts', 'tracking_opts', 'detection_opts'):
        meta.pop(key, None)
    # Comment headers. The videos are not read here: their entries are taken over from the existing result.
    old_header = old.header or {f'dep-file_video{i}': v for i, v in enumerate(meta.get('videos') or [])}
    video_entries = {k: v for k, v in old_header.items() if k.startswith('dep-') and k.split('_', 1)[-1].startswith(
        'video')}
    model_deps = {'calibration': calibration}
    if not isinstance(model, objectmodel.ObjectModel) and decode_path(model) != model_file:
        model_deps['model_source'] = decode_path(model)
    model_obj.save(model_file, provenance.make_header(model_deps, carry=video_entries))
    header = provenance.make_header({'calibration': calibration, 'model': model_file, 'detections': det_file},
                                    carry=video_entries)
    meta.update({'versions': provenance.versions(),
                 'calibration': encode_path(calibration), 'calibration_sha256': header['dep-hash_calibration'],
                 'detections': encode_path(det_file), 'model': encode_path(model_file),
                 'model_replaced': {'leds_in_common': int(n_common), 'old_poses_used': init is not None}})
    result = tracker.track(dets, rig, model_obj, framemap, old.fridx, p_opts, t_opts, n_cpu=n_cpu,
                           progress=progress, meta=meta, init=init)
    result.header = header
    result.output_opts = old.output_opts  # same table layout and decimal digits as before, unless changed
    result.save(pose_file, output_opts)
    if progress:
        print(result.summary())
        print(f"Saved {pose_file}")
    return result
