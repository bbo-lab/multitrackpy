import argparse
import logging

from multitrackpy import pipeline
from multitrackpy.detection import get_default_detection_opts
from multitrackpy.matlabmode import get_default_legacy_opts
from multitrackpy.objectmodel import get_default_model_opts
from multitrackpy.pose import get_default_pose_opts
from multitrackpy.tracker import get_default_output_opts, get_default_tracking_opts


def _add_opts(parser, title, prefix, defaults, bool_as_int=False):
    group = parser.add_argument_group(title)
    for key, value in defaults.items():
        if isinstance(value, bool) and bool_as_int:  # options that are on by default
            group.add_argument(f'--{prefix}{key}', type=lambda s: bool(int(s)), default=None, metavar=str(int(value)))
        elif isinstance(value, bool):
            group.add_argument(f'--{prefix}{key}', action='store_true', default=None)
        else:
            group.add_argument(f'--{prefix}{key}', type=type(value), default=None, metavar=str(value))


def _collect_opts(args, prefix, defaults):
    opts = {key: getattr(args, prefix + key) for key in defaults if getattr(args, prefix + key) is not None}
    return opts or None


def main():
    parser = argparse.ArgumentParser(
        prog='python -m multitrackpy',
        description="Track an LED head stage in multi camera videos. Writes <out>_detections.h5, <out>_model.yml "
                    "and <out>_poses.csv (tab separated, with <out>_poses.yml and <out>_poses_candidates.csv). "
                    "Frame indices are 0-based. The MTT based tracker of earlier versions is "
                    "available as 'python -m multitrackpy.legacy'.")
    parser.add_argument('calibration', help="calibcam calibration file (yml)")
    parser.add_argument('videos', nargs='+', help="One video per camera, in the order of the calibration")
    parser.add_argument('--out', required=True, help="Prefix of the output files")
    parser.add_argument('--detections_dir', default=None,
                        help="Directory for the (large, binary) detections file, if it should not be next to model "
                             "and poses, e.g. a project folder on a network drive while --out is in a git repository")
    parser.add_argument('--method', choices=('new', 'legacy'), default='new',
                        help="legacy: track as the MATLAB tool multitrack did (python detection v1, then image fit "
                             "with fminsearch from neighboring frames). Much slower, reads all frames again")
    parser.add_argument('--model', default=None, help="Object model file (default: build it automatically)")
    parser.add_argument('--frame_offsets', type=int, nargs='+', default=None,
                        help="Per camera: number of frames that the camera started late")
    parser.add_argument('--time_files', nargs='+', default=None,
                        help="Per camera: file with the time of each video frame (.npy or text)")
    parser.add_argument('--time_base', default=None,
                        help="File with the times that define the frame index (default: times of the first camera)")
    parser.add_argument('--no_interpolation', action='store_true',
                        help="With --time_files: use the closest camera frame instead of interpolating LED "
                             "coordinates between camera frames")
    parser.add_argument('--frames', type=int, nargs=2, default=None, metavar=('START', 'STOP'),
                        help="Frame range to track (0-based, STOP exclusive, -1: to the end)")
    parser.add_argument('--model_frames', type=int, default=3000,
                        help="Number of frames, spread over the recording, used to build the object model")
    parser.add_argument('--sensor_offsets', type=float, nargs='+', default=None, metavar='X Y',
                        help="Position of the first video pixel on the full sensor that the calibration refers to; "
                             "one X Y pair for all cameras, or one pair per camera. Default: read from the video "
                             "metadata (ccv header) via svidreader")
    parser.add_argument('--n_cpu', type=int, default=4)
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--progress', action='store_true',
                        help="Show tqdm progress bars (one for the detection, one for the poses) with rate and "
                             "remaining time, instead of a plain frame counter")
    _add_opts(parser, 'detection options', 'det_', get_default_detection_opts())
    _add_opts(parser, 'object model options', 'model_', get_default_model_opts())
    _add_opts(parser, 'pose options', 'pose_', get_default_pose_opts())
    _add_opts(parser, 'tracking options', 'track_', get_default_tracking_opts())
    _add_opts(parser, 'output options (pose table)', 'out_', get_default_output_opts())
    _add_opts(parser, 'legacy method options (--legacy_pydetect/_matlab/_reverse/_one_based_pixels 0 switch the '
                      'respective part off)', 'legacy_', get_default_legacy_opts(), bool_as_int=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format='%(message)s')
    logging.getLogger('svidreader').setLevel(logging.ERROR)

    pipeline.run(args.calibration, args.videos, args.out, model=args.model, frame_offsets=args.frame_offsets,
                 time_files=args.time_files, time_base_file=args.time_base, interpolate=not args.no_interpolation,
                 frames=args.frames, n_cpu=args.n_cpu, model_frames=args.model_frames,
                 sensor_offsets=args.sensor_offsets, detections_dir=args.detections_dir, method=args.method,
                 progress='bar' if args.progress else True,
                 legacy_opts=_collect_opts(args, 'legacy_', get_default_legacy_opts()),
                 output_opts=_collect_opts(args, 'out_', get_default_output_opts()),
                 detection_opts=_collect_opts(args, 'det_', get_default_detection_opts()),
                 model_opts=_collect_opts(args, 'model_', get_default_model_opts()),
                 pose_opts=_collect_opts(args, 'pose_', get_default_pose_opts()),
                 tracking_opts=_collect_opts(args, 'track_', get_default_tracking_opts()))


if __name__ == "__main__":
    main()
