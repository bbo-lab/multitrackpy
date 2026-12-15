"""python -m multitrackpy.replace_model POSES MODEL: track again with another object model, reusing detections."""
import argparse
import logging

from multitrackpy import pipeline
from multitrackpy.options import add_arguments as _add_opts, from_arguments as _collect_opts
from multitrackpy.pose import get_default_pose_opts
from multitrackpy.results import get_default_output_opts
from multitrackpy.tracker import get_default_tracking_opts


def main():
    parser = argparse.ArgumentParser(
        prog='python -m multitrackpy.replace_model',
        description="Track again with another object model. The detections of the existing result are reused, no "
                    "video is read. If the new model fits to the old one (other coordinate system, LEDs added, "
                    "removed or corrected), the old poses are converted and only refined.")
    parser.add_argument('poses', help="The existing result "
                                      "(PREFIX_transformation_tracking_leds_to_camera_system.yml)")
    parser.add_argument('model', help="New object model file")
    parser.add_argument('--out', default=None,
                        help="Prefix of the new model and pose files (default: replace the existing ones)")
    parser.add_argument('--from_scratch', action='store_true',
                        help="Do not start from the old poses, search every frame anew")
    parser.add_argument('--detections', default=None,
                        help="Detections file, if it is no longer where the existing result says")
    parser.add_argument('--calibration', default=None,
                        help="Calibration file, if it is no longer where the existing result says")
    parser.add_argument('--n_cpu', type=int, default=4)
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--progress', action='store_true', help="Show a tqdm progress bar")
    _add_opts(parser, 'pose options (default: as in the existing result)', 'pose_', get_default_pose_opts())
    _add_opts(parser, 'tracking options (default: as in the existing result)', 'track_',
              get_default_tracking_opts())
    _add_opts(parser, 'output options (default: as in the existing result)', 'out_', get_default_output_opts())
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format='%(message)s')
    pipeline.replace_model(args.poses, args.model, out=args.out, use_old_poses=not args.from_scratch,
                           detections=args.detections, calibration=args.calibration, n_cpu=args.n_cpu,
                           progress='bar' if args.progress else True,
                           pose_opts=_collect_opts(args, 'pose_', get_default_pose_opts()),
                           tracking_opts=_collect_opts(args, 'track_', get_default_tracking_opts()),
                           output_opts=_collect_opts(args, 'out_', get_default_output_opts()))


if __name__ == "__main__":
    main()
