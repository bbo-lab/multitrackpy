"""python -m multitrackpy.replace_model POSES MODEL: track again with another object model, reusing detections."""
import argparse
import logging

from multitrackpy import pipeline, pose, results, tracker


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
    pose.OPTIONS.add_to(parser, 'pose options (default: as in the existing result)')
    tracker.OPTIONS.add_to(parser, 'tracking options (default: as in the existing result)')
    results.OPTIONS.add_to(parser, 'output options (default: as in the existing result)')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format='%(message)s')
    pipeline.replace_model(args.poses, args.model, out=args.out, use_old_poses=not args.from_scratch,
                           detections=args.detections, calibration=args.calibration, n_cpu=args.n_cpu,
                           progress='bar' if args.progress else True,
                           pose_opts=pose.OPTIONS.given(args), tracking_opts=tracker.OPTIONS.given(args),
                           output_opts=results.OPTIONS.given(args))


if __name__ == "__main__":
    main()
