"""python -m multitrackpy.apply_corrections POSES: put the corrections file of a result into its poses."""
import argparse
import logging

from multitrackpy import pipeline


def main():
    parser = argparse.ArgumentParser(
        prog='python -m multitrackpy.apply_corrections',
        description="Put the corrections made by hand (PREFIX_corrections.csv) into the poses of a result, e.g. after "
                    "the file was edited. The poses are written again; no video is read. Tracking again "
                    "(multitrackpy.run, multitrackpy.replace_model) applies the corrections by itself.")
    parser.add_argument('poses', help="The result (PREFIX_transformation_tracking_leds_to_camera_system.yml)")
    parser.add_argument('--track_around', type=int, default=0, metavar='N',
                        help="Also follow the pose of each corrected frame for up to N frames in both directions, "
                             "where the poses there do not agree with it (default: 0, corrected frames only)")
    parser.add_argument('--detections', default=None,
                        help="Detections file, if it is no longer where the result says")
    parser.add_argument('--calibration', default=None,
                        help="Calibration file, if it is no longer where the result says")
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.ERROR, format='%(message)s')
    pipeline.apply_corrections(args.poses, track_around=args.track_around, detections=args.detections,
                               calibration=args.calibration)


if __name__ == "__main__":
    main()
