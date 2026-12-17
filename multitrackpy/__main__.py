import argparse
import logging

from multitrackpy import methods, pipeline


def main():
    parser = argparse.ArgumentParser(
        prog='python -m multitrackpy',
        description="Track an LED head stage in multi camera videos. Writes <out>_detections.h5, the LEDs as "
                    "<out>_object_leds.yml, and the poses as "
                    "<out>_transformation_tracking_leds_to_camera_system.yml with its tables (.csv, tab separated, "
                    "and _candidates.csv). Frame indices are 0-based. The MTT based tracker of earlier versions is "
                    "available as 'python -m multitrackpy.v1'.")
    parser.add_argument('calibration', help="calibcam calibration file (yml)")
    parser.add_argument('videos', nargs='+', help="One video per camera, in the order of the calibration")
    parser.add_argument('--out', required=True, help="Prefix of the output files")
    parser.add_argument('--detections_dir', default=None,
                        help="Directory for the (large, binary) detections file, if it should not be next to model "
                             "and poses, e.g. a project folder on a network drive while --out is in a git repository")
    parser.add_argument('--method', choices=tuple(methods.available()), default='new',
                        help="legacy: track as the MATLAB tool multitrack did (python detection v1, then image fit "
                             "with fminsearch from neighboring frames). Much slower, reads all frames again")
    parser.add_argument('--model', default=None, help="Object model file (default: build it automatically)")
    parser.add_argument('--frame_offsets', type=int, nargs='+', default=None,
                        help="Per camera: number of frames that the camera started late (negative: early)")
    parser.add_argument('--time_files', nargs='+', default=None,
                        help="Per camera: file with the time of each video frame (.npy, text, or a table with a column "
                             "that is named after its unit, like t_us)")
    parser.add_argument('--time_unit', choices=('us', 'ms', 's'), default=None,
                        help="Unit of the numbers in files with times that do not name it")
    parser.add_argument('--time_offsets_us', type=int, nargs='+', default=None,
                        help="Per camera: microseconds that are added to the times of its file, if the files do not "
                             "share their zero")
    parser.add_argument('--time_base', default=None,
                        help="File with the times that define the frame index (default: times of the first camera)")
    parser.add_argument('--no_interpolation', action='store_true',
                        help="With --time_files: use the closest camera frame instead of interpolating LED "
                             "coordinates between camera frames")
    parser.add_argument('--frames', type=int, nargs=2, default=None, metavar=('START', 'STOP'),
                        help="Range of frame indices (positions in the time base) to track (0-based, STOP exclusive, "
                             "-1: to the end)")
    parser.add_argument('--model_frames', type=int, default=3000,
                        help="Number of frames, spread over the recording, used to build the object model")
    parser.add_argument('--sensor_offsets', type=float, nargs='+', default=None, metavar='X Y',
                        help="Position of the first video pixel on the full sensor that the calibration refers to; "
                             "one X Y pair for all cameras, or one pair per camera. Default: read from the video "
                             "metadata (ccv header) via svidreader")
    parser.add_argument('--animal', default=None,
                        help="Name of the animal that carries the LEDs, if there are several: it is written into the files")
    parser.add_argument('--n_cpu', type=int, default=4)
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--progress', action='store_true',
                        help="Show tqdm progress bars (one for the detection, one for the poses) with rate and "
                             "remaining time, instead of a plain frame counter")
    groups = pipeline.option_groups()
    for group in groups.values():
        group.add_to(parser)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format='%(message)s')
    logging.getLogger('svidreader').setLevel(logging.ERROR)

    pipeline.run(args.calibration, args.videos, args.out, model=args.model, frame_offsets=args.frame_offsets,
                 time_files=args.time_files, time_base_file=args.time_base, interpolate=not args.no_interpolation,
                 frames=args.frames, n_cpu=args.n_cpu, model_frames=args.model_frames,
                 sensor_offsets=args.sensor_offsets, detections_dir=args.detections_dir, method=args.method,
                 time_unit=args.time_unit, time_offsets_us=args.time_offsets_us, animal=args.animal,
                 progress='bar' if args.progress else True, **{name: group.given(args) for name, group in groups.items()})


if __name__ == "__main__":
    main()
