"""python -m multitrackpy.v1: the tracker of multitrackpy 1.x, which works on MTT files of the MATLAB tool multitrack.

It triangulates bright pixels frame by frame and writes a .mat file that multitrack imports ("python detection v1").
The same detection is part of `python -m multitrackpy --method legacy` (methods/legacy.py), which does not need an
MTT file. `python -m multitrackpy.legacy` still starts this tool.
"""
from scipy.io import savemat
import numpy as np
import argparse
from datetime import datetime

from multitrackpy.v1 import mtt, mvd, helper
from multitrackpy.v1 import tracking
from multitrackpy.v1.tracking_opts import get_default_opts


def main():
    print(datetime.now().strftime("%m/%d/%Y, %H:%M:%S"))
    # Get default job options
    opts = get_default_opts()

    # Set up command line argument parser
    parser = argparse.ArgumentParser(description="Detect positions in multitrack file")
    parser.add_argument('START_IDX', type=int, help="Start frame idx")
    parser.add_argument('END_IDX', type=int, help="End frame idx")
    for key in opts:
        if not key == 'frame_idxs':
            if isinstance(opts[key], bool):
                parser.add_argument('--' + key, required=False, default=False, action='store_true')
            else:
                parser.add_argument('--' + key, type=type(opts[key]), required=opts[key] == '', nargs=1)

    args = parser.parse_args()
    print(args)
    # Modify defaults from command line
    for key in opts:
        if not key == 'frame_idxs' and args.__dict__[key] is not None:
            if isinstance(opts[key], bool):
                opts[key] = args.__dict__[key]
            else:
                opts[key] = args.__dict__[key][0]

    # Build frame range from command line
    if args.END_IDX == -1:
        args.END_IDX = mtt.read_frame_n(opts['mtt_file'])
    opts['frame_idxs'] = range(args.START_IDX, args.END_IDX)

    # Build video frames
    if args.mvd_file is not None:
        print(args.mvd_file)
        print(type(args.mvd_file))
        vidnames = mtt.read_video_paths(opts['video_dir'], opts['mtt_file'], filenames_only=True)
        time_base = mtt.read_time_base(opts['mtt_file'])
        mvd_times = mvd.read_times(opts['mvd_file'], vidnames)
        opts['frame_maps'] = [helper.find_closest_time(mvd_time, time_base) for mvd_time in mvd_times]

    print(opts)

    # Detect frames
    (R, t, errors, fr_out) = tracking.track_frames(opts)

    # Output detection success
    ref_errs = np.max(np.sort(errors, axis=1)[:, 0:3], axis=1)
    print(f'{np.sum(ref_errs < 0.1)}/{len(fr_out)}')

    # Save result together with space_coords
    space_coords = mtt.read_spacecoords(opts['mtt_file'])
    savename = f'{opts["mtt_file"][0:-4]}_pydetect_{fr_out[0] + 1}-{fr_out[-1] + 1}.mat'
    mdic = {'frames': fr_out + 1, 'R': R, 't': t, 'errors': errors, 'space_coords': space_coords}
    savemat(savename, mdic)


if __name__ == "__main__":
    main()
