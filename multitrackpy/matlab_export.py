"""python -m multitrackpy.matlab_export RESULT: write model and poses as a .mat file for MATLAB (multitrack / MTT).

RESULT is PREFIX_transformation_tracking_leds_to_camera_system.yml; the .mat file is PREFIX_poses.mat.

The .mat file is read by matlab/import_multitrackpy.m, which puts model and poses into an MTT file. It holds the
poses in the conventions of the MATLAB tool:

    frames          1 x N   time point indices, 1-based (fridx + 1), only frames that have a pose
    T               N x 3   position, X_world = R * x_model + T
    ea              N x 3   Euler angles (pitch, roll, yaw) in rad, R = pitchrollyaw2rotmat_dg(pitch, roll, yaw)
    detection_type  N x 1   see below
    space_coord     3 x L   object model
    ledname         1 x L   cell array of LED names
    n_frames                number of time points (fridx) of the recording, 0 if not known
    status, flags   N x 1   as in the pose table
    score, rms      N x 1   as in the pose table (NaN for results of the legacy method)

Detection types of MTT files are 0: multitrack, 1: python detection v1, 2: multitrack reverse mode, 3: multitrack
without neighbor, 4: manual. Results of the legacy method keep their types (0, 1, 2). Poses of the new method get
type 5 by default, which MATLAB does not know: such frames count as solved and are not detected again by multitrack
(it only overwrites types 0, 2, 3, 4).
"""
import argparse
from pathlib import Path

import numpy as np
import scipy.io

from multitrackpy import naming
from multitrackpy.methods.legacy import matrices_to_eas
from multitrackpy.paths import decode_path
from multitrackpy.results import TrackingResult

DETECTION_TYPE_MULTITRACKPY = 5


def export(poses, out=None, detection_type=DETECTION_TYPE_MULTITRACKPY):
    """poses: the result (PREFIX_transformation_tracking_leds_to_camera_system.yml). Writes PREFIX_poses.mat (or
    `out`). Returns the file name."""
    poses = decode_path(poses).with_suffix('.yml')
    prefix = naming.prefix_of(poses)
    out = prefix.with_name(prefix.name + '_poses.mat') if out is None else decode_path(out)
    res = TrackingResult.load(poses)
    ok = np.all(np.isfinite(res.t), axis=1) & np.all(np.isfinite(res.R), axis=(1, 2))
    n = int(np.count_nonzero(ok))
    types = np.full(n, float(detection_type))
    if 'detection_type' in res.quality:
        legacy = res.quality['detection_type'][ok].astype(float)
        types = np.where(np.isfinite(legacy), legacy, types)

    def column(values):
        return np.asarray(values, dtype=float)[ok].reshape(-1, 1)

    scipy.io.savemat(out, {
        'frames': (res.fridx[ok] + 1).astype(float).reshape(1, -1),
        'T': res.t[ok].reshape(-1, 3),
        'ea': matrices_to_eas(res.R[ok]).reshape(-1, 3),
        'detection_type': types.reshape(-1, 1),
        'space_coord': np.ascontiguousarray(res.model.space_coords.T),
        'ledname': np.array(list(res.model.led_names), dtype=object).reshape(1, -1),
        'n_frames': float(res.meta.get('n_frames') or 0),
        'status': column(res.status),
        'flags': column(res.flags),
        'score': column(res.quality.get('score', np.full(len(res.fridx), np.nan))),
        'rms': column(res.quality.get('rms', np.full(len(res.fridx), np.nan))),
        'source': Path(poses).name,
        'format': 'multitrackpy-matlab-export',
        'version': 1.0,
    }, do_compression=True)
    return out


def main():
    parser = argparse.ArgumentParser(
        prog='python -m multitrackpy.matlab_export',
        description="Write object model and poses of a result as .mat file, to be imported into an MTT file with "
                    "matlab/import_multitrackpy.m.")
    parser.add_argument('poses', help="The result (PREFIX_transformation_tracking_leds_to_camera_system.yml)")
    parser.add_argument('--out', default=None, help="Output file (default: PREFIX_poses.mat)")
    parser.add_argument('--detection_type', type=int, default=DETECTION_TYPE_MULTITRACKPY,
                        help="Detection type that poses of the new method get in the MTT file")
    args = parser.parse_args()
    out = export(args.poses, args.out, args.detection_type)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
