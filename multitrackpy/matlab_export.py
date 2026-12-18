"""python -m multitrackpy.matlab_export RESULT: write model, poses, xy plane and anatomical points as a .mat file for MATLAB
(multitrack / MTT).

RESULT is PREFIX_transformation_tracking_leds_to_camera_system.yml; the .mat file is PREFIX_poses.mat.

The .mat file is read by matlab/import_multitrackpy.m, which puts all of it into an MTT file. It holds the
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

If there is an xy plane next to the result (PREFIX_transformation_camera_system_to_xyplane.yml, from a marked xy plane):

    xyplane_R, _T   3 x 3, 3 x 1   X_plane = R * X_camera + T, with z down as in MTT files: the coordinate system xyplane
                                   turned around x by 180 deg
    xyplane_p       3 x K   the solved points of the xy plane, in camera_system

If there are marked eyes and nose (an object of kind anatomy):

    anatpoints      3 x M   points that are solved, in the coordinates of space_coord
    anatpointnames  1 x M   cell array of their names in MTT files: le, re (eyes), ln, rn (nostrils, both are the nose).
                            Further points of the object keep their names

Detection types of MTT files are 0: multitrack, 1: python detection v1, 2: multitrack reverse mode, 3: multitrack
without neighbor, 4: manual. Results of the legacy method keep their types (0, 1, 2). Poses of the new method get
type 5 by default, which MATLAB does not know: such frames count as solved and are not detected again by multitrack
(it only overwrites types 0, 2, 3, 4).
"""
import argparse
from pathlib import Path

import numpy as np
import scipy.io

from multitrackpy import markedobjects, naming, transformations
from multitrackpy.geometry import matrices_to_eas
from multitrackpy.paths import decode_path
from multitrackpy.results import TrackingResult

DETECTION_TYPE_MULTITRACKPY = 5
KIND_ANATOMY = 'anatomy'
ANATOMY_LABELS = {'eye_left': ('le',), 'eye_right': ('re',), 'nose': ('ln', 'rn')}  # MTT files have nostrils, no nose
Z_DOWN = np.diag([1.0, -1.0, -1.0])  # z of the xy plane in MTT files points down, away from the cameras


def _solved_points(filename):
    """(names, points (k, 3)) of the points of a fixed object that have a position."""
    data = markedobjects.read_points(filename)
    ok = np.all(np.isfinite(data['points']), axis=1)
    return [name for name, solved in zip(data['point_names'], ok) if solved], data['points'][ok]


def _transformation(prefix, source, target):
    """The transformation next to the result, and the file of the object it was made from; None for what is not there."""
    filename = naming.transformation_file(prefix, source, target)
    if not filename.is_file():
        return None, None
    transformation = transformations.read(filename)
    made_from = transformation.made_from and naming.object_file(prefix, transformation.made_from)
    return transformation, made_from if made_from and made_from.is_file() else None


def xyplane_fields(prefix):
    """The xy plane as in MTT files (see module docstring), {} if there is none."""
    found, marked = _transformation(prefix, naming.CAMERA_SYSTEM, naming.XYPLANE)
    if found is None:
        return {}
    points = np.zeros((0, 3)) if marked is None else _solved_points(marked)[1]
    return {'xyplane_R': Z_DOWN @ found.R, 'xyplane_T': (Z_DOWN @ found.t).reshape(3, 1),
            'xyplane_p': np.ascontiguousarray(points.T)}


def anatomy_fields(prefix):
    """The anatomical points as in MTT files (see module docstring), {} if there are none. They are those that anat was made
    from; without anat (e.g. not all of them are solved), those of the only object of kind anatomy."""
    _, anatomy = _transformation(prefix, naming.TRACKING_LEDS, naming.ANAT)
    if anatomy is None:
        start = f'{prefix.name}_object_'
        files = [file for file in sorted(prefix.parent.iterdir()) if file.name.startswith(start) and file.suffix == '.yml'
                 and markedobjects.read_points(file)['kind'] == KIND_ANATOMY]
        if len(files) > 1:
            raise ValueError(f"There are several objects of kind {KIND_ANATOMY}, and no transformation to {naming.ANAT} that "
                             f"says which one to use: {', '.join(file.name for file in files)}")
        if not files:
            return {}
        anatomy, = files
    names, points = _solved_points(anatomy)
    labelled = [(label, xyz) for name, xyz in zip(names, points) for label in ANATOMY_LABELS.get(name, (name,))]
    if not labelled:
        return {}
    return {'anatpoints': np.stack([xyz for _, xyz in labelled], axis=1),
            'anatpointnames': np.array([label for label, _ in labelled], dtype=object).reshape(1, -1)}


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
        'version': 1.1,
        **xyplane_fields(prefix),
        **anatomy_fields(prefix),
    }, do_compression=True)
    return out


def main():
    parser = argparse.ArgumentParser(
        prog='python -m multitrackpy.matlab_export',
        description="Write object model and poses of a result, and the xy plane and anatomical points if they were marked, "
                    "as .mat file, to be imported into an MTT file with matlab/import_multitrackpy.m.")
    parser.add_argument('poses', help="The result (PREFIX_transformation_tracking_leds_to_camera_system.yml)")
    parser.add_argument('--out', default=None, help="Output file (default: PREFIX_poses.mat)")
    parser.add_argument('--detection_type', type=int, default=DETECTION_TYPE_MULTITRACKPY,
                        help="Detection type that poses of the new method get in the MTT file")
    args = parser.parse_args()
    out = export(args.poses, args.out, args.detection_type)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
