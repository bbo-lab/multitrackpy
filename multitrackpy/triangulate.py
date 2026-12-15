"""3d points from marks: positions that were clicked in the videos (see docs/gui_plan.md).

A click is a pixel position in the video of one camera at one frame. It defines a ray. A point that was clicked in
several views is the point closest to all of its rays. What the rays have to be expressed in depends on what the
point is attached to:

 * the room (ground plane, screens, objects): rays in calibration coordinates. The frames of the clicks do not
   matter, so the views can be taken at different times (world_point).
 * the tracked object (eyes, nose, parts of the implant): each ray is brought into the coordinate system of the
   object model with the pose of its frame. Views from many frames and cameras then add up to one point in model
   coordinates (object_point).

Both return a PointSolution, which also tells how well each click fits, to find wrong clicks.
"""
from dataclasses import dataclass

import numpy as np

from multitrackpy.geometry import lines_meeting_point


@dataclass
class PointSolution:
    """A point solved from clicks. Arrays have one entry per click, NaN for clicks that were not used."""
    point: np.ndarray  # (3,) NaN if not solvable
    used: np.ndarray  # (n,) bool: click entered the solution (object points: its frame has a pose)
    ray_distance: np.ndarray  # (n,) distance of the point from the ray of the click (calibration units)
    pixel_error: np.ndarray  # (n,) distance of the reprojected point from the click (px)
    max_angle: float  # largest angle between two of the rays (rad): small angles give an uncertain depth

    @property
    def n_views(self):
        return int(np.count_nonzero(self.used))

    @property
    def solved(self):
        return bool(np.all(np.isfinite(self.point)))


def click_rays(rig, cams, xy):
    """Rays of clicks in calibration coordinates. cams (n,) camera index, xy (n, 2) pixels of the video.
    Returns (origins (n, 3), unit directions (n, 3))."""
    cams = np.asarray(cams, dtype=int).reshape(-1)
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    directions = np.full((len(cams), 3), np.nan)
    for i_cam in np.unique(cams):
        sel = cams == i_cam
        directions[sel] = rig.virtual_to_rays(i_cam, rig.pixels_to_virtual(i_cam, xy[sel]))
    return rig.centers[cams], directions


def ray_points(rig, i_cam, xy, near, far, n=30):
    """Points (n, 3) in calibration coordinates along the ray of a click, between the distances near and far from
    the camera. Projected into another camera, they give the line on which the clicked point has to lie there
    (the epipolar line; curved by the lens distortion)."""
    origins, directions = click_rays(rig, [i_cam], xy)
    return origins[0] + np.linspace(near, far, n)[:, None] * directions[0]


def _max_angle(directions):
    if len(directions) < 2:
        return 0.0
    cos = np.clip(directions @ directions.T, -1, 1)
    return float(np.arccos(cos.min()))


def _solve(origins, directions, used, min_angle):
    n = len(used)
    ray_distance = np.full(n, np.nan)
    point = np.full(3, np.nan)
    angle = _max_angle(directions[used])
    if np.count_nonzero(used) >= 2 and angle >= min_angle:
        point, ray_distance[used] = lines_meeting_point(origins[used], directions[used])
        if not np.all(np.isfinite(point)):
            point, ray_distance = np.full(3, np.nan), np.full(n, np.nan)
    return point, ray_distance, angle


def world_point(rig, cams, xy, min_angle=np.deg2rad(1.0)):
    """Point in calibration coordinates from clicks on something that does not move.

    cams (n,), xy (n, 2): the clicks, at least two in different cameras. min_angle: the rays have to differ by at
    least this angle (rad), else the point is not solved.
    """
    cams = np.asarray(cams, dtype=int).reshape(-1)
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    origins, directions = click_rays(rig, cams, xy)
    used = np.all(np.isfinite(directions), axis=1)
    point, ray_distance, angle = _solve(origins, directions, used, min_angle)
    pixel_error = np.full(len(cams), np.nan)
    if np.all(np.isfinite(point)):
        projected = rig.project_pixels(point[None])[:, 0]  # (n_cams, 2)
        pixel_error[used] = np.linalg.norm(projected[cams[used]] - xy[used], axis=1)
    return PointSolution(point, used, ray_distance, pixel_error, angle)


def object_point(rig, cams, xy, R, t, min_angle=np.deg2rad(1.0)):
    """Point in the coordinates of the object model from clicks on something that moves rigidly with the object.

    cams (n,), xy (n, 2): the clicks. R (n, 3, 3), t (n, 3): the pose of the object at the frame of each click
    (X_world = R @ x_model + t); clicks at frames without pose (NaN) are not used. The views can be of one frame in
    several cameras, of one camera at several frames between which the object has turned, or any mix.
    """
    cams = np.asarray(cams, dtype=int).reshape(-1)
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    R = np.asarray(R, dtype=float).reshape(-1, 3, 3)
    t = np.asarray(t, dtype=float).reshape(-1, 3)
    origins, directions = click_rays(rig, cams, xy)
    used = np.all(np.isfinite(directions), axis=1) & np.all(np.isfinite(R), axis=(1, 2)) & np.all(np.isfinite(t), axis=1)
    # x_model = R.T @ (X_world - t)
    origins_m = np.einsum('nji,nj->ni', R, origins - t)
    directions_m = np.einsum('nji,nj->ni', R, directions)
    point, ray_distance, angle = _solve(origins_m, directions_m, used, min_angle)
    pixel_error = np.full(len(cams), np.nan)
    if np.all(np.isfinite(point)):
        for i in np.flatnonzero(used):
            projected = rig.project_pixels((R[i] @ point + t[i])[None])[cams[i], 0]
            pixel_error[i] = np.linalg.norm(projected - xy[i])
    return PointSolution(point, used, ray_distance, pixel_error, angle)
