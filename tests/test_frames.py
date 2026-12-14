"""Tests of marks -> 3d points -> coordinate systems, on the synthetic cameras of test_synthetic.py.

Run with pytest, or directly: python tests/test_frames.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
from test_synthetic import make_rig, make_poses  # noqa: E402

from multitrackpy import frames, triangulate  # noqa: E402


def clicks(rig, points, rng, noise=0.3):
    """Clicks on world points (n, 3) in all cameras: (cams (n * n_cams,), xy, index of the point)."""
    xy = rig.project_pixels(points)  # (n_cams, n, 2)
    cams = np.repeat(np.arange(rig.n_cams), len(points))
    index = np.tile(np.arange(len(points)), rig.n_cams)
    return cams, xy.reshape(-1, 2) + rng.normal(scale=noise, size=(len(cams), 2)), index


def test_world_point_from_clicks():
    rig, rng = make_rig(), np.random.default_rng(1)
    point = np.array([3.0, -4.0, 1.5])
    cams, xy, _ = clicks(rig, point[None], rng, noise=0)
    sol = triangulate.world_point(rig, cams, xy)
    assert sol.solved and sol.n_views == 4 and np.allclose(sol.point, point, atol=1e-6)
    assert sol.ray_distance.max() < 1e-6 and sol.pixel_error.max() < 1e-4 and sol.max_angle > 0.5
    # A wrong click stands out
    xy[2] += (25, 0)
    sol = triangulate.world_point(rig, cams, xy)
    assert np.argmax(sol.pixel_error) == 2 and sol.pixel_error[2] > 10 and np.linalg.norm(sol.point - point) < 0.5
    # One view, or two clicks of the same view, do not define a point
    assert not triangulate.world_point(rig, cams[:1], xy[:1]).solved
    assert not triangulate.world_point(rig, cams[[0, 0]], xy[[0, 0]]).solved
    assert triangulate.world_point(rig, cams[:2], xy[:2]).solved


def test_object_point_from_clicks_over_frames():
    """A point on the object, clicked in one camera at several frames (and in others at other frames)."""
    rig, rng = make_rig(), np.random.default_rng(2)
    R, t = make_poses(400, rng)
    nose = np.array([2.5, 0.3, 1.0])  # model coordinates
    frame_ids = np.array([10, 60, 130, 200, 290, 350])
    world = np.einsum('nij,j->ni', R[frame_ids], nose) + t[frame_ids]
    xy_all = rig.project_pixels(world)  # (n_cams, n, 2)
    # Only camera 0: the object turns between the frames, so the rays differ in model coordinates
    cams = np.zeros(len(frame_ids), dtype=int)
    sol = triangulate.object_point(rig, cams, xy_all[0], R[frame_ids], t[frame_ids])
    assert sol.solved and np.allclose(sol.point, nose, atol=1e-5), sol.point
    # Mixed cameras, noisy clicks, and a click at a frame without pose
    cams = np.array([0, 1, 2, 3, 0, 1])
    xy = xy_all[cams, np.arange(len(cams))] + rng.normal(scale=0.3, size=(len(cams), 2))
    R_click, t_click = R[frame_ids].copy(), t[frame_ids].copy()
    R_click[4], t_click[4] = np.nan, np.nan
    sol = triangulate.object_point(rig, cams, xy, R_click, t_click)
    assert sol.n_views == 5 and not sol.used[4] and np.isnan(sol.pixel_error[4])
    assert np.linalg.norm(sol.point - nose) < 0.05 and np.nanmax(sol.pixel_error) < 1.5, (sol.point, sol.pixel_error)


def test_world_from_horizontal_plane():
    rig, rng = make_rig(), np.random.default_rng(3)
    # A tilted floor below the cameras, in calibration coordinates
    tilt = Rotation.from_euler('xy', [0.2, -0.15]).as_matrix()
    floor_origin = np.array([1.0, 2.0, -3.0])
    on_floor = np.array([[0, 0, 0], [10, 0, 0], [0, 8, 0], [-7, -6, 0], [5, -9, 0], [-4, 7, 0.0]])
    points = on_floor @ tilt.T + floor_origin
    cams, xy, index = clicks(rig, points, rng, noise=0.2)
    solved = np.array([triangulate.world_point(rig, cams[index == i], xy[index == i]).point for i in range(len(points))])
    assert np.abs(solved - points).max() < 0.05
    up = rig.centers.mean(axis=0)

    frame, plane = frames.world_from_plane(solved, up, origin=solved[0], x_point=solved[1])
    assert plane.rms < 0.03 and np.allclose(np.cross(frame.R[0], frame.R[1]), frame.R[2])
    assert np.allclose(frame.R @ frame.R.T, np.eye(3), atol=1e-12)
    in_world = frame.apply(points)
    assert np.abs(in_world - on_floor).max() < 0.08, np.abs(in_world - on_floor).max()  # the marked system is recovered
    assert np.all(frame.apply(rig.centers)[:, 2] > 50)  # cameras are above the floor
    assert np.allclose(frame.inverse().apply(in_world), points)

    # z down: same origin and x, cameras at negative z
    down, _ = frames.world_from_plane(solved, up, origin=solved[0], x_point=solved[1], z_up=False)
    assert np.all(down.apply(rig.centers)[:, 2] < -50) and np.allclose(down.R[0], frame.R[0])
    assert np.allclose(np.cross(down.R[0], down.R[1]), down.R[2])
    # Defaults: origin in the centroid, x along the x axis of camera 0; origin and x points off the plane are projected
    default, plane = frames.world_from_plane(solved, up)
    assert np.allclose(default.apply(solved.mean(axis=0)), 0, atol=1e-9)
    assert default.R[0] @ np.array([1.0, 0, 0]) > 0.9 and abs(default.R[1] @ np.array([1.0, 0, 0])) < 1e-9
    lifted, _ = frames.world_from_plane(solved, up, origin=solved[0] + 5 * plane.normal, x_point=solved[1] + 2 * plane.normal)
    assert np.allclose(lifted.R, frame.R, atol=1e-9) and np.allclose(lifted.t, frame.t, atol=1e-9)
    # Points on a line give no plane
    for bad in (solved[:2], np.outer(np.arange(4.0), [1, 2, 3])):
        try:
            frames.world_from_plane(bad, up)
            raise AssertionError("no error for points that define no plane")
        except ValueError:
            pass


def test_anatomy_from_eyes_and_nose():
    rng = np.random.default_rng(4)
    # Anatomical points in an anatomical system (x forward, y right, z down; eyes and nose are in the plane z = 0 by
    # definition), placed somewhere in model coordinates
    eye_left, eye_right, nose, ear = np.array([[0, -0.5, 0], [0, 0.5, 0], [1.2, 0.1, 0], [-0.8, 0.9, -0.3]])
    model_from_anat = Rotation.from_rotvec(rng.normal(size=3)).as_matrix()
    shift = np.array([-1.0, 0.3, 2.0])
    in_model = np.array([eye_left, eye_right, nose, ear]) @ model_from_anat.T + shift
    frame = frames.anatomy_from_eyes_nose(*in_model[:3])
    assert np.allclose(frame.apply(in_model), [eye_left, eye_right, nose, ear], atol=1e-12)
    assert np.allclose(np.cross(frame.R[0], frame.R[1]), frame.R[2])
    # The general rule: all pairs of axes give right handed systems with the points where they are asked for
    for first in 'xyz':
        for second in 'xyz':
            if first == second:
                continue
            f = frames.frame_from_three_points(in_model[0], in_model[1], in_model[2], first, second)
            i, j = 'xyz'.index(first), 'xyz'.index(second)
            a, b = f.apply(in_model[1]), f.apply(in_model[2])
            assert np.allclose(f.apply(in_model[0]), 0) and np.isclose(np.linalg.det(f.R), 1)
            assert a[i] > 0 and np.allclose(np.delete(a, i), 0) and b[j] > 0 and np.isclose(b[3 - i - j], 0)
    try:
        frames.anatomy_from_eyes_nose(in_model[0], in_model[1], 0.5 * (in_model[0] + in_model[1]))
        raise AssertionError("no error for a nose between the eyes")
    except ValueError:
        pass


def test_poses_in_world_and_anatomy():
    rng = np.random.default_rng(5)
    R, t = make_poses(50, rng)
    R[7], t[7] = np.nan, np.nan
    world = frames.Frame(Rotation.from_rotvec([0.3, -0.2, 1.0]).as_matrix(), [5.0, -2.0, 30.0])
    anatomy = frames.Frame(Rotation.from_rotvec([-0.5, 0.1, 0.4]).as_matrix(), [0.2, 1.0, -0.7])
    point_anat = np.array([0.7, -0.2, 0.3])
    point_model = anatomy.inverse().apply(point_anat)
    in_cal = np.einsum('nij,j->ni', R, point_model) + t
    for w, a, x, expected in ((world, anatomy, point_anat, world.apply(in_cal)), (world, None, point_model, world.apply(in_cal)),
                              (None, anatomy, point_anat, in_cal), (None, None, point_model, in_cal)):
        R2, t2 = frames.apply(R, t, world=w, anatomy=a)
        got = np.einsum('nij,j->ni', R2, x) + t2
        ok = np.isfinite(t[:, 0])
        assert np.allclose(got[ok], expected[ok], atol=1e-9) and np.all(np.isnan(got[~ok]))
        assert np.allclose(np.linalg.det(R2[ok]), 1)


if __name__ == '__main__':
    for name, fun in list(globals().items()):
        if name.startswith('test_'):
            fun()
            print(f"{name}: ok")
