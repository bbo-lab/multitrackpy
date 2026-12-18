"""Tests of marks -> 3d points -> coordinate systems, on the synthetic cameras of test_synthetic.py.

Run with pytest, or directly: python tests/test_frames.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
from test_synthetic import make_rig, make_poses  # noqa: E402

from multitrackpy import frames, timing, triangulate  # noqa: E402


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


def test_xyplane_from_horizontal_plane():
    rig, rng = make_rig(), np.random.default_rng(3)
    # A tilted floor below the cameras, in calibration coordinates
    tilt = Rotation.from_euler('xy', [0.2, -0.15]).as_matrix()
    floor_origin = np.array([1.0, 2.0, -3.0])
    on_floor = np.array([[0, 0, 0], [10, 0, 0], [0, 8, 0], [-4, 7, 0], [-7, -6, 0], [5, -9, 0.0]])  # counterclockwise
    points = on_floor @ tilt.T + floor_origin
    cams, xy, index = clicks(rig, points, rng, noise=0.2)
    solved = np.array([triangulate.world_point(rig, cams[index == i], xy[index == i]).point for i in range(len(points))])
    assert np.abs(solved - points).max() < 0.05

    # z up, origin at the first point, x from the first to the second point
    frame, plane = frames.xyplane_from_points(solved)
    assert plane.rms < 0.03 and np.allclose(np.cross(frame.R[0], frame.R[1]), frame.R[2])
    assert np.allclose(frame.R @ frame.R.T, np.eye(3), atol=1e-12)
    in_world = frame.apply(points)
    assert np.abs(in_world - on_floor).max() < 0.08, np.abs(in_world - on_floor).max()  # the marked system is recovered
    assert np.all(frame.apply(rig.centers)[:, 2] > 50)  # cameras are above the floor
    assert np.allclose(frame.inverse().apply(in_world), points)
    first, second = frame.apply(solved[0]), frame.apply(solved[1])
    assert np.allclose(first[:2], 0, atol=1e-9) and second[0] > 9 and abs(second[1]) < 1e-9
    # The order gives the direction of z (right-hand rule), wherever it starts and whatever the direction of the floor
    for turn in (np.eye(3), Rotation.from_rotvec([3.0, 0.2, 0]).as_matrix(), Rotation.from_rotvec([0, 1.6, 0.4]).as_matrix()):
        for k in range(len(solved)):
            around = np.roll(solved, k, axis=0) @ turn.T
            assert np.allclose(frames.right_hand_plane(around).normal, turn @ plane.normal, atol=1e-9)
            assert np.allclose(frames.right_hand_plane(around[::-1]).normal, -turn @ plane.normal, atol=1e-9)
    clockwise, down = frames.xyplane_from_points(solved[[0, 1, 5, 4, 3, 2]])
    assert np.allclose(clockwise.R, frame.R * [[1], [-1], [-1]], atol=1e-9) and np.allclose(down.distance[:2], -plane.distance[:2])
    # Other origin and x; points off the plane are projected onto it
    other, _ = frames.xyplane_from_points(solved, origin=solved[2], x_point=solved[3])
    assert np.allclose(other.apply(solved[2])[:2], 0, atol=1e-9) and np.allclose(other.R[2], frame.R[2])
    lifted, _ = frames.xyplane_from_points(solved, origin=solved[0] + 5 * plane.normal, x_point=solved[1] + 2 * plane.normal)
    assert np.allclose(lifted.R, frame.R, atol=1e-9) and np.allclose(lifted.t, frame.t, atol=1e-9)
    # Points on a line give no plane, and an outline that crosses itself or goes back on itself no direction
    square = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.0]])
    for bad, why in ((solved[:2], 'at least 3'), (np.outer(np.arange(4.0), [1, 2, 3]), 'on a line'),
                     (square[[0, 1, 3, 2]], 'crosses itself'), (square[[0, 1, 2, 1]], 'no area')):
        try:
            frames.xyplane_from_points(bad)
            raise AssertionError("no error for points that define no plane")
        except ValueError as e:
            assert why in str(e), e


def test_anatomy_from_eyes_and_nose():
    rng = np.random.default_rng(4)
    # Anatomical points in an anatomical system (FLU: x forward, y left, z up; without offset, the nose is straight
    # ahead of the point between the eyes), placed somewhere in model coordinates
    eye_left, eye_right, nose, ear = np.array([[0, 0.5, 0], [0, -0.5, 0], [1.2, 0, 0], [-0.8, 0.9, 0.3]])
    model_from_anat = Rotation.from_rotvec(rng.normal(size=3)).as_matrix()
    shift = np.array([-1.0, 0.3, 2.0])
    in_model = np.array([eye_left, eye_right, nose, ear]) @ model_from_anat.T + shift
    frame = frames.anatomy_from_eyes_nose(*in_model[:3])
    assert np.allclose(frame.apply(in_model), [eye_left, eye_right, nose, ear], atol=1e-12)
    assert np.allclose(np.cross(frame.R[0], frame.R[1]), frame.R[2])
    # Eyes that are not symmetric to the nose: left stays perpendicular to forward, the eyes are at +-y on average
    skewed = in_model[:3] + np.array([[0, 0, 0], [0, 0, 0], [0.0, 0.2, 0.1]]) @ model_from_anat.T
    f = frames.anatomy_from_eyes_nose(*skewed)
    a = f.apply(skewed)
    assert np.allclose(a[2, 1:], 0, atol=1e-12) and a[0, 1] > 0 > a[1, 1] and np.allclose(a[0] + a[1], 0, atol=1e-12)
    assert np.allclose(a[:2, 2], 0, atol=1e-12)  # up is perpendicular to the line between the eyes
    # Species offset: forward is turned towards up, so the nose is below forward; left stays
    turned = frames.anatomy_from_eyes_nose(*in_model[:3], pitch_offset=np.deg2rad(20))
    n = turned.apply(in_model[2])
    assert np.allclose(turned.R[1], frame.R[1]) and np.isclose(np.rad2deg(np.arctan2(-n[2], n[0])), 20)
    assert np.isclose(np.linalg.det(turned.R), 1)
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


def test_poses_in_xyplane_and_anatomy():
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
        R2, t2 = frames.apply(R, t, xyplane=w, anatomy=a)
        got = np.einsum('nij,j->ni', R2, x) + t2
        ok = np.isfinite(t[:, 0])
        assert np.allclose(got[ok], expected[ok], atol=1e-9) and np.all(np.isnan(got[~ok]))
        assert np.allclose(np.linalg.det(R2[ok]), 1)


def test_marked_objects_and_their_files():
    import shutil
    import tempfile
    import warnings
    from bbo import header as bbo_header
    from multitrackpy import kinds, markedobjects as mo, naming, objectmodel, provenance, results, transformations as tf
    from test_synthetic import MODEL
    rig, rng = make_rig(), np.random.default_rng(6)
    n = 400
    R, t = make_poses(n, rng)
    R[130], t[130] = np.nan, np.nan
    result = results.TrackingResult(
        fridx=np.arange(n), R=R, t=t, status=np.ones(n, dtype=np.int8), flags=np.zeros(n, dtype=np.uint8), quality={},
        match=None, n_cams=np.full(n, 4, dtype=np.int8), model=objectmodel.ObjectModel(MODEL, unit='cm'))

    def click_all(obj, name, world_point, fridx, cams=(0, 1, 2, 3), noise=0.2):
        xy = rig.project_pixels(np.asarray(world_point, dtype=float)[None])[:, 0]
        for cam in cams:
            obj.set_click(name, fridx, cam, xy[cam] + rng.normal(scale=noise, size=2))

    def fails(fun, *args, error=ValueError):
        try:
            fun(*args)
        except error:
            return True
        raise AssertionError(f"no error for {args}")

    # xy plane: points on a tilted floor, clicked at whatever frame. The object is the points only;
    # camera_system -> xyplane is made from it
    tilt = Rotation.from_euler('xy', [0.2, -0.15]).as_matrix()
    on_floor = np.array([[0, 0, 0], [10, 0, 0], [0, 8, 0], [-7, -6, 0], [5, -9, 0.0]])
    floor = on_floor @ tilt.T + [1.0, 2.0, -3.0]
    plane = mo.MarkedObject('xyplane', mo.CAMERA_SYSTEM, kind='xyplane')
    fails(tf.from_object, plane, rig)  # not solved
    for i, p in enumerate(floor):
        click_all(plane, f'p{i}', p, fridx=10 * i, cams=(i % 4, (i + 1) % 4, (i + 2) % 4))
    sol = plane.solve(rig)
    assert 'transformation' not in sol and np.all(sol['n_views'] == 3) and sol['click_used'].all()
    to_xyplane = tf.from_object(plane, rig)
    assert (to_xyplane.source, to_xyplane.target, to_xyplane.dynamic, to_xyplane.made_from) == (
        'camera_system', 'xyplane', False, 'xyplane')
    assert np.abs(to_xyplane.apply(floor) - on_floor).max() < 0.1 and (
        np.abs(list(to_xyplane.quality['plane_distance'].values())).max() < 0.1)
    assert to_xyplane.axes == 'enu' and to_xyplane.rule == {
        'method': 'plane_fit', 'normal': 'right_hand', 'origin': 'p0', 'up': 'normal', 'east': ['p0', 'p1'],
        'north': 'orthogonal', 'steps': ['up', 'east', 'north']}
    assert kinds.of('xyplane').warning(plane.solution['points'], rig) == ''
    assert 'away from the cameras' in kinds.of('xyplane').warning(plane.solution['points'][::-1], rig)
    # Three points define a plane, two do not: the points are solved, but there is no transformation
    plane.remove_click('p2'), plane.remove_click('p3'), plane.remove_click('p4', camera=0)
    assert plane.solve(rig)['n_views'].tolist() == [3, 3, 0, 0, 2] and tf.from_object(plane, rig) is not None
    plane.remove_click('p4', fridx=40)
    assert plane.solve(rig)['n_views'].tolist() == [3, 3, 0, 0, 0] and fails(tf.from_object, plane, rig)
    for i in (2, 3, 4):
        click_all(plane, f'p{i}', floor[i], fridx=5)
    assert plane.solution is None  # clicks changed: has to be solved again
    plane.solve(rig)
    to_xyplane = tf.from_object(plane, rig)

    # Anatomy: eyes and nose in tracking_leds, each clicked at a few frames in one or two cameras. The pitch offset
    # is not part of the object, but of tracking_leds -> anat
    anat_points = {'eye_left': [0.3, 0.6, 1.5], 'eye_right': [0.3, -0.6, 1.5], 'nose': [1.6, 0.0, 1.9], 'ear_left': [-0.5, 0.9, 1.2]}
    anatomy = mo.MarkedObject('anatomy', mo.TRACKING_LEDS, kind='anatomy', point_names=['ear_left'])
    assert anatomy.point_names == ['eye_left', 'eye_right', 'nose', 'ear_left']
    pitch = kinds.of('anatomy').OPTION
    assert pitch.to_rule(pitch.value('rat')) == {'pitch_offset': 'rat', 'pitch_offset_deg': 30.0}
    assert pitch.to_rule(pitch.value('custom', 12.5)) == {'pitch_offset': 'custom', 'pitch_offset_deg': 12.5}
    assert pitch.value() == ('none', 0.0) and pitch.value('mouse') == ('mouse', 40.0) and pitch.from_rule({}) is None
    for bad in (('cat', None), ('custom', None), ('rat', 10.0)):
        fails(pitch.value, *bad)
    for name, x in anat_points.items():
        for k, fridx in enumerate((20, 130, 250, 380)):  # 130 has no pose
            click_all(anatomy, name, R[fridx] @ x + t[fridx] if fridx != 130 else [0, 0, 0.0], fridx, cams=(k % 4, (k + 2) % 4))
    sol = anatomy.solve(rig, result)
    assert np.abs(sol['points'] - np.array(list(anat_points.values()))).max() < 0.05, sol['points']
    assert sol['n_views'].tolist() == [6, 6, 6, 6] and np.count_nonzero(~sol['click_used']) == 8
    to_anat = tf.from_object(anatomy, rig, 'rat')
    assert (to_anat.source, to_anat.target, to_anat.made_from) == ('tracking_leds', 'anat', 'anatomy')
    assert to_anat.rule['pitch_offset'] == 'rat' and to_anat.rule['pitch_offset_deg'] == 30.0
    assert to_anat.axes == 'flu' and list(to_anat.rule)[-1] == 'steps' and set(to_anat.rule['steps']) <= set(to_anat.rule)
    a = to_anat.apply(sol['points'])
    assert a[0, 1] > 0 > a[1, 1] and np.allclose(a[0] + a[1], 0, atol=1e-9)  # FLU, origin between the eyes
    assert np.isclose(np.rad2deg(np.arctan2(-a[2, 2], a[2, 0])), 30)  # forward is 30 degrees above the eyes-nose line
    flat = tf.from_object(anatomy, rig).apply(sol['points'])
    assert abs(flat[2, 2]) < 1e-9 and np.allclose(flat[:, 1], a[:, 1], atol=1e-9)  # same origin and left, other pitch
    fails(anatomy.solve, rig)  # an object in tracking_leds needs the poses
    nothing = mo.MarkedObject('nothing', mo.CAMERA_SYSTEM)
    nothing.solve(rig)
    fails(tf.from_object, nothing, rig), fails(tf.from_object, anatomy, rig, 'cat')  # no rule; no such option
    fails(mo.MarkedObject, 'x', mo.CAMERA_SYSTEM, False, 'anatomy'), fails(mo.MarkedObject, 'x', mo.CAMERA_SYSTEM, True, 'xyplane')
    unknown = mo.MarkedObject('old', mo.CAMERA_SYSTEM, kind='of_another_version')  # has points, nothing follows from them
    fails(tf.from_object, unknown, rig)

    # A moving target: its own position in every frame
    target = mo.MarkedObject('target', mo.CAMERA_SYSTEM, dynamic=True)
    path = {fridx: np.array([0.05 * fridx - 5, 3.0, 2.0]) for fridx in (40, 41, 45)}
    for fridx, p in path.items():
        click_all(target, 'center', p, fridx, cams=(0, 2))
    click_all(target, 'center', [0, 0, 0.0], 50, cams=(1,))  # one view: no position
    sol = target.solve(rig)
    assert sol['fridx'].tolist() == [40, 41, 45, 50] and np.all(np.isnan(sol['points'][3]))
    assert np.abs(sol['points'][:3, 0] - np.array(list(path.values()))).max() < 0.05
    fails(mo.MarkedObject, 'leds', mo.TRACKING_LEDS)  # the LEDs are not marked

    # Between any two coordinate systems
    tracked = tf.Transformation('tracking_leds', 'camera_system', R, t, fridx=result.fridx)
    known = [to_xyplane, to_anat, tracked]
    eye = np.array(anat_points['eye_left'])
    eye_world = to_xyplane.apply(R[20] @ eye + t[20])
    anat_to_xyplane = tf.chain(known, 'anat', 'xyplane')
    assert anat_to_xyplane.dynamic and (anat_to_xyplane.source, anat_to_xyplane.target) == ('anat', 'xyplane')
    assert np.linalg.norm(anat_to_xyplane.apply(to_anat.apply(eye))[20] - eye_world) < 1e-9
    assert np.all(np.isnan(anat_to_xyplane.apply(to_anat.apply(eye))[130]))  # no pose
    assert anat_to_xyplane.apply(np.zeros((5, 3))).shape == (n, 5, 3)
    R2, t2 = frames.apply(R, t, xyplane=to_xyplane.frame(), anatomy=to_anat.frame())
    assert np.allclose(R2[20], anat_to_xyplane.R[20]) and np.allclose(t2[20], anat_to_xyplane.t[20])
    back = tf.chain(known, 'xyplane', 'tracking_leds')
    assert np.linalg.norm(back.apply(eye_world)[20] - eye) < 1e-9
    same = tf.chain(known, 'anat', 'anat')
    assert not same.dynamic and np.allclose(same.R, np.eye(3)) and np.allclose(same.t, 0)
    assert np.allclose(tf.chain(known, 'anat', 'tracking_leds').apply(to_anat.apply(eye)), eye)
    fails(tf.chain, [to_xyplane, tracked], 'anat', 'xyplane')

    # Files: next to the poses, readable again, valid after moving everything together
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / 'run').mkdir(), (tmp / 'repo').mkdir()
        (tmp / 'calib.yml').write_text('calibration\n')
        poses = naming.tracking_file(tmp / 'run' / 'a')
        result.header = provenance.make_header({'calibration': tmp / 'calib.yml'}, relative_to=poses.parent)
        result.save(poses)  # names no LEDs yet: they are written as an object next to it
        assert result.meta['leds'] == './a_object_leds.yml'
        result.model.animal = 'M1'
        framemap = timing.FrameMap.from_offsets([n] * 4, [-3, 0, 0, 0])
        files = [obj.save(poses, rig, result, framemap) for obj in (plane, anatomy, target)]
        assert [f.name for f in files] == ['a_object_xyplane.yml', 'a_object_anatomy.yml', 'a_object_target.yml']
        made = [tf.save(to_xyplane, poses, 'M1'), tf.save(to_anat, files[1], 'M1')]  # any file of the result gives the prefix
        # Only what moves with the LEDs belongs to the animal
        assert [yaml_of(f).get('animal') for f in files + made] == [None, 'M1', None, None, 'M1']
        assert sorted(f.name for f in (tmp / 'run').iterdir()) == [
            'a_object_anatomy.yml', 'a_object_anatomy_marks.csv', 'a_object_leds.yml', 'a_object_target.yml',
            'a_object_target_marks.csv', 'a_object_target_points.csv', 'a_object_xyplane.yml',
            'a_object_xyplane_marks.csv', 'a_transformation_camera_system_to_xyplane.yml',
            'a_transformation_tracking_leds_to_anat.yml', 'a_transformation_tracking_leds_to_camera_system.csv',
            'a_transformation_tracking_leds_to_camera_system.yml',
            'a_transformation_tracking_leds_to_camera_system_candidates.csv']
        head = provenance.read_header(files[1])
        assert head['dep-file_tracking'] == './a_transformation_tracking_leds_to_camera_system.csv'
        assert head['dep-file_marks'] == './a_object_anatomy_marks.csv'
        assert 'dep-hash_calibration' in head and 'dep-file_tracking' not in provenance.read_header(files[0])
        head = provenance.read_header(made[1])
        assert head['dep-file_object'] == './a_object_anatomy.yml' and 'dep-hash_object' in head
        for file in sorted((tmp / 'run').iterdir()):
            shutil.move(file, tmp / 'repo' / file.name)
        repo = tmp / 'repo'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', bbo_header.GeneratorMismatchWarning)
            for file in sorted(repo.iterdir()):
                assert bbo_header.check_header(file, recursive=True), file

        # Their files describe the columns of their tables
        from multitrackpy import textio
        for name, tables in (('xyplane', ['marks']), ('target', ['marks', 'points'])):
            info = yaml_of(repo / f'a_object_{name}.yml')
            assert list(info['columns']) == list(info['files']) == tables
            for table in tables:
                tab = textio.read_table(repo / info['files'][table], text_columns=('point',))
                assert set(tab) == set(info['columns'][table])
                assert table == 'marks' or np.array_equal(tab['time_frames'], tab['fridx'] - 3)
            used = info['columns']['marks']['used']
            assert list(used) == ['description', 'values'] and used['values'] == {0: 'unused', 1: 'used'}
        # What the packages say themselves, not what was installed some time
        import calibcamlib
        assert provenance.versions()['bbo-calibcamlib'] == calibcamlib.__version__

        # Objects hold points, transformations hold the rule and what they were made from
        info = yaml_of(repo / 'a_object_anatomy.yml')
        assert (info['format'], info['coordinate_system'], info['time'], info['unit']) == (
            'behaviortracking-object', 'tracking_leds', 'fixed', 'cm')
        assert 'transformation' not in info and 'rule' not in info
        assert info['points']['nose']['n_views'] == 6 and len(info['points']['nose']['coords']) == 3
        info = yaml_of(repo / 'a_transformation_tracking_leds_to_anat.yml')
        assert (info['format'], info['from'], info['to'], info['time'], info['made_from']) == (
            'behaviortracking-transformation', 'tracking_leds', 'anat', 'fixed', './a_object_anatomy.yml')
        for name, read in (('a_transformation_tracking_leds_to_anat', tf.read), ('a_object_leds', objectmodel.ObjectModel.load)):
            (tmp / 'former_name').mkdir(exist_ok=True)  # of the formats: still read
            text = (repo / f'{name}.yml').read_text()
            assert 'format: behaviortracking-' in text
            (tmp / 'former_name' / f'{name}.yml').write_text(text.replace('format: behaviortracking-', 'format: multitrackpy-'))
            assert read(tmp / 'former_name' / f'{name}.yml') is not None
        assert info['rule']['pitch_offset'] == 'rat' and info['rule']['pitch_offset_deg'] == 30.0
        for tr in (to_xyplane, to_anat):
            stored = tf.read(naming.transformation_file(repo / 'a', tr.source, tr.target))
            assert (stored.source, stored.target, stored.axes, stored.unit, stored.made_from, stored.rule) == (
                tr.source, tr.target, tr.axes, 'cm', tr.made_from, tr.rule)
            assert np.allclose(stored.R, tr.R, atol=1e-9) and np.allclose(stored.t, tr.t, atol=1e-5)
        stored = tf.read(naming.tracking_file(repo / 'a'))
        assert stored.dynamic and (stored.source, stored.target) == ('tracking_leds', 'camera_system')
        assert np.allclose(stored.t, t, atol=1e-3, equal_nan=True)
        for obj, name in ((plane, 'xyplane'), (anatomy, 'anatomy'), (target, 'target')):
            file = naming.object_file(repo / 'a', name)
            loaded = mo.MarkedObject.load(file)
            assert (loaded.kind, loaded.coordinate_system, loaded.dynamic, loaded.point_names) == (
                obj.kind, obj.coordinate_system, obj.dynamic, obj.point_names)
            loaded.solve(rig, result)
            assert np.allclose(loaded.solution['points'], obj.solution['points'], atol=0.02, equal_nan=True)
            stored = mo.read_points(file)
            assert (stored['kind'], stored['coordinate_system'], stored['dynamic']) == (obj.kind, obj.coordinate_system, obj.dynamic)
            assert np.allclose(stored['points'], obj.solution['points'], atol=1e-4, equal_nan=True)
        # A transformation can be made again from the stored points, e.g. with another pitch offset
        again = tf.from_object(mo.read_points(repo / 'a_object_anatomy.yml'), rig, 'rat')
        assert np.allclose(again.R, to_anat.R, atol=1e-3) and np.allclose(again.t, to_anat.t, atol=1e-3)
        assert tf.from_object(mo.read_points(repo / 'a_object_anatomy.yml'), rig, 'mouse').rule['pitch_offset_deg'] == 40

        # The LEDs are an object in the same format: fixed points in tracking_leds, found by tracking
        leds_file = naming.object_file(repo / 'a', 'leds')
        leds = mo.read_points(leds_file)
        assert (leds['name'], leds['kind'], leds['coordinate_system'], leds['dynamic'], leds['unit']) == (
            'leds', 'leds', 'tracking_leds', False, 'cm')
        assert leds['point_names'] == result.model.led_names and np.allclose(leds['points'], MODEL)
        again = objectmodel.ObjectModel.load(leds_file)
        assert np.allclose(again.space_coords, MODEL) and again.led_names == result.model.led_names
        fails(mo.MarkedObject.load, leds_file)  # not marked
        assert results.TrackingResult.load(naming.tracking_file(repo / 'a')).model.n_leds == len(MODEL)
        fails(results.TrackingResult.load, repo / 'a_transformation_tracking_leds_to_anat.yml')  # no poses
        # A model written by hand needs just the positions
        assert objectmodel.ObjectModel.from_dict({'space_coords': MODEL.tolist()}).n_leds == len(MODEL)
        table = np.loadtxt(repo / 'a_object_target_points.csv', comments='#', skiprows=0, dtype=str, delimiter='\t')
        assert table[0].tolist() == ['fridx', 'time_frames', 'point', 'x', 'y', 'z', 'n_views', 'pixel_error'] and len(table) == 5
    for bad in ('a b', 'a/b', '', 'my_object_2', 'object_a', 'a_to_b'):
        fails(mo.object_files, 'x', bad)
    assert naming.object_name('./my_object_run_object_left_ear.yml') == 'left_ear'
    assert naming.prefix_of('d/my_transformation_run_object_left_ear_marks.csv') == Path('d/my_transformation_run')
    assert naming.prefix_of(naming.tracking_file('d/my_object_run').with_suffix('.csv')) == Path('d/my_object_run')


def test_scene_geometry_in_any_base_system():
    from multitrackpy import markedobjects as mo, objectmodel, results, scene as sc, transformations as tf
    from test_synthetic import MODEL
    rig, rng = make_rig(), np.random.default_rng(7)
    n = 300
    R, t = make_poses(n, rng)
    R[40], t[40] = np.nan, np.nan
    result = results.TrackingResult(
        fridx=np.arange(100, 100 + n), R=R, t=t, status=np.ones(n, dtype=np.int8), flags=np.zeros(n, dtype=np.uint8),
        quality={}, match=None, n_cams=np.full(n, 4, dtype=np.int8), model=objectmodel.ObjectModel(MODEL, unit='cm'))
    floor = np.array([[0, 0, -3.0], [10, 0, -3], [0, 8, -3], [-7, -6, -3]])
    plane = {'name': 'xyplane', 'kind': 'xyplane', 'coordinate_system': 'camera_system', 'dynamic': False,
             'point_names': ['p0', 'p1', 'p2', 'p3'], 'points': floor}
    anatomy = {'name': 'anatomy', 'kind': 'anatomy', 'coordinate_system': 'tracking_leds', 'dynamic': False,
               'point_names': ['eye_left', 'eye_right', 'nose'],
               'points': np.array([[0.3, 0.6, 1.5], [0.3, -0.6, 1.5], [1.6, 0.0, 1.9]])}
    target = {'name': 'target', 'kind': 'points', 'coordinate_system': 'camera_system', 'dynamic': True,
              'point_names': ['center'], 'fridx': np.array([120, 121, 125]),
              'points': np.array([[[1.0, 3, 2]], [[1.1, 3, 2]], [[np.nan] * 3]])}
    scene = sc.Scene(rig, result, [plane, anatomy, target], image_sizes=[(1280, 1024)] * 4)
    assert scene.systems() == ['camera_system', 'tracking_leds'] and list(scene.objects) == ['leds', 'xyplane', 'anatomy', 'target']
    assert not scene.available(('system', 'xyplane')) and scene.geometry(('system', 'xyplane')) == []
    assert scene.geometry(('object', 'leds'), base='xyplane') == []
    to_xyplane, to_anat = tf.from_object(plane, rig), tf.from_object(anatomy, rig, 'rat')
    scene.set_transformation(to_xyplane), scene.set_transformation(to_anat)
    assert scene.systems() == ['camera_system', 'xyplane', 'tracking_leds', 'anat']
    keys = [item.key for item in scene.items()]
    assert ('object_trajectory', 'leds') in keys and ('system_trajectory', 'anat') in keys and ('cameras', 'fields_of_view') in keys

    # The LEDs at a frame, in the systems
    f = 150
    i = f - 100
    scene.objects['leds']['struts'] = [[0, 1], [2, 3, 4]]
    points, struts = scene.geometry(('object', 'leds'), 'camera_system', f)
    assert np.allclose(points['xyz'], MODEL @ R[i].T + t[i]) and points['labels'] == result.model.led_names
    assert struts['kind'] == 'segments' and struts['xyz'].shape == (3, 2, 3)
    in_world = scene.geometry(('object', 'leds'), 'xyplane', f)[0]['xyz']
    assert np.allclose(in_world, to_xyplane.apply(MODEL @ R[i].T + t[i]))
    assert np.allclose(scene.geometry(('object', 'leds'), 'tracking_leds', f)[0]['xyz'], MODEL)
    assert np.allclose(scene.geometry(('object', 'leds'), 'anat', f)[0]['xyz'], to_anat.apply(MODEL))
    assert scene.geometry(('object', 'leds'), 'xyplane', 140) == [] and scene.geometry(('object', 'leds'), 'xyplane', 5) == []
    # With the head as base, the room moves: the plane is where the pose puts it
    plane_led = scene.geometry(('object', 'xyplane'), 'tracking_leds', f)
    assert np.allclose(plane_led[0]['xyz'], (floor - t[i]) @ R[i]) and plane_led[1]['kind'] == 'polygon'
    corners = scene.geometry(('object', 'xyplane'), 'xyplane', f)[1]['xyz']
    assert corners.shape == (4, 3) and np.allclose(corners[:, 2], 0, atol=1e-9)  # in the plane z = 0 of xyplane
    assert all(np.linalg.norm(corners - p, axis=1).min() < 1e-6 for p in to_xyplane.apply(floor))  # its points are the corners
    # Axes: x y z of anat in xyplane, from the point between the eyes
    axes, origin = scene.geometry(('system', 'anat'), 'xyplane', f, axis_length=2.0)
    eyes_mid = to_xyplane.apply(R[i] @ anatomy['points'][:2].mean(axis=0) + t[i])
    assert axes['colors'] == ['x', 'y', 'z'] and np.allclose(axes['xyz'][:, 0], eyes_mid) and np.allclose(origin['xyz'][0], eyes_mid)
    assert np.allclose(np.linalg.norm(axes['xyz'][:, 1] - axes['xyz'][:, 0], axis=1), 2.0)
    eye_left = to_xyplane.apply(R[i] @ anatomy['points'][0] + t[i])
    assert (eye_left - eyes_mid) @ (axes['xyz'][1, 1] - eyes_mid) > 0  # y points to the left eye
    own = scene.geometry(('system', 'xyplane'), 'xyplane', f, axis_length=1.0)[0]['xyz']
    assert np.allclose(own[:, 0], 0) and np.allclose(own[:, 1], np.eye(3))
    # Trajectories: only of what moves in the base system; decimated; window around the frame
    assert not scene.available(('object_trajectory', 'xyplane'), 'xyplane') and scene.available(('object_trajectory', 'xyplane'), 'anat')
    assert not scene.available(('object_trajectory', 'leds'), 'anat') and not scene.available(('system_trajectory', 'anat'), 'tracking_leds')
    path = scene.geometry(('system_trajectory', 'tracking_leds'), 'xyplane', f, max_points=50)[0]
    assert len(path['fridx']) == 50 and np.allclose(path['xyz'][1], to_xyplane.apply(t[path['fridx'][1] - 100]))
    near = scene.geometry(('object_trajectory', 'leds'), 'camera_system', f, window=10)
    assert len(near) == len(MODEL) and near[0]['fridx'].tolist() == list(range(140, 161))
    assert np.all(np.isnan(near[0]['xyz'][0])) and np.allclose(near[2]['xyz'][10], MODEL[2] @ R[i].T + t[i])
    moving = scene.geometry(('object_trajectory', 'target'), 'xyplane', f)[0]
    assert moving['fridx'].tolist() == [120, 121, 125] and np.allclose(moving['xyz'][1], to_xyplane.apply([1.1, 3, 2]))
    assert np.allclose(scene.geometry(('object', 'target'), 'camera_system', 120)[0]['xyz'], [[1.0, 3, 2]])
    assert scene.geometry(('object', 'target'), 'camera_system', 125) == [] == scene.geometry(('object', 'target'), 'xyplane', 130)
    # Cameras
    cams, look = scene.geometry(('cameras', 'positions'), 'xyplane', f)
    assert np.allclose(cams['xyz'], to_xyplane.apply(rig.centers)) and cams['labels'][0] == 'cam 1' and look['xyz'].shape == (4, 2, 3)
    fov = scene.geometry(('cameras', 'fields_of_view'), 'camera_system', f, fov_distance=50.0)[0]['xyz']
    assert fov.shape == (32, 2, 3) and np.allclose(fov[0, 0], rig.centers[0])
    assert np.allclose((fov[:4, 1] - rig.centers[0]) @ rig.R[0, 2], 50.0)  # flat end at the distance
    corner = sc.project(rig, 0, fov[0, 1])
    assert np.allclose(corner, [0, 0], atol=0.5), corner  # the pyramid goes through the corners of the image
    # Projection into a video; nothing behind the camera
    xy = sc.project(rig, 1, points['xyz'])
    assert np.allclose(xy, rig.project_pixels(points['xyz'])[1])
    behind = rig.centers[1] - 5 * rig.R[1, 2]
    assert np.all(np.isnan(sc.project(rig, 1, np.array([behind, [np.nan] * 3])))) and sc.project(rig, 1, np.zeros((0, 3))).shape == (0, 2)
    # Without poses: only what is fixed in camera_system
    bare = sc.Scene(rig, None, [plane], [to_xyplane])
    assert bare.systems() == ['camera_system', 'xyplane'] and len(bare.geometry(('object', 'xyplane'), 'xyplane', 0)) == 2
    assert bare.geometry(('cameras', 'fields_of_view')) == []
    scene.set_object(mo.MarkedObject('fresh', mo.CAMERA_SYSTEM))  # not solved yet: nothing to show
    assert scene.geometry(('object', 'fresh'), 'xyplane', f) == []


def test_outline_of_an_xy_plane():
    """The marked points are the corners of the area that is drawn, in their order."""
    from itertools import permutations
    from scipy.spatial.transform import Rotation as Rot
    from multitrackpy import kinds
    outline = kinds.of('xyplane').polygon
    R, shift = Rot.from_euler('zyx', [20, 40, -70], degrees=True).as_matrix(), np.array([3.0, -1, 2])

    def same_way_round(found, true):
        return len(found) == len(true) and any(np.allclose(np.roll(order, k, axis=0), true, atol=1e-9)
                                               for order in (found, found[::-1]) for k in range(len(true)))

    arena = np.array([[0, 0, 0], [40, 0, 0], [40, 25, 0], [0, 25, 0]]) @ R.T + shift
    for order in permutations(range(4)):
        assert np.allclose(outline(arena[list(order)]), arena[list(order)])
        assert same_way_round(outline(arena[list(order[:3])]), arena)  # the fourth corner is found
    assert same_way_round(outline(np.insert(arena, 1, np.nan, axis=0)), arena)  # a point that is not solved
    skewed = np.array([[0, 0, 0], [40, 0, 0], [50, 25, 0], [10, 25, 0]]) @ R.T + shift
    assert same_way_round(outline(skewed[[2, 0, 1]]), skewed)  # the corner with the widest angle is between the others
    # More points, not exactly in a plane: projected along its normal
    angle = np.deg2rad(60 * np.arange(6))
    hexagon = np.stack((20 * np.cos(angle), 20 * np.sin(angle), np.zeros(6)), axis=1)
    uneven = hexagon + np.outer([1, -1, 1, -1, 1, -1], [0, 0, 0.3])
    assert same_way_round(outline(uneven @ R.T + shift), hexagon @ R.T + shift)
    bent = np.array([[0, 0, 0], [4, 0, 0], [4, 1, 0], [1, 1, 0], [1, 3, 0], [0, 3, 0.0]]) @ R.T + shift  # an L
    assert np.allclose(outline(bent), bent) and np.allclose(frames.right_hand_plane(bent).normal, R[:, 2])
    assert outline(arena[:2]) is None and outline(np.outer(np.arange(4.0), [1, 2, 3])) is None


def yaml_of(file):
    from multitrackpy import textio
    return textio.read_yaml(file)


def test_rectangle():
    """The fit of a rectangle to its corners, and the object of this kind."""
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation as Rot
    from multitrackpy import frames, kinds, markedobjects as mo, scene as sc, things
    R, shift = Rot.from_euler('zyx', [20, 40, -70], degrees=True).as_matrix(), np.array([3.0, -1, 2])
    true = np.array([[0, 0, 0], [40, 0, 0], [40, 25, 0], [0, 25, 0]]) @ R.T + shift
    r = frames.fit_rectangle(true)
    assert np.allclose(r.corners, true) and np.allclose((r.width, r.height), (40, 25)) and np.allclose(r.distance, 0)
    three = true.copy()
    three[2] = np.nan
    r = frames.fit_rectangle(three)
    assert np.allclose(r.corners, true) and np.isnan(r.distance[2]) and np.allclose(r.distance[[0, 1, 3]], 0)
    # With errors: rectangular, and no other rectangle fits better (compared with a numerical search)
    rng = np.random.default_rng(1)
    for scale in (0.1, 5.0):
        noisy = true + rng.normal(scale=scale, size=(4, 3))
        r = frames.fit_rectangle(noisy)
        side_a, side_b = r.corners[1] - r.corners[0], r.corners[2] - r.corners[1]
        assert abs(side_a @ side_b) < 1e-9 and np.allclose(r.corners[0] + side_b, r.corners[3])

        def cost(p):
            axes = Rot.from_rotvec(p[3:6]).as_matrix()
            x = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * p[6:8] / 2
            return np.sum((x @ axes[:, :2].T + p[:3] - noisy) ** 2)

        start = np.concatenate((noisy.mean(axis=0), Rot.from_matrix(R).as_rotvec(), [40, 25]))
        best = minimize(cost, start, method='BFGS').fun
        assert np.sum(r.distance ** 2) < best * (1 + 1e-4), (np.sum(r.distance ** 2), best)
    for bad in (true[[0, 2, 1, 3]], np.where([[True], [True], [False], [False]], true, np.nan),
                np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])):
        try:
            frames.fit_rectangle(bad)
            raise AssertionError("no error for corners that make no rectangle")
        except ValueError:
            pass
    # The object: its corners are always there, and it is drawn complete with three of them
    obj = mo.MarkedObject('screen', mo.CAMERA_SYSTEM, kind='rectangle', point_names=['logo'])
    assert obj.point_names == ['corner0', 'corner1', 'corner2', 'corner3', 'logo']
    obj.solution = {'points': np.concatenate((three, [[np.nan] * 3]))}
    assert kinds.of('rectangle').describe(obj.solution['points'], 'cm').startswith('40.00 × 25.00 cm')
    corners = np.array(kinds.of('rectangle').info(obj.solution['points'])['rectangle']['corners'])
    assert np.isclose(np.linalg.norm(corners[1] - corners[0]), 40, atol=1e-3)
    scene = sc.Scene.__new__(sc.Scene)
    scene.objects = {'screen': sc.object_data(obj)}
    scene.points_in = lambda name, base, fridx: obj.solution['points'][None]
    points, polygon = things.available()['object'].geometry(scene, 'screen', 'camera_system', 0, None)
    assert len(points['xyz']) == 3 and polygon['kind'] == 'polygon' and np.allclose(polygon['xyz'], true)


if __name__ == '__main__':
    for name, fun in list(globals().items()):
        if name.startswith('test_'):
            fun()
            print(f"{name}: ok")
