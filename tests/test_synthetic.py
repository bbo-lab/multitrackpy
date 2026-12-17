"""Tests on synthetic data: a known head stage moving in front of four synthetic cameras.

Run with pytest, or directly: python tests/test_synthetic.py
"""
import numpy as np
import calibcamlib
from scipy.spatial.transform import Rotation

from multitrackpy import detection, modelbuilder, objectmodel, results, textio, timing, tracker
from multitrackpy.cameras import CameraRig
from multitrackpy.observations import ObservationSource

# Three struts with 2, 3 and 3 LEDs, in canonical coordinates (cm)
MODEL = np.array([
    [0.0, 0.0, 0.0], [-1.78, 0.0, 0.43],
    [-2.07, -2.53, 0.0], [-2.18, -1.98, 0.20], [-2.36, -0.86, 0.64],
    [-2.19, 2.32, 0.0], [-2.34, 1.19, 0.33], [-2.43, 0.62, 0.53],
])
N_FRAMES = 400
IMAGE_SIZE = (1440, 1080)


def make_rig():
    """Four cameras on a ring, 70 cm above the origin, looking at it."""
    calibs = []
    for az in np.deg2rad([20, 110, 200, 290]):
        pos = np.array([45 * np.cos(az), 45 * np.sin(az), 70.0])
        z = -pos / np.linalg.norm(pos)
        x = np.cross([0, 0, 1.0], z)
        x /= np.linalg.norm(x)
        R = np.stack((x, np.cross(z, x), z))  # world -> cam
        calibs.append({
            'A': np.array([[1400.0, 0, 720], [0, 1400.0, 540], [0, 0, 1]]),
            'k': np.array([-0.04, 0.07, 0, 0, 0]),
            'rvec_cam': Rotation.from_matrix(R).as_rotvec(),
            'tvec_cam': -R @ pos,
        })
    return CameraRig(calibcamlib.Camerasystem.from_calibs(calibs))


def make_poses(n, rng):
    """Smooth random motion: wandering position, slowly changing orientation (mostly upright)."""
    s = np.linspace(0, 1, n)
    t = np.stack((6 * np.sin(2 * np.pi * s), 5 * np.cos(3 * np.pi * s), 1.5 * np.sin(5 * np.pi * s)), axis=1)
    yaw = 4 * np.pi * s + rng.uniform(0, 2 * np.pi)
    pitch = 0.35 * np.sin(7 * np.pi * s)
    roll = 0.3 * np.cos(5 * np.pi * s)
    # Model z points down (inner LEDs are below the outer ones): flip it to face the cameras
    flip = Rotation.from_euler('x', np.pi)
    R = (Rotation.from_euler('zyx', np.stack((yaw, pitch, roll), axis=1)) * flip).as_matrix()
    return R, t


def make_detections(rig, R, t, rng, noise=0.15, merge_dist=7.0, p_miss=0.1, n_clutter=1):
    """Detections as the detector would deliver them: merged blobs for close LEDs, missing LEDs, clutter."""
    n = R.shape[0]
    det = detection.Detections([n] * rig.n_cams)
    for i_cam in range(rig.n_cams):
        blobs, counts = [], np.zeros(n, dtype=np.int64)
        for i in range(n):
            xy = rig.project_pixels(MODEL @ R[i].T + t[i])[i_cam]
            xy = xy[rng.uniform(size=len(xy)) > p_miss]
            xy = xy + rng.normal(scale=noise, size=xy.shape)
            # LEDs that are close in the image become one blob
            groups = []
            for p in xy:
                for g in groups:
                    if min(np.linalg.norm(p - q) for q in g) < merge_dist:
                        g.append(p)
                        break
                else:
                    groups.append([p])
            frame_blobs = [(*np.mean(g, axis=0), 50.0 * len(g), 1e4 * len(g), 255.0, 1.0) for g in groups]
            for _ in range(n_clutter):
                frame_blobs.append((rng.uniform(0, IMAGE_SIZE[0]), rng.uniform(0, IMAGE_SIZE[1]), 30.0, 3e3, 150.0,
                                    1.0))
            counts[i] = len(frame_blobs)
            blobs.extend(frame_blobs)
        det.add(i_cam, np.arange(n), np.asarray(blobs, dtype=np.float32), counts,
                np.zeros(n, dtype=np.int8))
    return det


def led_error(result, R, t):
    """Largest LED position error per frame between tracked and true poses."""
    true = np.einsum('nij,lj->nli', R, MODEL) + t[:, None, :]
    return np.linalg.norm(result.led_positions() - true[result.fridx], axis=-1).max(axis=1)


def setup(seed=0, **kwargs):
    rng = np.random.default_rng(seed)
    rig = make_rig()
    R, t = make_poses(N_FRAMES, rng)
    det = make_detections(rig, R, t, rng, **kwargs)
    return rig, R, t, det


def track(det, rig, model, framemap=None, fridxs=None, **kwargs):
    """Tracking from detections (default: synchronized cameras), without output."""
    framemap = timing.FrameMap.synchronized(det.n_frames) if framemap is None else framemap
    return tracker.track(ObservationSource(det, rig, framemap), model, fridxs, progress=False, **kwargs)


def test_canonical_frame_is_reproducible():
    rng = np.random.default_rng(1)
    for _ in range(20):
        Rr = Rotation.random(random_state=rng).as_matrix()
        shuffled = rng.permutation(len(MODEL))
        points = (MODEL @ Rr.T + rng.uniform(-10, 10, 3))[shuffled]
        canon, struts, rule, order = objectmodel.canonicalize(points)
        assert rule == 'struts'
        assert struts == [[0, 1], [2, 3, 4], [5, 6, 7]]
        assert np.allclose(canon, MODEL, atol=1e-9)
        assert np.array_equal(shuffled[order], np.arange(len(MODEL)))


def test_canonical_frame_general_rule():
    rng = np.random.default_rng(2)
    points = rng.uniform(-2, 2, (7, 3)) * [1, 1, 0.2]  # no struts
    canon0 = objectmodel.canonicalize(points)[0]
    for _ in range(10):
        Rr = Rotation.random(random_state=rng).as_matrix()
        moved = (points @ Rr.T + rng.uniform(-10, 10, 3))[rng.permutation(len(points))]
        canon, struts, rule, _ = objectmodel.canonicalize(moved)
        assert rule == 'general' and struts is None
        assert np.allclose(canon, canon0, atol=1e-9)


def test_automatic_model():
    rig, R, t, det = setup()
    model = modelbuilder.build_model(ObservationSource(det, rig, timing.FrameMap.synchronized(det.n_frames)))
    assert model.n_leds == len(MODEL)
    assert model.struts == [[0, 1], [2, 3, 4], [5, 6, 7]]
    assert np.abs(model.space_coords - MODEL).max() < 0.05


def test_automatic_model_with_unsorted_triangulation():
    rig, R, t, det = setup()
    source = ObservationSource(det, rig, timing.FrameMap.synchronized(det.n_frames))
    try:
        modelbuilder.build_model(source, model_opts={'triangulation': 'unknown'})
        raise AssertionError("an unknown triangulation has to be refused")
    except ValueError as e:
        assert 'unsorted' in str(e)

    model =modelbuilder.build_model(source, model_opts={'triangulation': 'unsorted'})
    assert model.n_leds == len(MODEL)
    assert model.struts == [[0, 1], [2, 3, 4], [5, 6, 7]]
    assert np.abs(model.space_coords - MODEL).max() < 0.05
    # It keeps rays that the clean triangulation drops as ambiguous: more frames with enough points
    clean = modelbuilder.build_model(source)
    assert model.info['n_frames_clean'] > clean.info['n_frames_clean']
    # The points of a frame are LEDs of that frame
    points = modelbuilder.triangulate_unsorted(rig, source.blobs(0))
    true = MODEL @ R[0].T + t[0]
    assert len(points) >= 3
    assert np.linalg.norm(points[:, None] - true[None], axis=-1).min(axis=1).max() < 0.05


def test_tracking_with_merged_and_missing_leds():
    rig, R, t, det = setup()
    model = objectmodel.ObjectModel(MODEL)
    result = track(det, rig, model)
    ok = result.status == results.STATUS_OK
    assert ok.mean() > 0.95
    assert np.all(np.isnan(result.R[result.status == results.STATUS_FAILED]))
    # The poses are also available as bbo.geometry.RigidTransform
    transforms = result.transforms()
    assert np.allclose(transforms[ok].apply(MODEL[2]), result.led_positions()[ok, 2])
    assert np.array_equal(transforms.isnan(), np.isnan(result.t[:, 0]))
    assert np.max(led_error(result, R, t)[ok]) < 0.1
    assert np.count_nonzero(result.match == 2) > 0  # merged LEDs occurred and were used


def test_missing_camera_frames_and_offsets():
    rig, R, t, det = setup(seed=3)
    # Camera 1 started 5 frames late: its video frame i shows fridx i + 5
    late = 5
    det1 = detection.Detections(det.n_frames)
    for i_cam in range(rig.n_cams):
        shift = late if i_cam == 1 else 0
        for fr in range(N_FRAMES - shift):
            blobs = det.get(i_cam, fr + shift)
            det1.add(i_cam, [fr], blobs, [len(blobs)], [0])
    framemap = timing.FrameMap.from_offsets(det1.n_frames, [0, late, 0, 0])
    assert framemap.n_frames == N_FRAMES + late
    assert framemap.frame0[0, 1] == -1 and framemap.frame0[late, 1] == 0
    result = track(det1, rig, objectmodel.ObjectModel(MODEL), framemap, np.arange(N_FRAMES))
    ok = result.status == results.STATUS_OK
    assert ok.mean() > 0.9
    assert np.max(led_error(result, R, t)[ok]) < 0.1


def test_frame_times_with_interpolation():
    rig, R, t, det = setup(seed=4, p_miss=0.0, n_clutter=0)
    # All cameras run at the same rate, camera 2 is shifted by 0.4 frames
    base = np.arange(N_FRAMES) * 0.005
    times = [base, base, base - 0.4 * 0.005, base]
    framemap = timing.FrameMap.from_times(times, det.n_frames, interpolate=True)
    assert np.allclose(framemap.frac[5], [0, 0, 0.4, 0])
    result = track(det, rig, objectmodel.ObjectModel(MODEL), framemap)
    assert result.times is not None and (result.status == results.STATUS_OK).mean() > 0.9


def test_frame_times_with_gap_and_late_start():
    base = np.arange(20) * 0.005
    gappy = np.delete(base, [8, 9, 10])  # camera 1 dropped three frames
    late = base[5:] + 0.001  # camera 2 started 5 frames late, slightly shifted
    fm = timing.FrameMap.from_times([base, gappy, late], interpolate=True)
    assert fm.n_frames == 20
    assert list(fm.frame0[:, 0]) == list(range(20)) and np.all(fm.frac[:, 0] == 0)
    assert list(fm.frame0[7:12, 1]) == [7, -1, -1, -1, 8]  # no interpolation across the gap
    assert np.all(fm.frame0[:4, 2] == -1) and fm.frame0[6, 2] == 0 and np.isclose(fm.frac[6, 2], 0.8)
    nearest = timing.FrameMap.from_times([base, gappy, late], interpolate=False)
    assert list(nearest.cam_frames()[2]) == list(range(15))
    assert list(fm.cam_frames([6])[2]) == [0, 1]  # interpolation needs both neighbors


def test_generated_times():
    """Without files, frame i of a camera is at the time i + its offset, and the time base covers all cameras."""
    for offsets, times, first in ((None, range(0, 10), [0, 0]), ([0, 3], range(0, 13), [0, -1]),
                                  ([3, 0], range(0, 13), [-1, 0]), ([0, -3], range(-3, 10), [-1, 0]),
                                  ([-3, 0], range(-3, 10), [0, -1]), ([2, 5], range(0, 15), [-1, -1])):
        fm = timing.make_framemap([10, 10], offsets)
        assert np.array_equal(fm.times, times) and list(fm.frame0[0]) == first and not fm.frac.any(), offsets
        for cam in range(2):  # each frame once, at its time
            at = np.flatnonzero(fm.frame0[:, cam] >= 0)
            late = 0 if offsets is None else offsets[cam]
            assert list(fm.frame0[at, cam]) == list(range(10)) and np.array_equal(fm.times[at], np.arange(10) + late)
    # Results of versions up to 4.0.1 began at 0
    assert timing.make_framemap([10, 10], [0, -3], start=0).frame0[0].tolist() == [0, 3]


def test_files_with_frame_times():
    """Read as microseconds if their unit is known: from the name of their column, or if it is given."""
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        file, us = Path(tmp) / 'times.csv', ([1000, 6000], 'us')
        for text, unit, expected in (
                ('# a comment\nframe,t_us\n0,1000\n1,6000\n', None, us), ('i\ttime_ms\n0\t1\n1\t6\n', 'ms', us),
                ('t_s\n0.001\n0.006\n', None, us), ('1e-3\n6e-3\n', 's', us), ('0.001, 0.006', 's', us),
                ('0.001\n0.006\n', None, ([0.001, 0.006], None)), ('t_us\n1000\n6000\n', 's', None),
                ('t\n1\n2\n', None, None), ('t_us,time_s\n1,2\n2,3\n', None, None), ('t_frames\n1\n2\n', None, None),
                ('0.0000001\n0.0000002\n', 's', None), ('', 's', None)):
            file.write_text(text)
            try:
                times, found = timing.load_times(file, unit)
                assert expected is not None and (times.tolist(), found) == expected, text
            except ValueError:
                assert expected is None, text
        unix = [1789000000123456, 1789000000128457]
        np.save(Path(tmp) / 'times.npy', np.array(unix))
        assert timing.load_times(Path(tmp) / 'times.npy', 'us')[0].tolist() == unix
        fm = timing.make_framemap([2, 2], time_files=[Path(tmp) / 'times.npy'] * 2, time_unit='us', time_offsets_us=[-unix[0], -unix[0] + 1])
        assert fm.time_unit == 'us' and fm.times.tolist() == [0, 5001] and fm.frame0.tolist() == [[0, 0], [1, 0]]


def test_gaps_of_all_cameras_count():
    base = np.r_[np.arange(10), np.arange(10) + 500] * 0.005 + 1e-4 * np.random.default_rng(0).random(20)
    assert list(timing.elapsed_frames(base)) == list(range(10)) + list(range(500, 510))
    few = timing.elapsed_frames(base[[0, 2, 12]], [0, 2, 12])  # from so few, the usual distance is less exact
    assert list(few[:2]) == [0, 2] and abs(few[2] - 502) < 15
    assert list(timing.elapsed_frames([np.nan] * 3, [4, 5, 9])) == [4, 5, 9]
    # A frame after the gap is not decided by those before it
    rig, R, t, det = setup(seed=4, p_miss=0.0, n_clutter=0)
    times = np.arange(N_FRAMES) * 0.005
    times[20:] += 10
    fm = timing.FrameMap.from_times([times] * 4)
    result = track(det, rig, objectmodel.ObjectModel(MODEL), fm, np.arange(40))
    assert result.elapsed[19] == 19 and result.elapsed[20] == 2020
    assert not np.any(result.flags & results.FLAG_JUMP)


def test_ambiguous_frames_are_decided_by_neighbors():
    rng = np.random.default_rng(6)
    R, t = make_poses(4000, rng)  # slow motion between consecutive frames
    wrong =Rotation.from_euler('z', 120, degrees=True).as_matrix()
    n, K = 12, 3
    fridxs = np.concatenate((np.arange(8), [500, 501, 502, 503]))  # last four: far from every decided frame
    sol = tracker.FrameSolutions(R=np.full((n, K, 3, 3), np.nan), t=np.full((n, K, 3), np.nan),
                                 n_cand=np.ones(n, dtype=np.int8), ambiguous=np.zeros(n, dtype=bool))
    sol.R[:, 0], sol.t[:, 0] = R[:n], t[:n]
    # Frames 3, 4 and the last four are ambiguous; the wrong pose even has the better score (index 0)
    for i in (3, 4, 8, 9, 10, 11):
        sol.R[i, 1], sol.t[i, 1] = sol.R[i, 0], sol.t[i, 0]
        sol.R[i, 0] = sol.R[i, 1] @ wrong
        sol.n_cand[i], sol.ambiguous[i] = 2, True
    selected, status, flags = tracker.resolve_ambiguities(sol, fridxs, MODEL)
    assert list(selected[:8]) == [0, 0, 0, 1, 1, 0, 0, 0]
    assert list(status[3:5]) == [results.STATUS_RESOLVED] * 2
    assert np.all(selected[8:] == -1) and np.all(status[8:] == results.STATUS_AMBIGUOUS)
    assert np.all(flags[[3, 4, 8, 9, 10, 11]] & results.FLAG_AMBIGUOUS) and not np.any(flags[:3])


def test_result_file_roundtrip(tmp_path=None):
    import tempfile
    from pathlib import Path
    rig, R, t, det = setup(seed=5)
    result = track(det, rig, objectmodel.ObjectModel(MODEL), fridxs=np.arange(50))
    # Make it a result with everything in it: a failed frame, and an ambiguous one with candidates
    result.R[7], result.t[7], result.status[7] = np.nan, np.nan, results.STATUS_FAILED
    for key in result.quality:
        result.quality[key][7] = np.nan
    cand_R = np.full((1, 3, 3, 3), np.nan)
    cand_t = np.full((1, 3, 3), np.nan)
    cand_R[0, :2], cand_t[0, :2] = result.R[[20, 21]], result.t[[20, 21]]
    result.flags[20] |= results.FLAG_AMBIGUOUS
    result.candidates = results.PoseCandidates(
        index=np.array([20]), fridx=np.array([20]), R=cand_R, t=cand_t,
        score=np.array([[20.5, 19.25, np.nan]], dtype=np.float32), selected=np.array([0]))
    result.meta['videos'] = ['{storage}/cam1.ccv']
    with tempfile.TemporaryDirectory() as tmp:
        result.save(Path(tmp) / 'poses.csv')
        text = (Path(tmp) / 'poses.csv').read_text()
        loaded = results.TrackingResult.load(Path(tmp) / 'poses.csv')
        result.save(Path(tmp) / 'poses.csv')
        assert (Path(tmp) / 'poses.csv').read_text() == text  # writing is deterministic
        result.save(Path(tmp) / 'fine.csv', {'decimals_position': 7, 'decimals_rotation': 8, 'match': True})
        fine = results.TrackingResult.load(Path(tmp) / 'fine.csv')
        try:
            result.save(Path(tmp) / 'typo.csv', {'decimal_position': 7})
            raise AssertionError("misspelled option was not noticed")
        except KeyError:
            pass
        # A result written before there were quaternions: rotation vectors, and no entry that says so
        info = textio.read_yaml(Path(tmp) / 'fine.yml')
        assert info['pose'] == {'t': ['x', 'y', 'z'], 'quat': ['rx', 'ry', 'rz', 'rw']}
        assert info['convention'] == 'x_to = R @ x_from + t' and info['columns']['table']['flags']['bits'] == {1: 'ambiguous', 2: 'jump'}
        assert info['columns']['table']['status']['values'] == results.STATUS_NAMES
        for name in ('poses', 'fine'):  # with and without the column match
            described = textio.read_yaml(Path(tmp) / f'{name}.yml')['columns']
            assert list(described) == ['table', 'candidates'] and ('match' in described['table']) == (name == 'fine')
            for table, file in (('table', f'{name}.csv'), ('candidates', f'{name}_candidates.csv')):
                assert set(described[table]) == set(textio.read_table(Path(tmp) / file, text_columns=('match',)))
                for entry in described[table].values():
                    assert entry['description'] if isinstance(entry, dict) else entry
        for name in ('fine.csv', 'fine_candidates.csv'):
            tab = textio.read_table(Path(tmp) / name, text_columns=('match',))
            quat = np.stack([tab[k] for k in ('rx', 'ry', 'rz', 'rw')], axis=1)
            ok = np.isfinite(quat[:, 0])
            assert np.all(quat[ok, 3] >= 0) and np.allclose(np.linalg.norm(quat[ok], axis=1), 1)
            rvec = np.full((len(ok), 3), np.nan)
            rvec[ok] = Rotation.from_quat(quat[ok]).as_rotvec()
            tab.pop('rw'), tab.update(zip(('rx', 'ry', 'rz'), rvec.T))
            textio.write_table(Path(tmp) / name.replace('fine', 'old'), [
                (k, v if k == 'match' else textio.format_float(v, 8)) for k, v in tab.items()])
        info.pop('pose')
        textio.write_yaml(Path(tmp) / 'old.yml', {**info, 'format': 'multitrackpy-transformation'})  # its former name
        old = results.TrackingResult.load(Path(tmp) / 'old.yml')
        textio.write_yaml(Path(tmp) / 'old.yml', {**info, 'pose': {'t': ['x', 'y', 'z'], 'euler': ['rx', 'ry', 'rz']}})
        try:
            results.TrackingResult.load(Path(tmp) / 'old.yml')
            raise AssertionError("a representation that is not known was not noticed")
        except ValueError:
            pass
        det.save(Path(tmp) / 'det.h5')
        det2 = detection.Detections.load(Path(tmp) / 'det.h5')

    lines = [line for line in text.split('\n') if not line.startswith('#')]  # without the comment header
    header = lines[0].split('\t')
    assert header[:6] == ['fridx', 'time_frames', 'status', 'flags', 'n_cams', 'x'] and 'match' not in header
    assert lines[1].split('\t')[0] == '0' and len(lines) == 52 and lines[-1] == ''
    row = dict(zip(header, lines[1].split('\t')))
    assert len(row['x'].split('.')[1]) == 4 and len(row['rx'].split('.')[1]) == 5  # default decimal digits
    assert dict(zip(header, lines[8].split('\t')))['x'] == 'nan'  # failed frame

    for res, tol in ((loaded, 1e-4), (fine, 1e-7), (old, 1e-7)):
        assert 'rw' not in res.quality
        assert np.array_equal(res.fridx, result.fridx) and res.fridx[0] == 0
        assert np.array_equal(res.status, result.status) and np.array_equal(res.flags, result.flags)
        assert np.array_equal(res.n_cams, result.n_cams)
        assert np.all(np.isnan(res.R[7])) and np.all(np.isnan(res.t[7]))
        assert np.allclose(res.R, result.R, atol=tol, equal_nan=True)
        assert np.allclose(res.t, result.t, atol=tol, equal_nan=True)
        assert np.allclose(res.quality['rms'], result.quality['rms'], atol=0.006, equal_nan=True)
        assert np.array_equal(res.quality['n_obs'], result.quality['n_obs'], equal_nan=True)
        assert np.allclose(res.model.space_coords, MODEL)
        assert res.meta['videos'] == ['{storage}/cam1.ccv']
        assert list(res.candidates.fridx) == [20] and list(res.candidates.index) == [20]
        assert list(res.candidates.selected) == [0] and res.candidates.R.shape == (1, 2, 3, 3)
        assert np.allclose(res.candidates.t, cand_t[:, :2], atol=tol)
        assert np.allclose(res.candidates.R, cand_R[:, :2], atol=tol)
    assert loaded.match is None and np.array_equal(fine.match, result.match)
    assert np.allclose(det2.get(2, 17), det.get(2, 17))


def test_cropped_videos_use_the_sensor_offset():
    """Calibrations refer to the full sensor. Blobs of a cropped video need the crop offset to give the same pose."""
    rig, R, t, det = setup(seed=7)
    offset = np.array([8.0, 4.0])
    cropped = detection.Detections(det.n_frames)
    for i_cam in range(rig.n_cams):
        for fr in range(0, N_FRAMES, 4):
            blobs = det.get(i_cam, fr).copy()
            blobs[:, (detection.X, detection.Y)] -= offset  # pixel coordinates in the cropped video
            cropped.add(i_cam, [fr], blobs, [len(blobs)], [0])
    fridxs = np.arange(0, N_FRAMES, 4)
    framemap = timing.FrameMap.synchronized(det.n_frames)
    model = objectmodel.ObjectModel(MODEL)
    rig_offset = CameraRig(rig.camerasystem, np.tile(offset, (rig.n_cams, 1)))
    with_offset = track(cropped, rig_offset, model, framemap, fridxs)
    ok = with_offset.status == results.STATUS_OK
    assert ok.mean() > 0.95 and np.max(led_error(with_offset, R, t)[ok]) < 0.1
    assert np.allclose(rig_offset.project_pixels(MODEL) + offset, rig.project_pixels(MODEL))
    without = track(cropped, rig, model, framemap, fridxs)
    ok = without.status == results.STATUS_OK
    assert not np.any(ok) or np.nanmedian(led_error(without, R, t)[ok]) > 0.1  # ignoring the offset is not harmless
    assert detection.sensor_offset_from_meta({'sensor': {'offset': [8, 4]}}) == [8.0, 4.0]
    assert detection.sensor_offset_from_meta({'fps': 200}) == [0.0, 0.0]


def test_replacing_the_model_starts_from_the_old_poses():
    rig, R, t, det = setup(seed=8)
    framemap = timing.FrameMap.synchronized(det.n_frames)
    fridxs = np.arange(0, N_FRAMES, 2)
    old = track(det, rig, objectmodel.ObjectModel(MODEL), framemap, fridxs)
    # The same head stage, described in another coordinate system, LEDs in another order, one LED left out
    Rr = Rotation.from_euler('zyx', [40, 20, -70], degrees=True).as_matrix()
    perm = np.array([3, 0, 7, 5, 1, 6, 2])
    new_model = objectmodel.ObjectModel((MODEL @ Rr.T + [1.0, -2.0, 0.5])[perm])
    Rm, tm, n_common = tracker.model_transform(old.model, new_model)
    assert n_common == 7 and np.allclose(new_model.space_coords @ Rm.T + tm, MODEL[perm], atol=1e-9)
    init, _ = tracker.transfer_poses(old, new_model)
    new = track(det, rig, new_model, framemap, fridxs, init=init)
    ok = (old.status == results.STATUS_OK) & (new.status == results.STATUS_OK)
    assert ok.mean() > 0.95
    d = np.linalg.norm(new.led_positions() - old.led_positions()[:, perm], axis=-1).max(axis=1)
    assert np.max(d[ok]) < 0.1
    # A model of something else does not fit: no initialization
    other = objectmodel.ObjectModel(np.random.default_rng(0).uniform(-3, 3, (8, 3)))
    assert tracker.transfer_poses(old, other)[0] is None


def test_result_files_have_a_header_with_their_sources():
    import tempfile
    from pathlib import Path
    from bbo import header as bbo_header
    from multitrackpy import provenance
    rig, R, t, det = setup(seed=9)
    result = track(det, rig, objectmodel.ObjectModel(MODEL), fridxs=np.arange(20))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / 'calib.yml').write_text('calibration\n')
        (tmp / 'cam1.ccv').write_bytes(b'0123456789')
        result.header = provenance.make_header({'calibration': tmp / 'calib.yml'}, {'video0': tmp / 'cam1.ccv'})
        result.save(tmp / 'poses.csv', {'match': True})
        result.model.save(tmp / 'model.yml', result.header)
        lines = (tmp / 'poses.csv').read_text().split('\n')
        assert lines[0] == '# generator: multitrackpy' and lines[1] == f'# generator_version: {multitrackpy_version()}'
        n = len(result.header)
        assert all(line.startswith('# ') for line in lines[:n]) and lines[n].startswith('fridx\t')
        for name in ('poses.csv', 'poses.yml', 'poses_candidates.csv', 'model.yml'):
            head = provenance.read_header(tmp / name)
            assert head == {k: str(v) for k, v in result.header.items()}, name
            assert head['dep-size_video0'] == '10' and len(head['dep-hash_calibration']) == 64
            assert head['dep-file_calibration'].endswith('calib.yml')
            assert bbo_header.check_header(tmp / name)
        # Files load as before
        loaded = results.TrackingResult.load(tmp / 'poses.csv')
        assert loaded.header == provenance.read_header(tmp / 'poses.csv')
        assert np.array_equal(loaded.fridx, result.fridx) and np.array_equal(loaded.match, result.match)
        assert np.allclose(loaded.t, result.t, atol=1e-4, equal_nan=True)
        assert np.allclose(objectmodel.ObjectModel.load(tmp / 'model.yml').space_coords, MODEL)
        # A changed calibration, or another video, is noticed
        (tmp / 'calib.yml').write_text('another calibration\n')
        for name, restore in (('poses.csv', None), ('model.yml', 'calibration\n')):
            try:
                bbo_header.check_header(tmp / name)
                raise AssertionError("changed calibration was not noticed")
            except bbo_header.DependencyError:
                pass
        (tmp / 'calib.yml').write_text('calibration\n')
        # A file written by another version of multitrackpy gives a warning, not an error
        import warnings
        text = (tmp / 'model.yml').read_text()
        (tmp / 'model.yml').write_text(text.replace(f'# generator_version: {multitrackpy_version()}',
                                                    '# generator_version: 0.0.1'))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            assert bbo_header.check_header(tmp / 'model.yml')
        assert any(issubclass(w.category, bbo_header.GeneratorMismatchWarning) and '0.0.1' in str(w.message)
                   for w in caught)
        (tmp / 'cam1.ccv').write_bytes(b'01234')
        try:
            bbo_header.check_header(tmp / 'poses.csv')
            raise AssertionError("changed video was not noticed")
        except bbo_header.DependencyError:
            pass


def test_results_can_be_moved_together():
    """Model and poses name each other relative to their folder; files elsewhere keep their full path."""
    import shutil
    import tempfile
    from pathlib import Path
    import yaml
    from bbo import header as bbo_header
    from multitrackpy import pipeline, provenance
    from multitrackpy.paths import encode_path, decode_path, move_path
    rig, R, t, det = setup(seed=9)
    result = track(det, rig, objectmodel.ObjectModel(MODEL), fridxs=np.arange(20))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for folder in ('data', 'run', 'repo', 'elsewhere'):
            (tmp / folder).mkdir()
        calib, video, run, repo = tmp / 'data' / 'calib.yml', tmp / 'data' / 'cam1.ccv', tmp / 'run', tmp / 'repo'
        calib.write_text('calibration\n')
        video.write_bytes(b'0123456789')
        from multitrackpy import naming
        leds, poses = naming.object_file(run / 'a', 'leds'), naming.tracking_file(run / 'a')
        assert (leds.name, poses.name) == ('a_object_leds.yml', 'a_transformation_tracking_leds_to_camera_system.yml')
        assert naming.prefix_of(leds) == naming.prefix_of(poses.with_suffix('.csv')) == run / 'a'
        pipeline._save_model(result.model, leds, calib, sized={'video0': video})
        result.header = provenance.make_header({'calibration': calib, 'leds': leds}, {'video0': video},
                                               relative_to=run)
        result.meta['leds'] = encode_path(leds, run)
        result.save(poses)
        assert sorted(f.name for f in run.iterdir()) == [
            leds.name, poses.with_suffix('.csv').name, poses.name, poses.stem + '_candidates.csv']
        head = provenance.read_header(poses)
        assert head['dep-file_leds'] == './a_object_leds.yml' and head['header_version'] == '0.2'
        assert head['dep-file_calibration'] == encode_path(calib) and not head['dep-file_calibration'].startswith('.')
        assert encode_path(leds, run) == './a_object_leds.yml'
        assert decode_path('./a_object_leds.yml', repo) == repo / leds.name
        assert move_path('./a_object_leds.yml', run, repo) == encode_path(leds)
        assert move_path('{storage}/cam1.ccv', run, repo) == '{storage}/cam1.ccv'
        # The poses are a transformation per frame; the LEDs are not repeated in them
        info = yaml.safe_load(poses.read_text())
        assert (info['format'], info['from'], info['to'], info['time']) == (
            'behaviortracking-transformation', 'tracking_leds', 'camera_system', 'dynamic')
        assert 'model' not in info and info['meta']['leds'] == './a_object_leds.yml'

        # Moved together: still valid, also recursively, and from any working directory
        for file in sorted(run.iterdir()):
            shutil.move(file, repo / file.name)
        leds, poses = repo / leds.name, repo / poses.name
        for file in sorted(repo.iterdir()):
            assert bbo_header.check_header(file, recursive=True), file
        assert provenance.find(poses, './a_object_leds.yml') == leds
        loaded = results.TrackingResult.load(poses)
        assert loaded.meta['leds'] == './a_object_leds.yml' and np.allclose(loaded.model.space_coords, MODEL)
        assert np.array_equal(results.TrackingResult.load(poses.with_suffix('.csv')).fridx, loaded.fridx)

        # LEDs moved away from the poses: missing, which is told apart from changed
        shutil.move(leds, tmp / 'elsewhere' / leds.name)
        try:
            bbo_header.check_header(poses)
            raise AssertionError("missing model was not noticed")
        except bbo_header.MissingDependencyError:
            pass
        try:
            results.TrackingResult.load(poses)
            raise AssertionError("poses were loaded without their LEDs")
        except FileNotFoundError:
            pass
        shutil.move(tmp / 'elsewhere' / leds.name, leds)

        # A moved calibration is found next to the result if it is the same file, but not if it is another one
        shutil.move(calib, repo / 'calib.yml')
        assert bbo_header.check_header(poses)
        assert provenance.find(poses, head['dep-file_calibration'],
                               head['dep-hash_calibration']) == repo / 'calib.yml'
        for kwargs, text in (({'search_next_to_file': False}, 'calibration\n'), ({}, 'another calibration\n')):
            (repo / 'calib.yml').write_text(text)
            try:
                bbo_header.check_header(poses, **kwargs)
                raise AssertionError("missing calibration was not noticed")
            except bbo_header.MissingDependencyError:
                pass
        # Videos have no hash: they are not searched
        (repo / 'calib.yml').write_text('calibration\n')
        shutil.move(video, repo / 'cam1.ccv')
        try:
            bbo_header.check_header(poses)
            raise AssertionError("missing video was not noticed")
        except bbo_header.MissingDependencyError as e:
            assert 'video0' in e.msg


def multitrackpy_version():
    import multitrackpy
    return multitrackpy.__version__


if __name__ == '__main__':
    for name, fun in list(globals().items()):
        if name.startswith('test_'):
            fun()
            print(f"{name}: ok")
