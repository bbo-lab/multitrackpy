"""Tests of corrections by hand, on synthetic data: pose from marked LEDs, the file, applying, tracking again.

Run with pytest, or directly: python tests/test_corrections.py
"""
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
from test_gui import write_result  # noqa: E402
from test_synthetic import MODEL, led_error, make_poses, setup, track  # noqa: E402

from multitrackpy import corrections as corr, detection, naming, objectmodel, pipeline, results, timing  # noqa: E402

NAMES = objectmodel.ObjectModel(MODEL).led_names


def marks_of(rig, R, t, views, rng=None):
    """Marks {(camera, LED name): (x, y)} of views [(camera, LED index)], with clicks about as exact as by hand."""
    xy = rig.project_pixels(MODEL @ R.T + t)
    noise = np.zeros((len(views), 2)) if rng is None else rng.normal(scale=0.5, size=(len(views), 2))
    return {(cam, NAMES[led]): tuple(xy[cam, led] + n) for (cam, led), n in zip(views, noise)}


def displacement(R1, t1, R2, t2):
    return np.linalg.norm((MODEL @ R1.T + t1) - (MODEL @ R2.T + t2), axis=1).max()


def raises(fun, *args, text='', **kwargs):
    try:
        fun(*args, **kwargs)
    except ValueError as e:
        assert text in str(e), e
        return
    raise AssertionError(f"no error ({text})")


def test_pose_from_marked_leds():
    rig, R, t, det = setup(seed=11)
    model = objectmodel.ObjectModel(MODEL)
    rng = np.random.default_rng(0)
    few = [(0, 0), (0, 3), (1, 3), (1, 5), (2, 5), (2, 0)]  # three LEDs, each in two cameras
    for i in range(0, 400, 40):
        # Exact, without any starting point, also if no LED was marked in more than one camera
        for views in (few, [(0, 0), (0, 2), (1, 4), (1, 5), (2, 1), (3, 7)]):
            Rm, tm, error = corr.pose_from_marks(rig, model, marks_of(rig, R[i], t[i], views))
            assert displacement(Rm, tm, R[i], t[i]) < 1e-3 and error.max() < 0.01, (i, views)
        # With the inaccuracy of clicks, and starting from a wrong pose
        start = [(R[i] @ Rotation.from_euler('z', 150, degrees=True).as_matrix(), t[i])]
        Rm, tm, error = corr.pose_from_marks(rig, model, marks_of(rig, R[i], t[i], few, rng), start)
        assert displacement(Rm, tm, R[i], t[i]) < 0.3 and error.max() < 3
    # What does not suffice is said, not guessed
    for views, text in (([(0, 0), (1, 0), (2, 0), (3, 0)], 'at least'), ([(0, 0), (0, 1), (0, 2), (0, 3)], 'cameras'),
                        ([(0, 5), (1, 5), (0, 6), (1, 6), (0, 7), (1, 7)], 'on a line')):
        marks = marks_of(rig, R[0], t[0], views)
        assert text in corr.marks_problem(marks, model)
        raises(corr.pose_from_marks, rig, model, marks, text=text)
    raises(corr.pose_from_marks, rig, model, {(0, 'nothing'): (1.0, 2.0)}, text='no LED nothing')


def test_unmarked_leds_are_matched_to_blobs():
    rig, R, t, det = setup(seed=12)
    result = track(det, rig, objectmodel.ObjectModel(MODEL), fridxs=np.arange(60))
    source = corr.FrameBlobs(det, rig, timing.FrameMap.synchronized(det.n_frames))
    solver = corr.solver_of(result, rig)
    few = [(0, 0), (0, 3), (1, 3), (1, 5), (2, 5), (2, 0)]
    marks = marks_of(rig, R[30], t[30], few, np.random.default_rng(1))
    cand = corr.solve(corr.Correction(corr.LED, marks), solver, result.model, source.observations(30))
    assert cand.n_obs > 15 and displacement(cand.R, cand.t, R[30], t[30]) < 0.1  # more exact than the clicks
    alone = corr.solve(corr.Correction(corr.LED, marks), solver, result.model)
    assert np.isnan(alone.score) and 0 < alone.rms < 3  # without detections: from the marks
    # Marks at the centres of blobs, also of blobs that several LEDs share: as exact as tracking, in every frame
    n_shared = 0
    for i in np.flatnonzero(result.status == results.STATUS_OK):
        xy = rig.project_pixels(result.led_positions()[i])
        views = [(cam, led) for cam in range(3) for led in (0, 3, 5) if result.match[i, cam, led]]
        blobs = [source.detections.get(cam, i)[:, :2] for cam in range(3)]
        marks = {(cam, NAMES[led]): tuple(blobs[cam][np.linalg.norm(blobs[cam] - xy[cam, led], axis=1).argmin()])
                 for cam, led in views}
        if corr.marks_problem(marks, result.model) is None:
            n_shared += np.count_nonzero([result.match[i, cam, led] == 2 for cam, led in views])
            cand = corr.solve(corr.Correction(corr.LED, marks), solver, result.model, source.observations(i))
            assert displacement(cand.R, cand.t, R[i], t[i]) < 0.1, i
    assert n_shared > 10
    # The marks count: blobs of another pose nearby do not pull the pose away from them
    shifted = t[30] + [0.35, 0, 0]
    marks = marks_of(rig, R[30], shifted, few)
    cand = corr.solve(corr.Correction(corr.LED, marks), solver, result.model, source.observations(30))
    assert displacement(cand.R, cand.t, R[30], shifted) < 1e-2
    # Blobs of single frames are the same as those of the source that undistorts everything first
    from multitrackpy.observations import ObservationSource
    both = [s.observations(30) for s in (source, ObservationSource(det, rig, source.framemap))]
    assert np.allclose(both[0].uv, both[1].uv, equal_nan=True) and np.allclose(both[0].rad, both[1].rad)
    assert source.camera_frame(0, 10 ** 6) is None and source.camera_frame(0, -1) is None


def test_corrections_file():
    R, t = make_poses(10, np.random.default_rng(0))
    made = {20: corr.Correction(corr.REJECT), 5: corr.Correction(corr.POSE, R=R[3], t=t[3]),
            9: corr.Correction(corr.LED, {(1, 'b'): (3.25, 4.5), (0, 'a'): (1.0, 2.0)})}
    with tempfile.TemporaryDirectory() as tmp:
        file = corr.corrections_file(Path(tmp) / 'x')
        assert file.name == 'x_corrections.csv' and corr.load(file) == {}
        corr.save(file, made)
        read = corr.load(file)
        assert list(read) == [5, 9, 20] and [c.action for c in read.values()] == [corr.POSE, corr.LED, corr.REJECT]
        assert read[9].marks == made[9].marks and displacement(read[5].R, read[5].t, R[3], t[3]) < 1e-4
        # Files written before there were quaternions hold a rotation vector, here 90 degrees around z
        names = ['fridx', 'action', 'camera', 'led', 'x', 'y'] + [f'pose_{k}' for k in ('x', 'y', 'z', 'rx', 'ry', 'rz')]
        file.write_text('\t'.join(names) + '\n4\tpose\t-1\t-\tnan\tnan\t1\t2\t3\t0\t0\t1.5707963\n')
        old = corr.load(file)[4]
        assert np.allclose(old.R, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-6) and np.allclose(old.t, [1, 2, 3])
        corr.save(file, {})
        assert corr.load(file) == {}
        file.write_text(file.read_text() + '1\tother\t-1\t-' + '\tnan' * 9 + '\n')
        raises(corr.load, file, text='unknown action')


def test_applying_and_taking_back():
    rig, R, t, det = setup(seed=13)
    result = track(det, rig, objectmodel.ObjectModel(MODEL), fridxs=np.arange(10, 110))
    source, solver = corr.FrameBlobs(det, rig, timing.FrameMap.synchronized(det.n_frames)), corr.solver_of(result, rig)
    i = 40  # frame 50: a wrong pose, offered as candidate next to the right one
    right, wrong = (result.R[i].copy(), result.t[i].copy()), (result.R[i] @ np.diag([-1.0, -1, 1]), result.t[i] + 2)
    result.candidates = results.PoseCandidates(
        index=np.array([i]), fridx=np.array([50]), R=np.array([[wrong[0], right[0]]]),
        t=np.array([[wrong[1], right[1]]]), score=np.array([[30.0, 29.0]]), selected=np.array([0]))
    result.R[i], result.t[i] = wrong
    corr.update_jumps(result, [i])
    assert result.flags[i] & results.FLAG_JUMP and not result.flags[i - 1] & results.FLAG_JUMP
    corr.apply_frame(result, 50, corr.Correction(corr.POSE, R=right[0], t=right[1]), solver, source)
    assert result.status[i] == results.STATUS_MANUAL and not result.flags[i] & results.FLAG_JUMP
    assert result.candidates.selected[0] == 1 and displacement(result.R[i], result.t[i], R[50], t[50]) < 0.1
    # One that cannot be applied changes nothing
    before = result.t.copy()
    failed = corr.apply(result, {50: corr.Correction(corr.POSE, R=wrong[0], t=wrong[1]), 500: corr.Correction(corr.REJECT),
                                 51: corr.Correction(corr.LED, {(0, NAMES[0]): (1.0, 1.0)})}, solver, source)
    assert sorted(failed) == [50, 51, 500] and np.array_equal(before, result.t, equal_nan=True)
    corr.apply_frame(result, 50, corr.Correction(corr.REJECT), solver, source)
    assert result.status[i] == results.STATUS_FAILED and np.isnan(result.t[i, 0]) and result.candidates.selected[0] == -1
    assert np.isnan(result.quality['rms'][i]) and not np.any(result.match[i])
    corr.track_again(result, 50, solver, source)
    assert result.status[i] == results.STATUS_OK and displacement(result.R[i], result.t[i], R[50], t[50]) < 0.1


def test_tracking_around_a_correction():
    rig, R, t, det = setup(seed=14)
    result = track(det, rig, objectmodel.ObjectModel(MODEL), fridxs=np.arange(150))
    source, solver = corr.FrameBlobs(det, rig, timing.FrameMap.synchronized(det.n_frames)), corr.solver_of(result, rig)
    original = result.t.copy()
    result.t[60:81] += 3.0  # a stretch with wrong poses, one frame of it without any
    result.R[70], result.t[70], result.status[70] = np.nan, np.nan, results.STATUS_FAILED
    raises(corr.track_around, result, 70, solver, source, text='no pose')
    few = [(0, 0), (0, 3), (1, 3), (1, 5), (2, 5), (2, 0)]
    corr.apply_frame(result, 70, corr.Correction(corr.LED, marks_of(rig, R[70], t[70], few)), solver, source)
    wrong = result.t.copy()
    changes = corr.track_around(result, 70, solver, source)
    assert np.array_equal(result.t, wrong, equal_nan=True)  # a proposal only
    trackable = [i for i in range(60, 81) if i != 70 and np.isfinite(original[i, 0])]
    assert set(trackable) <= set(changes) and len(set(changes) - set(range(60, 81))) <= 3
    assert sorted(corr.track_around(result, 70, solver, source, max_frames=3)) == [67, 68, 69, 71, 72, 73]
    assert max(corr.track_around(result, 70, solver, source, keep=[70, 74])) == 73
    assert corr.track_around(result, 70, solver, source, cancelled=lambda: True) == {}
    corr.set_poses(result, changes)
    ok = np.isfinite(result.t[:, 0])
    assert led_error(result, R, t)[ok].max() < 0.1 and not np.any(result.flags[55:86] & results.FLAG_JUMP)
    assert result.status[65] == results.STATUS_RESOLVED and result.status[70] == results.STATUS_MANUAL


def test_corrections_survive_tracking_again():
    from bbo import header as bbo_header
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        main, rig, true = write_result(tmp, objects=False)
        R7, t7 = make_poses(400, np.random.default_rng(3))
        R7, t7 = R7[7], t7[7]
        few = [(0, 0), (0, 3), (1, 3), (1, 5), (2, 5), (2, 0)]
        result = results.TrackingResult.load(main)
        assert result.status[7] == results.STATUS_FAILED
        made = {7: corr.Correction(corr.LED, marks_of(rig, R7, t7, few)), 30: corr.Correction(corr.REJECT),
                50: corr.Correction(corr.POSE, R=true.R[50], t=true.t[50])}
        raises_missing(pipeline.apply_corrections, main)
        file = corr.save_next_to(tmp / 'a', made, result)

        def check(result, status=(4, 0, 4), prefix='a'):
            loaded = results.TrackingResult.load(naming.tracking_file(tmp / prefix))
            for r in (result, loaded):
                assert r.status[[7, 30, 50]].tolist() == list(status)
            assert loaded.header['dep-file_corrections'] == f'./{prefix}_corrections.csv'
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', bbo_header.GeneratorMismatchWarning)
                assert bbo_header.check_header(naming.tracking_file(tmp / prefix), recursive=True)
            return loaded

        check(pipeline.apply_corrections(main, track_around=20, progress=False))
        # Another description of the same LEDs: other axes, another order (so each name is another LED), one missing
        perm = np.array([3, 0, 7, 5, 1, 6, 2])
        turn = Rotation.from_euler('zyx', [40, 20, -70], degrees=True).as_matrix()
        new_model = objectmodel.ObjectModel((MODEL @ turn.T + [1.0, -2.0, 0.5])[perm], unit='cm')
        for kwargs in ({}, {'use_old_poses': False}):
            result = check(pipeline.replace_model(main, new_model, out=tmp / f'b{len(kwargs)}', progress=False, **kwargs),
                           prefix=f'b{len(kwargs)}')
            leds = result.led_positions()
            assert np.abs(leds[7] - (MODEL @ R7.T + t7)[perm]).max() < 0.1
            assert np.abs(leds[50] - true.led_positions()[50][perm]).max() < 0.1
        renamed = corr.load(tmp / 'b0_corrections.csv')[7].marks
        assert renamed[(0, new_model.led_names[1])] == corr.load(file)[7].marks[(0, NAMES[0])]
        # Corrections of another result are not overwritten, and LEDs of something else are refused before tracking
        text = main.with_suffix('.csv').read_text()
        raises(pipeline.replace_model, main, new_model, out=tmp / 'b0', progress=False, text='exists already')
        other = objectmodel.ObjectModel(np.random.default_rng(0).uniform(-3, 3, (8, 3)))
        raises(pipeline.replace_model, main, other, progress=False, text='cannot be used')
        assert main.with_suffix('.csv').read_text() == text
        # A correction that was taken out of the file: the frame is tracked again
        del made[50]
        corr.save_next_to(tmp / 'a', made, result)
        check(pipeline.apply_corrections(main, progress=False), status=(4, 0, 1))
        # Without detections the marks still give a pose
        made = {7: made[7]}
        result = results.TrackingResult.load(main)
        assert corr.apply(result, made, corr.solver_of(result, rig)) == {} and np.isnan(result.quality['score'][7])


def test_applying_without_detections():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        main, rig, true = write_result(tmp, objects=False)
        R, t = make_poses(400, np.random.default_rng(3))
        few = [(0, 0), (0, 3), (1, 3), (1, 5), (2, 5), (2, 0)]
        rng = np.random.default_rng(1)
        made = {7: corr.Correction(corr.LED, marks_of(rig, R[7], t[7], few, rng)),
                50: corr.Correction(corr.POSE, R=true.R[50], t=true.t[50])}
        corr.save_next_to(tmp / 'a', made, results.TrackingResult.load(main))
        pipeline.apply_corrections(main, progress=False)
        first = results.TrackingResult.load(main)
        (tmp / 'a_detections.h5').unlink()
        # What is applied already stays as exact as it is; what is new is solved from the marks, or rejected
        made[20] = corr.Correction(corr.LED, marks_of(rig, R[20], t[20], few, rng))
        made[30] = corr.Correction(corr.REJECT)
        corr.save_next_to(tmp / 'a', made, first)
        pipeline.apply_corrections(main, progress=False)
        result = results.TrackingResult.load(main)
        for fridx in (7, 50):
            assert np.array_equal(result.t[fridx], first.t[fridx]) and np.isfinite(result.quality['score'][fridx])
        assert result.status[[7, 20, 30, 50]].tolist() == [4, 4, 0, 4] and np.isnan(result.quality['score'][20])
        assert displacement(result.R[20], result.t[20], R[20], t[20]) < 0.3
        # Marks that were changed count
        made[7] = corr.Correction(corr.LED, marks_of(rig, R[7], t[7] + [1.0, 0, 0], few))
        corr.save_next_to(tmp / 'a', made, result)
        result = pipeline.apply_corrections(main, progress=False)
        assert displacement(result.R[7], result.t[7], R[7], t[7] + [1.0, 0, 0]) < 0.01
        # What needs tracking is refused, and nothing is written
        text = main.with_suffix('.csv').read_text()
        raises(pipeline.apply_corrections, main, track_around=5, progress=False, text='needs the detections')
        del made[50]
        corr.save_next_to(tmp / 'a', made, result)
        raises(pipeline.apply_corrections, main, progress=False, text='Frames 50 were set by hand')
        raises_missing(lambda: pipeline.apply_corrections(main, detections=tmp / 'b.h5', progress=False))
        assert main.with_suffix('.csv').read_text() == text


def raises_missing(fun, *args):
    try:
        fun(*args)
        raise AssertionError("no error for a missing file")
    except FileNotFoundError:
        pass


def test_frame_times_are_recorded():
    """A complete run with time files: they are in the headers, changes are noticed, and they are found where they were
    moved to."""
    import shutil
    from bbo import header as bbo_header
    from dataclasses import fields
    from multitrackpy import provenance, textio
    from multitrackpy.session import Session
    from multitrackpy.sources import Sources

    def vars_of(result):
        return {f.name: getattr(result, f.name) for f in fields(result)}

    class FakeReader:  # the detections are there already, no frame is read
        def __init__(self, video):
            pass

        def __len__(self):
            return 400

        def get_meta_data(self):
            return {'sensor': {'offset': [0, 0]}, 'fps': 200}

        def close(self):
            pass

    kept, detection.open_reader = detection.open_reader, FakeReader
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_result(tmp, n_frames=20, objects=False)
            shutil.copy(tmp / 'a_detections.h5', tmp / 'b_detections.h5')
            (tmp / 'times').mkdir()
            base = np.arange(400) * 0.005
            videos, time_files = [], []
            for i in range(4):
                videos.append(tmp / f'cam{i + 1}.ccv')
                videos[i].write_bytes(b'x')
                time_files.append(tmp / 'times' / f'cam{i + 1}.txt')
                time_files[i].write_text('\n'.join(f'{v:.6f}' for v in base + 0.001 * i))
            base_file = tmp / 'times' / 'base.txt'
            base_file.write_text('\n'.join(f'{v:.6f}' for v in base[10:50]))

            def run(name, **kwargs):
                return pipeline.run(tmp / 'calibration.yml', videos, tmp / name, progress=False,
                                    model=objectmodel.ObjectModel(MODEL, unit='cm'), **kwargs)

            names = {f'time{i}': f for i, f in enumerate(time_files)}
            for prefix, kwargs, expected in (('b', {'time_base_file': base_file}, {**names, 'time_base': base_file}),
                                             ('c', {}, names)):
                shutil.copy(tmp / 'a_detections.h5', tmp / f'{prefix}_detections.h5')
                for wrong in ({}, {'time_unit': 's', 'frame_offsets': [0] * 4}, {'time_unit': 's', 'time_offsets_us': [0]}):
                    try:
                        run(prefix, time_files=time_files, **wrong)
                        raise AssertionError(wrong)
                    except ValueError:
                        pass
                result = run(prefix, time_files=time_files, time_unit='s', time_offsets_us=[0, -1000, -2000, 1000],
                             animal='M1', **kwargs)
                assert len(result.fridx) == (40 if kwargs else 400)
                # Files 2 and 3 are late by what the offsets take away, file 4 by 3 ms, and by 1 ms more through its offset
                frac = Sources(result, naming.tracking_file(tmp / prefix), strict=True).framemap.frac[5]
                assert np.allclose(frac, [0, 0, 0, 0.2]), frac
                # Tracked again with other LEDs, into another folder: the entries come along
                main = naming.tracking_file(tmp / prefix)
                new = tmp / f'again_{prefix}' / prefix
                pipeline.replace_model(main, objectmodel.ObjectModel(MODEL[:-1], unit='cm'), out=new, progress=False)
                for p in (tmp / prefix, new):
                    for file in (naming.tracking_file(p), naming.tracking_file(p).with_suffix('.csv'),
                                 naming.object_file(p, 'leds')):
                        head = provenance.read_header(file)
                        assert {k for k in head if 'time' in k} == {
                            f'dep-{what}_{name}' for name in expected for what in ('file', 'hash')}, file
                        assert all(head[f'dep-hash_{n}'] == bbo_header.calculate_sha256(str(f)) for n, f in expected.items())
                        assert bbo_header.check_header(file)
                    for file in (naming.tracking_file(p), naming.object_file(p, 'leds')):
                        assert textio.read_yaml(file)['animal'] == 'M1'
                    again = results.TrackingResult.load(naming.tracking_file(p))
                    start = 50000 if kwargs else 0
                    assert again.time_unit == 'us' and list(again.times[:2]) == [start, start + 5000]
                    tab = textio.read_table(naming.tracking_file(p).with_suffix('.csv'))
                    assert 'time_us' in tab and 'time' not in tab
            # Without time files, there are no entries
            shutil.copy(tmp / 'a_detections.h5', tmp / 'd_detections.h5')
            run('d', frames=(0, 10))
            assert not any('time' in k for k in provenance.read_header(naming.tracking_file(tmp / 'd')))

            # but the times are there. Results of versions that did not write them get the same ones
            main = naming.tracking_file(tmp / 'e')
            shutil.copy(tmp / 'a_detections.h5', tmp / 'e_detections.h5')
            run('e', frame_offsets=[5, 0, 0, 0], frames=(0, 10))
            result = results.TrackingResult.load(main)
            assert list(result.times) == list(range(10)) and result.fridx[0] == 0
            assert list(results.TrackingResult(**{**vars_of(result), 'times': None}).times) == list(result.times)
            assert list(Sources(result, main).framemap.frame0[0]) == [-1, 0, 0, 0]
            # Version 4.1.0 wrote them without unit, counted from the first frame of camera 1
            table = main.with_suffix('.csv')
            lines = table.read_text().splitlines()
            i_head = next(i for i, line in enumerate(lines) if line.startswith('fridx'))
            rows = [line.split('\t') for line in lines[i_head + 1:]]
            table.write_text('\n'.join(lines[:i_head] + [lines[i_head].replace('time_frames', 'time')] + [
                '\t'.join([row[0], str(int(row[1]) - 5)] + row[2:]) for row in rows]) + '\n')
            before = results.TrackingResult.load(main)
            assert before.time_unit == 'frames' and list(before.times) == list(result.times)
            assert list(Sources(before, main).framemap.frame0[0]) == [-1, 0, 0, 0]

            main = naming.tracking_file(tmp / 'b')
            result = results.TrackingResult.load(main)
            expected = Sources(result, main, strict=True).framemap.frac
            # Moved next to the result: found, if it is the same file
            text = base_file.read_text()
            base_file.unlink()
            (tmp / 'base.txt').write_text(text)
            assert bbo_header.check_header(main)
            assert np.array_equal(Sources(result, main, strict=True).framemap.frac, expected)
            (tmp / 'base.txt').write_text(text + '\n9')
            sources = Sources(result, main)
            fm = sources.framemap  # no camera frames are shown instead of wrong ones, with the times of the result
            assert not fm.has_videos() and np.allclose(fm.times, result.times) and sources.missing == [base_file]
            session = Session(main)
            assert session.camera_frame(3, 0) == -1 and session.correcting.source is None
            assert session.time_text(3) == '0.0650' and session.fridx_at(0.0661) == 3
            assert any('Frame times not usable' in note for note in session.notes)
            base_file.write_text(text + '\n9')
            try:
                bbo_header.check_header(main)
                raise AssertionError("changed times were not noticed")
            except bbo_header.DependencyError as e:
                assert not isinstance(e, bbo_header.MissingDependencyError)
    finally:
        detection.open_reader = kept


if __name__ == '__main__':
    for name, fun in list(globals().items()):
        if name.startswith('test_'):
            fun()
            print(f"{name}: ok")
