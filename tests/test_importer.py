"""Tests of the command line with --importer: what to track comes from a dataset file of the framework behaviortracking.

Run with pytest, or directly: python tests/test_importer.py
"""
import contextlib
import io
import tempfile
from pathlib import Path

import yaml

from multitrackpy import naming
from multitrackpy.__main__ import make_parser, parse

try:
    from multitrackpy.importer import behaviortracking as importer
except ImportError as e:
    importer, missing = None, e

DATASET = '''format: behaviortracking-dataset
version: 1
type: session
name: s1
camera_groups:
    ohcams:
        calibration_path: calib.yml
        offset_ms: 100
        videos:
            cam1: {video_path: cam1.ccv, %s}
            cam2: {video_path: cam2.ccv, %s}
        results:
            tracking:
                program: multitrackpy
                prefix_path: results/s1
                %s
'''
TIMED = ('times_path: times/cam1.csv', 'times_path: times/cam2.csv, offset_ms: 5')


def error(fun, *args):
    """The message of the ValueError that a call has to raise, or of the error that the command line ends with."""
    output = io.StringIO()
    try:
        with contextlib.redirect_stderr(output):
            fun(*args)
    except ValueError as e:
        return str(e)
    except SystemExit:
        return output.getvalue()
    raise AssertionError(f"no error: {args}")


def test_arguments():
    parser, _ = make_parser()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def arguments(*parts, entry=None, program='multitrackpy'):
            (tmp / 'a.yml').write_text((DATASET % parts).replace('program: multitrackpy', f'program: {program}'))
            return importer.arguments(tmp / 'a.yml', entry, parser)

        start = [str(tmp / name) for name in ('calib.yml', 'cam1.ccv', 'cam2.ccv')] + ['--out', str(tmp / 'results/s1')]
        # Synchronized cameras: offsets in whole frames, however they are written
        assert arguments('fps: 200', 'fps: 200', '') == start
        assert arguments('fps: 200, offset_frames: 5', 'fps: 200, offset_ms: -10', '') == start + ['--frame_offsets', '5', '-2']
        assert arguments('offset_frames: 1', 'fps: 200', 'animal: M1', entry='ohcams/tracking') == start + [
            '--frame_offsets', '1', '0', '--animal', 'M1']
        # Files with times: the offsets of the videos are added to them, the one of the group is not
        files = ['--time_files', str(tmp / 'times/cam1.csv'), str(tmp / 'times/cam2.csv')]
        assert arguments(*TIMED, '', entry='tracking') == start + files + ['--time_offsets_us', '0', '5000']
        assert arguments('times_s_path: times/cam1.csv', 'times_s_path: times/cam2.csv', '') == start + files + ['--time_unit', 's']
        # Options are further arguments
        options = ('options: {frames: [0, 100], method: legacy, model_path: leds.yml, detections_dir_path: "/big", pose_gate: 2.5, '
                   'no_interpolation: true, progress: false, legacy_matlab: false, legacy_reverse: 1, out_match: true}')
        assert arguments('fps: 200', 'fps: 200', options) == start + [
            '--frames', '0', '100', '--method', 'legacy', '--model', str(tmp / 'leds.yml'), '--detections_dir', '/big', '--pose_gate',
            '2.5', '--no_interpolation', '--legacy_matlab', '0', '--legacy_reverse', '1', '--out_match']

        for parts, part in (
                (('fps: 200, offset_ms: 2', 'fps: 200', ''), 'the offset of ohcams/cam1 is 0.4 frames'),
                (('offset_ms: 5', 'fps: 200', ''), 'ohcams/cam1 has an offset in ms, but no times and no fps'),
                ((TIMED[0], 'fps: 200', ''), 'some videos have times and some do not'),
                (('times_ms: [0, 5]', 'times_ms: [0, 5]', ''), 'have to be in files (times_path)'),
                (('times_s_path: a.txt', 'times_ms_path: a.txt', ''), 'names different units for the files with times (ms, s)'),
                (('fps: 200, pipeline: scale=scale=0.5', 'fps: 200', ''), 'ohcams/cam1 has a pipeline'),
                (('fps: 200', 'fps: 200', 'options: {pose_gates: 2}'), 'the option pose_gates is unknown. Options are '),
                (('fps: 200', 'fps: 200', 'options: {out: x}'), 'the option out comes from the dataset itself'),
                (('fps: 200', 'fps: 200', 'options: {model: a.yml, model_path: b.yml}'), 'the option model_path is there twice')):
            message = error(arguments, *parts)
            assert part in message and str(tmp / 'a.yml') + ', ohcams/tracking' in message, message
        for program, entry, part in (
                ('multitrackpy', 'other', 'other is no entry of results of a camera group. There are ohcams/tracking'),
                ('deeplabcut', None, 'None names multitrackpy as program'),
                ('deeplabcut', 'tracking', 'ohcams/tracking is made by deeplabcut')):
            message = error(lambda: arguments('fps: 200', 'fps: 200', '', entry=entry, program=program))
            assert part in message, message
        arguments('fps: 200', 'fps: 200', '')
        assert importer.result_file(tmp / 'a.yml', 'tracking') == naming.tracking_file(tmp / 'results/s1')


def test_existing_result():
    """An entry that has a result is not tracked again, and it is said whether the result fits to the dataset."""
    parser, _ = make_parser()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / 'calib.yml').write_text('a calibration')
        (tmp / 'results').mkdir()
        (tmp / 'a.yml').write_text(DATASET % (*TIMED, ''))
        meta = {'calibration_sha256': 'd5a5b3a1ae87f4d8c0b7a5ac27fd1b52ae1d5a8dd7ad55e37e2c5e4a1b1b9c5f', 'videos': ['../cam1.ccv', '../cam2.ccv'],
                'time_files': [str(tmp / 'times/cam1.csv'), str(tmp / 'times/cam2.csv')], 'time_unit': None,
                'time_offsets_us': [0, 5000], 'frame_offsets': None}
        result = naming.tracking_file(tmp / 'results/s1')

        def message(**changes):
            import hashlib
            stored = {**meta, 'calibration_sha256': hashlib.sha256(b'a calibration').hexdigest(),
                      'videos': [str(tmp / 'cam1.ccv'), str(tmp / 'cam2.ccv')], **changes}
            result.write_text(yaml.safe_dump({'format': 'behaviortracking-transformation', 'meta': stored}))
            found = error(importer.arguments, tmp / 'a.yml', None, parser)
            assert f'ohcams/tracking has a result already: {result}' in found and 'remove its files or give the entry another' in found
            return found

        assert 'It was made from the calibration, videos, times and offsets that the dataset names.' in message()
        assert 'something else than the dataset says now: the calibration differ' in message(calibration_sha256='0')
        assert 'the videos, the time offsets differ' in message(videos=[str(tmp / 'cam1.ccv')], time_offsets_us=None)
        assert 'the files with times, the unit of the times, the time offsets, the frame offsets differ' in message(
            time_files=None, time_unit='s', time_offsets_us=None, frame_offsets=[1, 0])
        result.write_text('not: [a result')
        assert 'It cannot be compared' in error(importer.arguments, tmp / 'a.yml', None, parser)


def test_command_line():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / 'a.yml').write_text(DATASET % ('fps: 200, offset_frames: 3', 'fps: 200', 'options: {frames: [0, 100], pose_gate: 2.5}'))
        args, groups = parse(['--importer', 'behaviortracking', str(tmp / 'a.yml')])
        assert (args.calibration, args.videos, args.out) == (
            str(tmp / 'calib.yml'), [str(tmp / 'cam1.ccv'), str(tmp / 'cam2.ccv')], str(tmp / 'results/s1'))
        assert (args.frame_offsets, args.frames, args.n_cpu, args.time_files) == ([3, 0], [0, 100], 4, None)
        assert groups['pose_opts'].given(args) == {'gate': 2.5} and groups['detection_opts'].given(args) is None
        # What is given in addition wins against the options of the dataset
        args, groups = parse(['--importer', 'behaviortracking', str(tmp / 'a.yml'), 'tracking', '--frames', '5', '10', '--n_cpu', '2',
                              '--pose_gate', '4', '--det_peak_thres', '60', '--verbose'])
        assert (args.frames, args.n_cpu, args.verbose, args.frame_offsets) == ([5, 10], 2, True, [3, 0])
        assert groups['pose_opts'].given(args) == {'gate': 4.0} and groups['detection_opts'].given(args) == {'peak_thres': 60}

        for argv, part in ((['--importer', 'behaviortracking', str(tmp / 'a.yml'), '--out', 'x'], '--out cannot be given with --importer'),
                           (['--importer', 'behaviortracking', str(tmp / 'a.yml'), '--frame_offsets', '1', '2'], '--frame_offsets cannot'),
                           (['--importer', 'behaviortracking', str(tmp / 'a.yml'), 'a', 'b'], 'at most one more argument'),
                           (['--importer', 'behaviortracking', str(tmp / 'a.yml'), 'other'], 'other is no entry of results'),
                           (['--importer', 'none', str(tmp / 'a.yml')], 'The importer none cannot be used'),
                           (['calib.yml', 'cam1.ccv'], 'the following arguments are required: videos, --out'),
                           (['calib.yml', '--out', 'x'], 'the following arguments are required: videos, --out')):
            message = error(parse, argv)
            assert part in message, message
        # Without it, all is as before
        args, _ = parse(['calib.yml', 'cam1.ccv', 'cam2.ccv', '--out', 'x', '--frame_offsets', '1', '0'])
        assert (args.calibration, args.videos, args.out, args.frame_offsets) == ('calib.yml', ['cam1.ccv', 'cam2.ccv'], 'x', [1, 0])


if __name__ == '__main__':
    for name, fun in list(globals().items()):
        if name.startswith('test_'):
            if importer is None:
                print(f"{name}: skipped ({missing})")
                continue
            fun()
            print(f"{name}: ok")
