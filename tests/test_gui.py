"""Smoke test of the GUI on a synthetic result, with Qt's offscreen platform (no display needed). Skipped if the
packages of the GUI are not installed.

Run with pytest, or directly: python tests/test_gui.py [FOLDER]   (with FOLDER: screenshots are written there)
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
from test_synthetic import MODEL, setup, track  # noqa: E402

from multitrackpy import kinds, markedobjects as mo, naming, objectmodel, plugins, provenance  # noqa: E402
from multitrackpy import transformations as tf  # noqa: E402
from multitrackpy.frames import fit_rectangle  # noqa: E402

try:
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6 import QtCore, QtWidgets
    import pyqtgraph  # noqa: F401
    HAVE_GUI = True
except ImportError:
    HAVE_GUI = False


def write_result(folder, n_frames=120, objects=True):
    """A synthetic tracking result with detections, an xy plane and an anatomy (no videos). Returns its main
    file, the rig and the true poses."""
    rig, R, t, det = setup(seed=3)
    folder = Path(folder)
    calibration = folder / 'calibration.yml'
    calibs = [{'A': cam['camera'].A.tolist(), 'k': np.asarray(cam['camera'].k).ravel().tolist(),
               'rvec_cam': Rotation.from_matrix(rig.R[i]).as_rotvec().tolist(), 'tvec_cam': rig.t[i].tolist()}
              for i, cam in enumerate(rig.camerasystem.cameras)]
    calibration.write_text(yaml.safe_dump({'calibs': calibs}))
    det.save(folder / 'a_detections.h5')
    result = track(det, rig, objectmodel.ObjectModel(MODEL, unit='cm'), fridxs=np.arange(n_frames))
    result.status[7], result.R[7], result.t[7] = 0, np.nan, np.nan
    main = naming.tracking_file(folder / 'a')
    result.header = provenance.make_header({'calibration': calibration, 'detections': folder / 'a_detections.h5'},
                                           relative_to=folder)
    result.meta.update(calibration='./calibration.yml', calibration_sha256=result.header['dep-hash_calibration'],
                       detections='./a_detections.h5', videos=[f'./cam{i + 1}.ccv' for i in range(4)],
                       sensor_offsets=[[0, 0]] * 4)
    result.save(main)
    if not objects:
        return main, rig, result

    rng = np.random.default_rng(0)

    def click(obj, name, point, fridx, cams):
        xy = rig.project_pixels(np.asarray(point, dtype=float)[None])[:, 0]
        for cam in cams:
            obj.set_click(name, fridx, cam, xy[cam] + rng.normal(scale=0.2, size=2))

    plane = mo.MarkedObject('xyplane', mo.CAMERA_SYSTEM, kind='xyplane')
    for i, p in enumerate([[-8, -8, -3.0], [8, -8, -3], [8, 8, -3], [-8, 8, -3]]):
        click(plane, f'p{i}', p, 0, (0, 1, 2))
    anatomy = mo.MarkedObject('anatomy', mo.TRACKING_LEDS, kind='anatomy')
    for name, x in {'eye_left': [0.3, 0.6, 1.5], 'eye_right': [0.3, -0.6, 1.5], 'nose': [1.6, 0.0, 1.9]}.items():
        for fridx in (10, 40, 90):
            click(anatomy, name, result.R[fridx] @ x + result.t[fridx], fridx, (fridx % 4, (fridx + 2) % 4))
    for obj in (plane, anatomy):
        obj.save(main, rig, result)
    tf.save(tf.from_object(plane, rig), main)
    tf.save(tf.from_object(anatomy, rig, 'rat'), main)
    return main, rig, result


def test_session_opens_a_result():
    from multitrackpy.session import Session  # no Qt in there
    with tempfile.TemporaryDirectory() as tmp:
        main, rig, result = write_result(tmp)
        for file in (main, main.with_suffix('.csv'), naming.object_file(main.parent / 'a', 'anatomy')):
            session = Session(file)  # any file of the result
            assert session.tracking_file == main and session.prefix == main.parent / 'a'
        assert session.rig.unit == session.result.model.unit == 'cm'  # the calibration does not name one
        assert session.n_cams == 4 and session.video_found == [False] * 4 and len(session.notes) == 1
        assert sorted(session.marking.objects) == ['anatomy', 'xyplane']
        assert session.scene.systems() == ['camera_system', 'xyplane', 'tracking_leds', 'anat']
        assert session.frame_range() == (0, 399)  # the detections know the length of the videos
        assert session.camera_frame(17, 2) == 17 and session.camera_frame(4000, 0) == -1
        blobs = session.blobs(17, 2)
        leds = rig.project_pixels(MODEL @ result.R[17].T + result.t[17])[2]
        assert blobs.shape[1] == 2 and np.linalg.norm(blobs[:, None] - leds[None], axis=2).min(axis=0).max() < 8
        text = session.frame_text(17)
        assert text[:2] == ['time 17', 'frame index: 17'] and 'status: ok' in text
        assert any(line.startswith('rms') for line in text)
        assert session.frame_text(7)[2] == 'status: failed' and session.frame_text(300)[2] == 'not tracked'
        assert session.problem_frames().tolist() == [7] and session.index(300) is None
        try:
            Session(Path(tmp) / 'other_object_x.yml')
            raise AssertionError("no error for a file without result")
        except FileNotFoundError:
            pass


FLOOR = np.array([[-8, -8, -3.0], [8, -8, -3], [8, 8, -3], [-8, 8, -3]])
ANATOMY = {'eye_left': [0.3, 0.6, 1.5], 'eye_right': [0.3, -0.6, 1.5], 'nose': [1.6, 0.0, 1.9]}


def test_marking_in_a_session():
    """What the marking tools of the GUI do, without the GUI."""
    from bbo import header as bbo_header
    from multitrackpy import scene as sc
    from multitrackpy.session import Session
    with tempfile.TemporaryDirectory() as tmp:
        main, rig, result = write_result(tmp, objects=False)
        session = Session(main)
        assert session.marking.objects == {} and session.scene.systems() == ['camera_system', 'tracking_leds']
        assert session.undo() is None and session.save() == []
        assert 'xyplane' in session.marking.system_problem('xyplane')

        def pixel(point, i_cam):
            return rig.project_pixels(np.asarray(point, dtype=float)[None])[i_cam, 0]

        # An xy plane: xyplane appears with the third point
        plane = session.marking.add_object('floor', kind='xyplane')
        assert plane.point_names == [] and session.modified == {'floor'}
        for i, p in enumerate(FLOOR[:3]):
            for i_cam in (0, 1, 3):
                session.marking.set_click('floor', f'p{i}', 5 * i, i_cam, pixel(p, i_cam))
            assert ('xyplane' in session.scene.systems()) == (i == 2)
        assert 'xyplane' in session.modified and session.marking.system_problem('xyplane') is None
        rows = session.marking.point_table('floor')
        assert [r[:3] for r in rows] == [('p0', 3, 3), ('p1', 3, 3), ('p2', 3, 3)] and all(r[3] < 0.01 and r[4] for r in rows)
        to_xyplane = session.scene.fixed['xyplane']
        assert np.allclose(to_xyplane.apply(FLOOR[:3]), [[0, 0, 0], [16, 0, 0], [16, 16, 0]], atol=1e-3)
        # Clicks on something fixed in camera_system show in every frame of their camera
        points, xy, errors = session.marking.clicks_in_view('floor', 77, 1)
        assert points.tolist() == [0, 1, 2] and np.allclose(xy[2], pixel(FLOOR[2], 1)) and np.all(errors < 0.01)
        assert len(session.marking.clicks_in_view('floor', 77, 2)[0]) == 0
        assert session.marking.click_at('floor', 77, 1, pixel(FLOOR[1], 1) + 3, 8) == ('p1', 5)
        assert session.marking.click_at('floor', 77, 1, pixel(FLOOR[1], 1) + 30, 8) is None
        # A fourth point: after one click, its ray shows where it is in the other views
        session.marking.add_point('floor', 'p3')
        assert session.marking.epipolar_lines('floor', 'p3', 0) == []
        session.marking.set_click('floor', 'p3', 0, 0, pixel(FLOOR[3], 0))
        (camera, ray), = session.marking.epipolar_lines('floor', 'p3', 50)
        line = sc.project(rig, 2, ray)
        assert camera == 0 and np.linalg.norm(line - pixel(FLOOR[3], 2), axis=1).min() < 15
        row = session.marking.point_table('floor')[3]  # one click: not solved, so no click is used yet
        assert row[:3] == ('p3', 1, 0) and np.isnan(row[3]) and not row[4]
        # Undo, step by step; removing a click
        assert session.undo() == 'floor' and session.marking.point_table('floor')[3][1] == 0
        assert session.undo() == 'floor' and plane.point_names == ['p0', 'p1', 'p2']
        session.marking.remove_click('floor', 'p2', i_cam=0)
        session.marking.remove_click('floor', 'p2', i_cam=1)
        assert 'xyplane' not in session.scene.systems() and 'first two' not in session.marking.system_problem('xyplane')
        assert session.scene.geometry(('object', 'leds'), 'xyplane', 20) == []
        session.undo(), session.undo()
        assert 'xyplane' in session.scene.systems() and len(plane.click_point) == 9
        for bad in (('floor',), ('a b',), ('leds',)):
            try:
                session.marking.add_object(*bad)
                raise AssertionError(bad)
            except ValueError:
                pass
        try:
            session.marking.add_point('floor', 'p 9')
            raise AssertionError("no error for a point name with a space")
        except ValueError:
            pass

        # Anatomy, marked on the moving head at several frames; anat appears with eyes and nose
        anatomy = session.marking.add_object('head', 'tracking_leds', kind='anatomy')
        assert anatomy.point_names == ['eye_left', 'eye_right', 'nose'] and 'anat' not in session.scene.systems()
        for name, x in ANATOMY.items():
            for fridx in (10, 40, 90):
                for i_cam in (fridx % 4, (fridx + 2) % 4):
                    session.marking.set_click('head', name, fridx, i_cam, pixel(result.R[fridx] @ x + result.t[fridx], i_cam))
        assert session.scene.systems() == ['camera_system', 'xyplane', 'tracking_leds', 'anat']
        assert np.abs(anatomy.solution['points'] - np.array(list(ANATOMY.values()))).max() < 1e-3
        assert len(session.marking.clicks_in_view('head', 40, 0)[0]) == 3 and len(session.marking.clicks_in_view('head', 41, 0)[0]) == 0
        # Rays of clicks at other frames move with the head: at frame 60 they pass through the nose
        nose_now = result.R[60] @ ANATOMY['nose'] + result.t[60]
        lines = session.marking.epipolar_lines('head', 'nose', 60)
        assert len(lines) == 6 and all(np.linalg.norm(ray - nose_now, axis=1).min() < 3 for _, ray in lines)
        assert session.marking.epipolar_lines('head', 'nose', 7) == []  # no pose at this frame
        # Pitch offset: belongs to the transformation
        flat = session.scene.fixed['anat'].apply(ANATOMY['nose'])
        assert abs(flat[2]) < 1e-3 and session.marking.options['anatomy'] == ('none', 0.0)
        session.marking.set_option('anatomy', 'rat')
        pitched = session.scene.fixed['anat'].apply(ANATOMY['nose'])
        assert np.isclose(np.rad2deg(np.arctan2(-pitched[2], pitched[0])), 30, atol=0.01)
        try:
            session.marking.set_option('anatomy', 'custom')
            raise AssertionError("no error for a custom pitch without angle")
        except ValueError:
            pass

        # Saving: objects and transformations, valid headers; opening again gives the same
        names = sorted(f.name for f in session.save())
        assert names == ['a_object_floor.yml', 'a_object_head.yml', 'a_transformation_camera_system_to_xyplane.yml',
                         'a_transformation_tracking_leds_to_anat.yml'] and session.modified == set()
        assert session.save() == []
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', bbo_header.GeneratorMismatchWarning)
            for file in sorted(Path(tmp).glob('a_*')):
                if file.suffix != '.h5':
                    assert bbo_header.check_header(file, recursive=True), file
        again = Session(main)
        assert sorted(again.marking.objects) == ['floor', 'head'] and again.marking.made_from == {'xyplane': 'floor', 'anat': 'head'}
        assert again.marking.options['anatomy'] == ('rat', 30.0) and again.modified == set()
        assert np.allclose(again.scene.fixed['anat'].R, session.scene.fixed['anat'].R, atol=1e-6)
        # Changing the pitch only writes the transformation again
        again.marking.set_option('anatomy', 'custom', 12.5)
        assert [f.name for f in again.save()] == ['a_transformation_tracking_leds_to_anat.yml']
        assert Session(main).marking.options['anatomy'] == ('custom', 12.5)


def test_position_of_the_head():
    """The curves x, y, z: of the point between the eyes, else of the one where the struts meet."""
    if not HAVE_GUI:
        return
    from multitrackpy.gui import curves
    from multitrackpy.session import Session
    with tempfile.TemporaryDirectory() as tmp:
        session = Session(write_result(tmp)[0])
        result, found = session.result, curves.available(session)

        def position(base):
            return np.stack([found[name].calculate(session, base) for name in 'xyz'], axis=1)

        eyes = session.scene.points_in('anatomy', 'xyplane', result.fridx)[:, :2].mean(axis=1)
        assert np.allclose(position('xyplane'), eyes, atol=1e-3, equal_nan=True) and np.all(np.isnan(position('xyplane')[7]))
        assert found['x'].describe(session, 'xyplane') == 'between the eyes, in xyplane'
        assert np.all(np.isnan(position('tracking_leds'))) and 'does not move' in found['x'].describe(session, 'tracking_leds')
        session.scene.set_transformation(None, 'anat')
        assert np.allclose(position('camera_system'), result.t, equal_nan=True)  # a model without struts
        # Three struts through a point
        hub, ends = np.array([1.0, -2, 0.5]), np.array([[3, 0, 1], [-1, 2, 1], [-1, -2, 1.5]])
        result.model.space_coords = hub + np.concatenate([ends, ends / 2, ends[1:] / 3])
        result.model.struts = [[0, 3], [1, 4, 6], [2, 5, 7]]
        assert np.allclose(result.model.hub(), hub)
        assert np.allclose(position('camera_system'), result.R @ hub + result.t, equal_nan=True)
        assert found['z'].describe(session, 'camera_system') == 'where the struts meet, in camera_system'


def test_status_strip():
    if not HAVE_GUI:
        return
    from multitrackpy.gui.panels.timeline import status_strip, STATUS_COLORS
    status = np.ones(1000, dtype=np.int8)
    status[[5, 500]], status[700] = 0, 3
    colors, per_column = status_strip(np.arange(1000), status, 0, 1199, n_columns=100)
    assert per_column == 12 and colors.shape == (100, 3)
    assert tuple(colors[0]) == STATUS_COLORS[0] and tuple(colors[1]) == STATUS_COLORS[1]  # the worst of a column shows
    assert tuple(colors[58]) == STATUS_COLORS[3] and tuple(colors[99]) == (40, 40, 40)  # not in the result: dark


def test_main_window(screenshots=None):
    if not HAVE_GUI:
        print("GUI packages are not installed: skipped")
        return
    from PySide6 import QtGui
    from multitrackpy import scene as sc
    from multitrackpy.gui import view3d
    from multitrackpy.gui.mainwindow import MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as tmp:
        main, rig, result = write_result(tmp)
        window = MainWindow()
        window.show()
        assert window.open(main.with_suffix('.csv'))
        app.processEvents()
        assert len(window.video_views) == 4 and len(window.views.docks) == 5
        places = [dock.geometry() for dock in window.views.docks]  # a grid: three above, two below
        assert places[0].y() == places[2].y() < places[3].y() == places[4].y() and places[0].x() < places[1].x()
        assert len(window.views_3d) == (1 if view3d.available() is None else 0)
        assert window.work.fridx == 0 and window.frame_box.maximum() == 399

        def shot(name):
            app.processEvents()
            if screenshots is not None:
                window.grab().save(str(Path(screenshots) / f"{name}.png"))

        # No characters that a font may not have: looking for another font crashed (in fontconfig) on a real desktop
        texts = [w.text() for kind in (QtWidgets.QLabel, QtWidgets.QAbstractButton) for w in window.findChildren(kind)]
        texts += [a.text() for a in window.findChildren(QtGui.QAction)]
        texts += [w.itemText(i) for w in window.findChildren(QtWidgets.QComboBox) for i in range(w.count())]
        assert 'ambiguous' in texts and all(ord(c) < 256 for text in texts for c in text) and '&#' not in ''.join(texts)
        # Groups of frames without any value in a long recording: a gap, no warning
        import warnings
        from multitrackpy.gui.panels import timeline as tl
        timeline = window.work.panels['timeline']
        measures = [curve.name for curve in timeline.curves.values() if curve.group == 'Quality']
        assert list(timeline.curve_plots) == timeline.state() == measures[:1]  # the default: one plot
        for name in measures:
            timeline.boxes[name].setChecked(name == 'rms')
        assert list(timeline.curve_plots) == ['rms']
        kept, tl.MAX_POINTS = tl.MAX_POINTS, 20
        rms = window.session.result.quality['rms']
        original, rms[:12] = rms.copy(), np.nan
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            timeline.refresh()
        shown = timeline.curve_plots['rms'].curves['rms'].getData()[1]
        assert len(shown) == 20 and np.all(np.isnan(shown[:2])) and np.isclose(shown[2], np.nanmax(original[12:18]))
        rms[:], tl.MAX_POINTS = original, kept
        timeline.refresh()

        window.set_frame(40)
        app.processEvents()
        view = window.video_views[1]
        assert view.fridx == 40 and view.frame == 40 and view.frame_label.text() == 'frame 40'
        assert 'time 40' in window.work.panels['frame'].text.text() and window.frame_box.text() == '40'
        assert len(view.blob_item.getData()[0]) == len(window.session.blobs(40, 1))
        n_default = len(view.overlay.items())
        assert n_default > 0  # LEDs and the marked objects are projected
        # They are moved from frame to frame, not made anew
        items = set(map(id, view.overlay.items()))
        window.set_frame(41)
        assert set(map(id, view.overlay.items())) == items
        leds = rig.project_pixels(MODEL @ result.R[41].T + result.t[41])[1]
        crosses = [np.stack(i.getData(), axis=1) for i in view.overlay.items() if type(i).__name__ == 'ScatterPlotItem']
        assert any(xy.shape == leds.shape and np.allclose(xy, leds, atol=1e-3) for xy in crosses)
        window.set_frame(40)
        shot('1_default')
        # Angles of the head in the coordinate system of the 3d view, in one plot above the measures
        scene = window.session.scene
        for name in ('pitch', 'roll', 'yaw'):
            timeline.boxes[name].setChecked(True)
        assert list(timeline.curve_plots) == ['angles', 'rms']
        angles = timeline.curve_plots['angles']
        base = window.views_3d[0].base if window.views_3d else None
        assert window.work.base == 'xyplane' and '(anat in xyplane)' in angles.label.text()
        forward = np.diff(scene.geometry((sc.SYSTEM, 'anat'), 'xyplane', 40, axis_length=1.0)[0]['xyz'][0], axis=0)[0]
        pitch, yaw = np.rad2deg(np.arcsin(forward[2])), np.rad2deg(np.arctan2(forward[1], forward[0]))
        assert f'pitch {pitch:.1f}°' in angles.label.text() and f'yaw {yaw:.1f}°' in angles.label.text()
        x, y = angles.curves['pitch'].getData()
        assert len(x) == 120 and np.isclose(y[x == 40][0], pitch)
        for name in 'xyz':
            timeline.boxes[name].setChecked(True)
        assert 'between the eyes, in xyplane' in timeline.curve_plots['position'].label.text()
        app.processEvents()
        shot('1_timeline')
        for name in 'xyz':
            timeline.boxes[name].setChecked(False)
        timeline.boxes['yaw'].setChecked(False)
        assert list(angles.curves) == ['pitch', 'roll'] and 'yaw' not in angles.label.text()
        timeline.boxes['yaw'].setChecked(True)
        if base is not None:
            base.setCurrentText('camera_system')
            assert '(anat in camera_system)' in angles.label.text()
            base.setCurrentText('tracking_leds')
            assert 'does not move' in angles.label.text() and '°' not in angles.label.text()
            base.setCurrentText('xyplane')
        assert angles.cursor_line.value() == timeline.strip_plot.cursor_line.value() == 40
        angles.cursor_line.setValue(43.2)  # dragged
        assert window.work.fridx == 43 and timeline.curve_plots['rms'].cursor_line.value() == 43
        window.set_frame(40)
        for name in timeline.state():
            timeline.boxes[name].setChecked(False)
        assert not timeline.curve_plots and timeline.strip_plot.isVisible()  # the status is always there
        timeline.boxes['rms'].setChecked(True)
        # Scene list: switch things on for the videos, here and through the list
        display = window.work.display
        for key in ((sc.SYSTEM, 'anat'), (sc.SYSTEM, 'xyplane'), ('object_trajectory', 'leds'), ('system_trajectory', 'anat')):
            display.set_shown(key, 'video', True)
            display.set_shown(key, '3d', True)
        assert len(view.overlay.items()) > n_default
        rows = window.work.panels['scene'].list._rows
        row = rows[(sc.OBJECT, 'xyplane')]
        assert not row.isDisabled() and rows[('object_trajectory', 'leds')].parent() is rows[(sc.OBJECT, 'leds')]
        window.work.panels['scene'].list._on_click(row, 2)
        assert not display.is_shown((sc.OBJECT, 'xyplane'), 'video') and display.is_shown((sc.OBJECT, 'xyplane'), '3d')
        window.work.panels['scene'].list._on_click(row, 2)
        cameras = rows[('cameras', 'positions')]
        window.work.panels['scene'].list._on_click(cameras, 2)  # cameras are not projected into the videos
        assert not display.is_shown(('cameras', 'positions'), 'video')
        window.work.panels['scene'].list._on_click(cameras.parent(), 1)  # the group switches both camera rows
        assert display.is_shown(('cameras', 'fields_of_view'), '3d')
        window.window_box.setValue(15)
        assert display.window == 15
        shot('2_everything')
        # Navigation
        window.go_to_problem(-1)
        assert window.work.fridx == 7 and 'status: failed' in window.work.panels['frame'].text.text()
        window.go_to_problem(1)
        assert window.work.fridx == 7  # there is no further one
        window.work.panels['timeline'].choose(250)
        assert window.work.fridx == 250 and 'not tracked' in window.work.panels['frame'].text.text()
        window.set_frame(10 ** 6)
        assert window.work.fridx == 399
        window.set_frame(60)
        window.video_views[0].follow.setChecked(True)
        window.video_views[0].box.setRange(xRange=(0, 300), yRange=(0, 225), padding=0)
        window.set_frame(61)
        leds = rig.project_pixels(MODEL @ result.R[61].T + result.t[61])[0].mean(axis=0)
        (x0, x1), (y0, y1) = window.video_views[0].box.viewRange()
        assert abs((x0 + x1) / 2 - leds[0]) < 30 and abs((y0 + y1) / 2 - leds[1]) < 30
        # Further views, and opening again
        window.add_video_view(2)
        app.processEvents()
        assert len(window.video_views) == 5 and window.video_views[-1].fridx == 61
        # Out of the window, and back
        dock = window.views.dock_of(window.video_views[1])
        dock.setFloating(True)
        app.processEvents()
        assert dock.isFloating() and window.video_views[1].isVisible()
        # It gets a window frame if the desktop shows it without one, here and for the docks at the sides
        for one in (dock, window.docks['timeline']):
            one.setFloating(True)
            one.setWindowFlags(QtCore.Qt.Tool | QtCore.Qt.FramelessWindowHint)
            one.setGeometry(50, 60, 500, 400)
            one.show()
            wait(350)
            assert one.isFloating() and one.isVisible() and one.geometry() == QtCore.QRect(50, 60, 500, 400)
            assert not one.windowFlags() & QtCore.Qt.FramelessWindowHint and one.windowFlags() & QtCore.Qt.WindowTitleHint
        window.docks['timeline'].setFloating(False)
        window.views.tile()  # leaves it where it is
        app.processEvents()
        assert [d for d in window.views.docks if d.isFloating()] == [dock]
        inside = [d.geometry() for d in window.views.docks if d is not dock]
        assert inside[0].y() == inside[2].y() < inside[3].y() and abs(inside[0].width() - inside[2].width()) < 10
        window.views.tile(redock=True)
        app.processEvents()
        assert not any(dock.isFloating() for dock in window.views.docks) and len(window.views.docks) == 6
        shot('3_follow')
        assert window.open(main)
        app.processEvents()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        assert len(window.video_views) == 4 and len(window.views.docks) == 5

        # The menu has an entry per view, which shows and hides it
        def entries():
            actions = window._menus['&Views'].actions()
            return actions[:actions.index(window._after_views)]

        assert [a.text()[:8] for a in entries()] == ['Camera 1', 'Camera 2', 'Camera 3', 'Camera 4', '3d']
        assert all(a.isCheckable() and a.isChecked() for a in entries())
        window.set_frame(61)
        first, docks = window.video_views[0], window.views.docks
        window.views.tile()
        app.processEvents()
        places = [dock.geometry() for dock in docks]
        docks[0].close()  # with the button in its title
        entries()[4].trigger()
        app.processEvents()
        assert [a.isChecked() for a in entries()] == [False, True, True, True, False] and docks[4].isHidden()
        window.views.tile()
        window.set_frame(62)
        display = window.work.display
        display.set_shown((sc.SYSTEM, 'xyplane'), 'video', False)
        assert [v.fridx for v in window.video_views] == [61, 62, 62, 62] and docks[0].isHidden()
        assert all(v.fridx == 61 for v in window.views_3d)
        for k in (0, 4):
            entries()[k].trigger()
        wait(50)
        assert all(a.isChecked() for a in entries()) and window.video_views[0] is first  # the same view as before
        assert all(v.fridx == 62 for v in window.video_views + window.views_3d)
        window.views.tile()
        app.processEvents()
        assert [dock.geometry() for dock in docks] == places
        window.close()
        app.processEvents()


def test_3d_view_drawing(screenshots=None):
    """What the 3d view draws, into an off-screen plotter: Qt's offscreen platform has no OpenGL, so the embedding
    into the window is not tested here."""
    if not HAVE_GUI:
        return
    from multitrackpy import scene as sc
    from multitrackpy.gui import view3d
    from multitrackpy.gui.display import VIEW_3D
    from multitrackpy.gui.workspace import Workspace
    from multitrackpy.session import Session
    if view3d.available() is not None:
        print("PyVista is not installed: skipped")
        return
    import pyvista as pv
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as tmp:
        main, rig, result = write_result(tmp)
        session = Session(main)
        for i_cam in range(4):
            session.set_image_size(i_cam, 1440, 1080)
        work = Workspace(session)
        display, view = work.display, view3d.View3D(work)
        view.plotter.close()
        view.plotter = pv.Plotter(off_screen=True, window_size=(900, 700))
        view._drawn, view._meshes, view._first = {}, {}, True
        assert view.base.currentText() == 'xyplane'  # the default, if it is defined
        view.set_frame(40)

        def drawn(key):
            return any(name.startswith('/'.join(key) + '/') for name in view._drawn)

        def center(key):
            return np.array(view.plotter.actors['/'.join(key) + '/0'].center)

        leds, trajectory = (sc.OBJECT, 'leds'), ('object_trajectory', 'leds')
        assert drawn(leds) and drawn(('cameras', 'positions')) and not drawn(trajectory)
        assert view.plotter.camera.distance < 100  # starts with the plane and the head, not with the far cameras
        in_xyplane = session.scene.geometry(leds, 'xyplane', 40)[0]['xyz']
        assert np.allclose(center(leds), (in_xyplane.min(axis=0) + in_xyplane.max(axis=0)) / 2, atol=1e-3)
        for key in (trajectory, (sc.SYSTEM, 'anat'), ('cameras', 'fields_of_view')):
            display.set_shown(key, VIEW_3D, True)
            assert drawn(key)
        if screenshots is not None:
            view.plotter.screenshot(str(Path(screenshots) / "5_3d.png"))
        distance = view.plotter.camera.distance
        actor = view.plotter.actors['object/leds/0']
        view.set_frame(60)
        assert view.plotter.actors['object/leds/0'] is actor  # moved, not drawn anew
        in_60 = session.scene.geometry(leds, 'xyplane', 60)[0]['xyz']
        assert np.allclose(center(leds), (in_60.min(axis=0) + in_60.max(axis=0)) / 2, atol=1e-3)
        assert view.plotter.camera.distance == distance and not np.allclose(center(leds), in_xyplane.mean(axis=0), atol=0.1)
        view.set_frame(7)  # no pose: the head disappears, trajectory and plane stay
        assert not drawn(leds) and not drawn((sc.SYSTEM, 'anat')) and drawn(trajectory) and drawn((sc.OBJECT, 'xyplane'))
        assert not any(name.startswith('object/leds') for name in view.plotter.actors)
        view.set_frame(60)
        view.base.setCurrentText('anat')  # the head stands still, so it has no trajectory
        before = center(leds)
        view.set_frame(80)
        assert np.allclose(center(leds), before, atol=1e-3) and not drawn(trajectory)
        view.grid.setChecked(True), view.grid.setChecked(False)

        # From a camera: points are where they are in its video, for wide and narrow views, in every base system
        def check(i_cam, fridx, size=(1440, 1080)):
            base = view.base.currentText()
            for key in (leds, (sc.OBJECT, 'xyplane')):
                xyz = session.scene.geometry(key, base, fridx)[0]['xyz']
                at = view._on_screen(xyz)
                pixel = sc.project(rig, i_cam, session.scene.geometry(key, 'camera_system', fridx)[0]['xyz'])
                aspect = view.plotter.window_size[0] / view.plotter.window_size[1]
                shown_height = max(size[1], size[0] / aspect)  # of the view, in pixels of the video
                expected = (pixel - (np.array(size) - 1) / 2) / (shown_height * np.array([aspect, 1])) + 0.5
                assert np.abs(at - expected).max() * shown_height < 4, (i_cam, base, at, expected)  # lens distortion

        for base in ('xyplane', 'camera_system', 'anat'):
            view.base.setCurrentText(base)
            for i_cam in (0, 3):
                view.eye.setCurrentIndex(i_cam + 1)
                check(i_cam, view.fridx)
        view.set_frame(40)  # base anat: the cameras move, and the view with them
        check(3, 40)
        if screenshots is not None:
            view.plotter.screenshot(str(Path(screenshots) / "8_from_camera.png"))
        view.set_frame(7)  # no pose, so no camera in anat: stays as it was
        assert view.eye.currentIndex() == 4
        view.set_frame(40)
        view.base.setCurrentText('xyplane')
        view.plotter.window_size = (500, 700)
        view._look_again()
        check(3, 40)
        session.image_sizes = np.array([[1100, 1000]] * 4)  # the optical axis is far from the middle of the image
        view._look_again()
        assert max(np.abs(view.plotter.camera.GetWindowCenter())) > 0.05
        check(3, 40, size=(1100, 1000))
        session.image_sizes = None  # not known without videos: symmetric around the optical axis
        view._look_again()
        f, c = rig.camerasystem.cameras[3]['camera'].A[0, 0], rig.camerasystem.cameras[3]['camera'].A[:2, 2]
        assert view.plotter.camera.GetWindowCenter() == (0, 0) and f > 0
        check(3, 40, size=tuple(2 * c + 1))
        # Turning the view with the mouse makes it free, a click does not; it stays where it is
        position = view.plotter.camera.position

        def send(kind, x, buttons):
            from PySide6 import QtGui
            button = QtCore.Qt.NoButton if kind == QtCore.QEvent.MouseMove else QtCore.Qt.LeftButton
            pos = QtCore.QPointF(x, 5)
            view.eventFilter(view.plotter_widget, QtGui.QMouseEvent(kind, pos, pos, button, buttons, QtCore.Qt.NoModifier))

        view.plotter_widget = QtWidgets.QWidget()
        send(QtCore.QEvent.MouseButtonPress, 5, QtCore.Qt.LeftButton)
        send(QtCore.QEvent.MouseMove, 6, QtCore.Qt.LeftButton)
        assert view.eye.currentIndex() == 4
        send(QtCore.QEvent.MouseMove, 30, QtCore.Qt.LeftButton)
        assert view.eye.currentIndex() == 0 and view.plotter.camera.position == position
        view.set_frame(41)
        assert view.plotter.camera.position == position
        view.fit()
        assert view.plotter.camera.GetViewAngle() == 30 and view.plotter.camera.GetWindowCenter() == (0, 0)
        view.eye.setCurrentIndex(1), view.eye.setCurrentIndex(0)  # back to the usual view
        assert view.plotter.camera.GetViewAngle() == 30 and view.plotter.camera.distance < 100
        view.close()
        app.processEvents()
        display.set_shown(leds, VIEW_3D, False)  # a closed view does not listen any more


def test_marking_in_the_window(screenshots=None):
    if not HAVE_GUI:
        print("GUI packages are not installed: skipped")
        return
    from multitrackpy import scene as sc
    from multitrackpy.gui.mainwindow import MainWindow
    from multitrackpy.gui.panels.marking import NewObjectDialog
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as tmp:
        main, rig, result = write_result(tmp, objects=False)
        window = MainWindow()
        window.show()
        assert window.open(main)
        app.processEvents()
        panel, session, rows = window.work.panels['marking'], window.session, window.work.panels['scene'].list._rows
        assert not panel.active() and rows[(sc.SYSTEM, 'xyplane')].isDisabled() and not window.session.modified

        def pixel(point, i_cam):
            return rig.project_pixels(np.asarray(point, dtype=float)[None])[i_cam, 0]

        # New object through the dialog (without showing it): an xy plane
        dialog = NewObjectDialog(session, window)
        dialog.kind.setCurrentIndex(dialog.kind.findData('xyplane'))
        assert dialog.name.text() == 'xyplane' and not dialog.system.isEnabled() and dialog.option.isHidden()
        dialog.name.setText('a b')
        dialog.accept()
        assert dialog.result() == 0 and 'spaces' in dialog.message.text()  # stays open with the reason
        dialog.name.setText('floor')
        dialog.accept()
        assert dialog.result() == 1
        panel.object_created(dialog.created)
        assert panel.active() and panel.current_object() == 'floor' and panel.current_point() is None
        assert (sc.OBJECT, 'floor') in window.work.panels['scene'].list._rows and window.windowTitle().startswith('a *')
        # Clicks: the first makes the first point; "add point" the next ones
        window.set_frame(20)
        for i, p in enumerate(FLOOR):
            if i:
                panel.add_named_point(f'p{i}')
            for i_cam in (0, 1, 2):
                assert panel.click(window.work.fridx, i_cam, *pixel(p, i_cam))
            assert panel.current_point() == f'p{i}'
        app.processEvents()
        assert [panel.points.topLevelItem(i).text(2) for i in range(4)] == ['3'] * 4
        assert 'xyplane is defined' in panel.info.text() and not window.work.panels['scene'].list._rows[(sc.SYSTEM, 'xyplane')].isDisabled()
        assert window.work.display.is_shown((sc.SYSTEM, 'xyplane'), 'video')
        view = window.video_views[3]  # no click of p3 in camera 4: the rays of the three others cross there
        n_lines = sum(1 for item in view.overlay.items() if type(item).__name__ == 'PlotCurveItem')
        assert n_lines >= 3
        # A click in a camera replaces the one of another frame there (the plane does not move)
        window.set_frame(30)
        panel.click(30, 0, *(pixel(FLOOR[3], 0) + 40))
        assert len(session.marking.objects['floor'].click_point) == 12 and 'not defined' not in panel.info.text()
        assert float(panel.points.topLevelItem(3).text(3)) > 5  # the wrong click shows as error
        window.undo()
        assert float(panel.points.topLevelItem(3).text(3)) < 0.1
        # Right click removes the click under the cursor, here of another point than the selected one
        assert not panel.click(30, 1, 5.0, 5.0, remove=True)
        assert panel.click(30, 1, *(pixel(FLOOR[0], 1) + 2), remove=True, tolerance=6)
        assert panel.current_point() == 'p0' and panel.points.topLevelItem(0).text(1) == '2'
        window.undo()
        panel.select_next()
        assert panel.current_point() == 'p1'
        panel.mark.setChecked(False)
        assert not panel.click(30, 1, 100.0, 100.0)  # tool off: clicks do nothing

        # Anatomy, with the pitch offset asked for in the dialog
        dialog = NewObjectDialog(session, window)
        dialog.kind.setCurrentIndex(dialog.kind.findData('anatomy'))
        dialog.option.choice.setCurrentIndex(dialog.option.choice.findData('mouse'))
        assert dialog.name.text() == 'anatomy' and not dialog.option.isHidden()
        dialog.accept()
        panel.object_created(dialog.created)
        assert session.marking.options['anatomy'] == ('mouse', 40.0) and panel.current_point() == 'eye_left'
        for name, x in ANATOMY.items():
            panel.points.setCurrentItem(panel.points.findItems(name, QtCore.Qt.MatchExactly)[0])
            for fridx in (10, 40, 90):
                window.set_frame(fridx)
                for i_cam in (fridx % 4, (fridx + 2) % 4):
                    panel.click(fridx, i_cam, *pixel(result.R[fridx] @ x + result.t[fridx], i_cam))
        assert 'anat is defined' in panel.info.text() and session.scene.systems()[-1] == 'anat'
        assert not panel.option.isHidden() and panel.option.value() == ('mouse', 40.0)
        panel.option.choice.setCurrentIndex(panel.option.choice.findData('custom'))
        panel.option.number.setValue(25.0)
        assert session.marking.options['anatomy'] == ('custom', 25.0)
        window.set_frame(60)  # the nose is selected: its rays from the other frames are drawn
        app.processEvents()
        if screenshots is not None:
            window.grab().save(str(Path(screenshots) / "4_marking.png"))
        # Saving
        assert window.save() and not session.modified and not window.windowTitle().startswith('a *')
        assert sorted(f.name for f in Path(tmp).glob('a_transformation_*_to_*.yml')) == [
            'a_transformation_camera_system_to_xyplane.yml', 'a_transformation_tracking_leds_to_anat.yml',
            'a_transformation_tracking_leds_to_camera_system.yml']
        assert tf.read(Path(tmp) / 'a_transformation_tracking_leds_to_anat.yml').rule['pitch_offset_deg'] == 25.0
        window.close()  # nothing unsaved: no question
        app.processEvents()
        assert window.session is None


def write_wrong_result(folder):
    """As write_result, with a stretch of wrong poses (60..80) and an ambiguous, undecided frame (100). Returns the
    main file, the rig and the result without these errors."""
    from multitrackpy import results
    main, rig, right = write_result(folder)
    wrong = results.TrackingResult.load(main)
    wrong.R[60:81] = wrong.R[60:81] @ np.diag([-1.0, -1, 1])
    wrong.candidates = results.PoseCandidates(
        index=np.array([100]), fridx=np.array([100]), R=np.array([[right.R[100] @ np.diag([-1.0, -1, 1]), right.R[100]]]),
        t=np.array([[right.t[100], right.t[100]]]), score=np.array([[20.0, 19.5]]), selected=np.array([-1]))
    wrong.status[100], wrong.R[100], wrong.t[100] = results.STATUS_AMBIGUOUS, np.nan, np.nan
    wrong.save(main)
    return main, rig, right


LED_VIEWS = [(0, 0), (1, 0), (1, 3), (2, 3), (2, 5), (0, 5)]  # (camera, LED): enough for a pose


def test_correcting_in_a_session():
    from bbo import header as bbo_header
    from multitrackpy.session import CORRECTED, Session
    with tempfile.TemporaryDirectory() as tmp:
        main, rig, right = write_wrong_result(tmp)
        session = Session(main)
        names = session.result.model.led_names
        true = right.led_positions()

        def error(fridx):
            return np.linalg.norm(session.result.led_positions()[fridx] - true[fridx], axis=1).max()

        def mark(fridx, views=LED_VIEWS):
            for cam, led in views:
                session.correcting.set_led_mark(fridx, cam, names[led], rig.project_pixels(true[fridx])[cam, led])

        assert error(70) > 1 and session.correcting.corrections == {} and session.correcting.correction_text(70) == 'not corrected'
        before, anatomy = session.result.R[70].copy(), session.marking.objects['anatomy'].solution['points'].copy()
        mark(70, LED_VIEWS[:3])
        assert 'at least' in session.correcting.correction_problem(70) and np.array_equal(session.result.R[70], before)
        assert session.modified >= {CORRECTED}
        mark(70, LED_VIEWS[3:])
        assert session.correcting.correction_problem(70) is None and error(70) < 0.1 and session.result.status[70] == 4
        assert session.scene.geometry(('object', 'leds'), 'camera_system', 70)[0]['xyz'].shape == (8, 3)
        shown = session.scene.geometry(('object', 'leds'), 'camera_system', 70)[0]['xyz']
        assert np.abs(shown - true[70]).max() < 0.1  # the scene follows
        table = {name: (cams, rms) for name, cams, rms in session.correcting.led_table(70)}
        assert table[names[0]][0] == [0, 1] and table[names[0]][1] < 2 and table[names[1]][0] == []
        # Too few marks are left: back to the tracked pose, then undo
        session.correcting.remove_led_mark(70, 0, names[0])
        session.correcting.remove_led_mark(70, 0, names[5])
        session.correcting.remove_led_mark(70, 1, names[0])
        assert np.array_equal(session.result.R[70], before) and session.result.status[70] == 1
        for _ in range(3):
            assert session.undo() == CORRECTED
        assert error(70) < 0.1 and len(session.correcting.corrections[70].marks) == 6
        # Following the pose, undo, and again
        changes = session.correcting.track_around(70, 100)
        assert error(65) > 1
        session.correcting.set_poses(70, changes)
        assert max(error(i) for i in range(58, 84)) < 0.1 and session.result.status[65] == 2
        assert session.undo() == CORRECTED and error(65) > 1 and error(70) < 0.1
        session.correcting.set_poses(70, changes)
        assert np.abs(session.marking.objects['anatomy'].solution['points'] - anatomy).max() < 0.05

        # Candidates
        assert 100 in session.problem_frames() and [c[3] for c in session.correcting.candidates(100)] == [False, False]
        session.correcting.choose_candidate(100, 1)
        assert error(100) < 0.1 and [c[3] for c in session.correcting.candidates(100)] == [False, True]
        assert 100 not in session.problem_frames() and session.correcting.candidates(99) == []
        session.correcting.reject(7)
        assert 7 not in session.problem_frames() and session.correcting.correction_text(7) == 'rejected: no pose'
        session.correcting.reject(40)
        session.correcting.remove_correction(40)
        assert error(40) < 0.1 and session.result.status[40] == 1 and 40 not in session.correcting.corrections
        for fridx in (300, 10 ** 6):
            try:
                session.correcting.reject(fridx)
                raise AssertionError("no error for a frame that was not tracked")
            except ValueError:
                pass
        # Snapping to a blob
        blob = session.blobs(50, 0)[0]
        assert np.allclose(session.correcting.snap(50, 0, blob + 2, 5), blob) and session.correcting.snap(50, 0, (-50, -50), 5) == (-50, -50)

        # Saving: everything valid, and the same when opened again
        files = [f.name for f in session.save()]
        assert files[:2] == ['a_corrections.csv', main.name] and 'a_object_anatomy.yml' in files
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', bbo_header.GeneratorMismatchWarning)
            for file in sorted(Path(tmp).glob('a_*')):
                if file.suffix != '.h5':
                    assert bbo_header.check_header(file, recursive=True), file
        again = Session(main)
        assert sorted(again.correcting.corrections) == [7, 70, 100] and again.notes == session.notes
        assert np.allclose(again.result.t, session.result.t, atol=1e-4, equal_nan=True)
        assert np.array_equal(again.result.status, session.result.status) and again.modified == set()
        # A correction from an earlier session, taken back: the frame is tracked again
        again.correcting.remove_correction(100)
        assert again.result.status[100] in (1, 2)
        assert np.linalg.norm(again.result.led_positions()[100] - true[100], axis=1).max() < 0.1


def test_correcting_without_detections():
    from multitrackpy.session import Session
    with tempfile.TemporaryDirectory() as tmp:
        main, rig, right = write_wrong_result(tmp)
        (Path(tmp) / 'a_detections.h5').unlink()
        session = Session(main)
        correcting, names, true = session.correcting, session.result.model.led_names, right.led_positions()
        assert session.detections is None and any('Detections not found' in note for note in session.notes)
        # A correction of this session can be taken back: what tracking gave is known
        before = session.result.t[40].copy()
        correcting.reject(40)
        correcting.remove_correction(40)
        assert np.array_equal(session.result.t[40], before) and 40 not in correcting.corrections
        correcting.reject(41)
        for cam, led in LED_VIEWS:
            correcting.set_led_mark(70, cam, names[led], rig.project_pixels(true[70])[cam, led])
        assert np.abs(session.result.led_positions()[70] - true[70]).max() < 0.1
        session.save()

        # One of an earlier session cannot, also not by removing marks: it says so, and nothing is changed
        session = Session(main)
        correcting, kept = session.correcting, session.result.t.copy()

        def refused(change):
            try:
                change()
            except ValueError as e:
                assert 'needs the detections' in str(e)
                return
            raise AssertionError("no error although the frame cannot be tracked again")

        refused(lambda: correcting.remove_correction(70))
        refused(lambda: correcting.remove_correction(41))
        assert np.array_equal(session.result.t, kept, equal_nan=True) and session.modified == set()
        refused(lambda: [correcting.remove_led_mark(70, cam, names[led]) for cam, led in LED_VIEWS])
        assert session.result.status[70] == 4 and np.isfinite(session.result.t[70, 0])  # from the marks that are left
        assert sorted(correcting.corrections) == [41, 70] and correcting.correction_problem(70) is None
        # But a rejected pose can be replaced by marks
        for cam, led in LED_VIEWS:
            correcting.set_led_mark(41, cam, names[led], rig.project_pixels(true[41])[cam, led])
        assert np.abs(session.result.led_positions()[41] - true[41]).max() < 0.1


def test_views_without_videos(screenshots=None):
    """Videos are optional: black views with everything else. Here one of four is there, and the detections are not."""
    if not HAVE_GUI:
        print("GUI packages are not installed: skipped")
        return
    from multitrackpy import detection
    from multitrackpy.gui.mainwindow import MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    class FakeReader:
        def __init__(self, video):
            assert Path(str(video)).name == 'cam1.ccv', video  # the others are never opened

        def get_data(self, frame):
            return np.full((1000, 1200), 100, dtype=np.uint8)

        def close(self):
            pass

    def wait(ms):
        loop = QtCore.QEventLoop()
        QtCore.QTimer.singleShot(ms, loop.quit)
        loop.exec()

    original, detection.open_reader = detection.open_reader, FakeReader
    try:
        with tempfile.TemporaryDirectory() as tmp:
            main, rig, result = write_result(tmp)
            (Path(tmp) / 'cam1.ccv').write_bytes(b'x')
            (Path(tmp) / 'a_detections.h5').unlink()
            window = MainWindow()
            window.show()
            assert window.open(main)
            session, views = window.session, window.video_views
            window.set_frame(40)
            wait(300)
            assert [session.has_video(i) for i in range(4)] == [True, False, False, False]
            assert views[0].image is not None and all(v.image is None for v in views[1:])
            assert not any(v.message.toPlainText() for v in views)
            leds = rig.project_pixels(MODEL @ result.R[40].T + result.t[40])
            for i, view in enumerate(views[1:], 1):  # black, with the projections inside of what is shown
                (x0, x1), (y0, y1) = view.box.viewRange()
                assert np.all((leds[i] > [x0, y0]) & (leds[i] < [x1, y1])) and view.overlay.items()
                view.grab()
                picture = view.graphics.grab().toImage()
                assert picture.pixelColor(2, picture.height() - 3).getRgb()[:3] == (0, 0, 0)
            # Marking works there
            marking = window.work.panels['correcting']
            marking.mark.setChecked(True)
            for (cam, led) in LED_VIEWS:
                marking.select_led(led)
                assert marking.click(40, cam, *leds[cam, led], tolerance=8)
            assert session.result.status[40] == 4
            views[1].set_lens(True)
            views[1]._update_lens(QtCore.QPointF(10, 10), 10.0, 10.0)
            views[1]._auto_tone()
            # Playing does not wait for them
            window.rate_box.setCurrentIndex(window.rate_box.count() - 1)
            window.toggle_playing()
            wait(500)
            window.player.stop()
            assert window.work.fridx > 42 and all(v.fridx == window.work.fridx for v in views)
            if screenshots is not None:
                window.grab().save(str(Path(screenshots) / "8_without_videos.png"))
            session.modified.clear()
            window.close()
            app.processEvents()

            # A result that names no videos at all, e.g. from another source
            from multitrackpy.results import TrackingResult
            plain = TrackingResult.load(main)
            del plain.meta['videos']
            plain.save(main)
            window = MainWindow()
            window.show()
            assert window.open(main) and len(window.video_views) == 4
            window.set_frame(40)
            wait(100)
            assert not any(v.message.toPlainText() for v in window.video_views)
            assert not any('Videos' in note for note in window.session.notes)
            window.close()
            app.processEvents()
    finally:
        detection.open_reader = original


def test_correcting_in_the_window(screenshots=None):
    if not HAVE_GUI:
        print("GUI packages are not installed: skipped")
        return
    from multitrackpy.gui.mainwindow import MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as tmp:
        main, rig, right = write_wrong_result(tmp)
        window = MainWindow()
        window.show()
        assert window.open(main)
        app.processEvents()
        panel, session, true = window.work.panels['correcting'], window.session, right.led_positions()
        window.set_frame(70)
        assert panel.leds.topLevelItemCount() == 8 and not panel.remove.isEnabled() and panel.around.isEnabled()
        # One tool at a time
        window.work.panels['marking'].mark.setChecked(True)
        panel.mark.setChecked(True)
        assert panel.active() and not window.work.panels['marking'].active()

        def center(fridx):
            leds = session.scene.geometry(('object', 'leds'), 'camera_system', fridx)[0]['xyz']
            return np.abs(leds - true[fridx]).max()

        assert center(70) > 1
        for cam, led in LED_VIEWS:
            panel.select_led(led)
            x, y = rig.project_pixels(true[70])[cam, led]
            assert panel.click(70, cam, x + 1.5, y - 1.5, tolerance=8)  # snaps
        assert center(70) < 0.1 and 'status: manual' in window.work.panels['frame'].text.text()
        assert '6 LED views' in panel.info.text() and panel.remove.isEnabled() and window.windowTitle().startswith('a *')
        assert panel.leds.topLevelItem(0).text(1) == '1 2'
        window.work.select_next(1)
        assert panel.current_led() == session.result.model.led_names[6]
        assert not panel.click(70, 3, 5.0, 5.0, remove=True)
        # Track around, in the background
        loop = QtCore.QEventLoop()
        panel.around.click()
        assert panel.busy() and not panel.reject.isEnabled() and not window.save() and not panel.click(70, 0, 1.0, 1.0)
        panel._tracking.finished.connect(loop.quit)
        QtCore.QTimer.singleShot(60000, loop.quit)
        loop.exec()
        app.processEvents()
        assert not panel.busy() and 'changed' in panel.info.text() and center(65) < 0.1
        if screenshots is not None:
            window.video_views[0].box.setRange(xRange=(500, 900), yRange=(350, 700), padding=0)
            window.docks['correcting'].raise_()
            app.processEvents()
            window.grab().save(str(Path(screenshots) / "6_correction.png"))
        window.undo()
        assert center(65) > 1 and center(70) < 0.1
        # Candidates: the selected one is shown, then taken
        window.set_frame(100)
        assert panel.candidates.topLevelItemCount() == 2 and panel.preview() is None
        n = len(window.video_views[0].overlay.items())
        panel.candidates.setCurrentItem(panel.candidates.topLevelItem(1))
        assert panel.preview() is not None and len(window.video_views[0].overlay.items()) == n + 1
        panel.use.click()
        assert center(100) < 0.1 and panel.candidates.topLevelItem(1).text(2) == 'pose' and panel.preview() is None
        panel.remove.click()
        assert 'status: ambiguous' in window.work.panels['frame'].text.text()
        window.set_frame(20)
        panel.reject.click()
        assert 'status: failed' in window.work.panels['frame'].text.text() and not panel.around.isEnabled()
        window.set_frame(300)
        assert 'not tracked' in panel.info.text() and not panel.reject.isEnabled()
        assert not panel.click(300, 0, 100.0, 100.0) and 'not tracked' in panel.info.text()
        assert window.save() and (Path(tmp) / 'a_corrections.csv').is_file()
        # Closing while it tracks
        window.set_frame(70)
        panel.around.click()
        window.close()
        app.processEvents()
        assert window.session is None


def test_removing_redo_and_importing():
    import warnings
    from bbo import header as bbo_header
    from multitrackpy import results
    from multitrackpy.session import CORRECTED, Session

    def names(folder):
        return sorted(f.name for f in Path(folder).glob('*') if '_object_' in f.name or '_to_anat' in f.name
                      or '_to_xyplane' in f.name)

    def error(fun, *args):
        try:
            fun(*args)
        except ValueError as e:
            return str(e)
        raise AssertionError("no error")

    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as tmp2:
        main, rig, result = write_result(tmp)
        session = Session(main)
        files = names(tmp)
        # Removing an object takes its coordinate system along; undo brings all back, redo removes it again
        xyplane, order, points = session.scene.fixed['xyplane'], list(session.scene.objects), session.marking.point_table('xyplane')
        session.marking.remove_object('xyplane')
        assert 'xyplane' not in session.scene.systems() and 'xyplane' not in session.scene.objects and session.modified
        assert session.undo() == 'xyplane' and list(session.scene.objects) == order
        assert session.marking.point_table('xyplane') == points
        # (made again from the clicks in the file, which are rounded to 0.01 px)
        assert np.abs(session.scene.fixed['xyplane'].R - xyplane.R).max() < 1e-4
        assert session.redo() == 'xyplane' and 'xyplane' not in session.scene.systems() and session.redo() is None
        assert names(tmp) == files  # nothing is deleted before saving
        session.save()
        assert [f.name for f in session.deleted] == [
            'a_transformation_camera_system_to_xyplane.yml', 'a_object_xyplane.yml', 'a_object_xyplane_marks.csv']
        assert names(tmp) == [f for f in files if 'xyplane' not in f and 'xyplane' not in f] and session.notes == Session(main).notes
        # ... also after saving: undo, and the files are written again
        session.undo()
        session.save()
        assert names(tmp) == files and session.deleted == []
        # Points
        assert 'needs the point nose' in error(session.marking.remove_point, 'anatomy', 'nose') and not session.modified
        session.marking.remove_point('xyplane', 'p1')
        assert [r[:2] for r in session.marking.point_table('xyplane')] == [('p0', 3), ('p2', 3), ('p3', 3)]
        assert np.allclose(session.marking.objects['xyplane'].solution['points'][1], FLOOR[2], atol=0.05)
        session.undo()
        assert session.marking.point_table('xyplane') == points
        # A new change ends what can be made again; poses and pitch are part of it
        session.marking.set_option('anatomy', 'mouse')
        session.undo()
        assert session.marking.options['anatomy'] == ('rat', 30.0)
        session.redo()
        assert session.marking.options['anatomy'] == ('mouse', 40.0)
        session.undo()
        session.correcting.reject(50)
        assert session.redo() is None and session.undo() == CORRECTED and np.isfinite(session.result.t[50, 0])
        assert session.redo() == CORRECTED and np.isnan(session.result.t[50, 0]) and 50 in session.correcting.corrections
        session.undo()
        # A plane whose outline crosses itself gives no xyplane; marked clockwise, z points down
        for order, problem in (([0, 1, 3, 2], 'crosses itself'), ([0, 3, 2, 1], None), ([0, 1, 2, 3], None)):
            for i, p in enumerate(FLOOR[order]):
                for cam in (0, 1, 2):
                    session.marking.set_click('xyplane', f'p{i}', 0, cam, rig.project_pixels(p[None])[cam, 0])
            found = session.marking.system_problem('xyplane')
            assert found is None if problem is None else problem in found, found
            warning = kinds.of('xyplane').warning(session.marking.objects['xyplane'].solution['points'], session.rig)
            assert (warning != '') == (order == [0, 3, 2, 1])
            if problem is None:
                up = session.scene.fixed['xyplane'].apply(FLOOR[0] + [0, 0, 1])[2]
                assert np.isclose(up, -1 if warning else 1, atol=1e-3)
        # Two planes: if the one that xyplane is made from is removed, the other one takes over
        session.marking.add_object('second', kind='xyplane')
        for i, p in enumerate(FLOOR[[2, 3, 0]]):
            for cam in (0, 1, 2):
                session.marking.set_click('second', f'p{i}', 0, cam, rig.project_pixels(p[None])[cam, 0])
        session.marking.remove_object('xyplane')
        assert session.marking.made_from['xyplane'] == 'second' and np.allclose(session.scene.fixed['xyplane'].apply(FLOOR[2]), 0, atol=1e-3)

        # Importing into another recording, whose LEDs are described in another coordinate system and order
        other, _, _ = write_result(tmp2, objects=False)
        turn, shift = Rotation.from_euler('zyx', [40, 20, -70], degrees=True).as_matrix(), np.array([1.0, -2.0, 0.5])
        perm = np.array([3, 0, 7, 5, 1, 6, 2, 4])
        there = results.TrackingResult.load(other)
        there.model = objectmodel.ObjectModel((MODEL @ turn.T + shift)[perm], unit='cm')
        there.R, there.t = there.R @ turn.T, there.t - there.R @ turn.T @ shift
        there.meta['leds'] = None
        there.save(other)
        session = Session(other)
        session.marking.import_object(Path(tmp) / 'a_object_anatomy.yml')
        obj = session.marking.import_object(str(Path(tmp) / 'a_object_xyplane.yml'), 'floor')
        assert len(obj.click_point) == 0 and [r[:3] for r in session.marking.point_table('floor')][0] == ('p0', 0, 0)
        assert session.scene.systems() == ['camera_system', 'xyplane', 'tracking_leds', 'anat'] and session.marking.options['anatomy'] == ('rat', 30.0)
        original = Session(main)  # the head is at the same place in camera_system, so both have to give the same
        for key, base in ((('object', 'anatomy'), 'camera_system'), (('system', 'anat'), 'xyplane')):
            a, b = (s.scene.geometry(key, base, 40, axis_length=1.0)[0]['xyz'] for s in (original, session))
            assert np.abs(a - b).max() < 2e-3, (key, base, a, b)
        # Clicks made here count more than the imported position
        session.marking.set_click('floor', 'p0', 3, 0, rig.project_pixels(FLOOR[:1] + 1)[0, 0])
        assert np.allclose(session.marking.objects['floor'].solution['points'][0], FLOOR[0], atol=0.05)
        session.marking.set_click('floor', 'p0', 3, 1, rig.project_pixels(FLOOR[:1] + 1)[1, 0])
        assert np.allclose(session.marking.objects['floor'].solution['points'][0], FLOOR[0] + 1, atol=0.05)
        session.save()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', bbo_header.GeneratorMismatchWarning)
            for name in names(tmp2):
                assert bbo_header.check_header(Path(tmp2) / name, recursive=True), name
        again = Session(other)
        assert np.allclose(again.marking.objects['anatomy'].solution['points'], session.marking.objects['anatomy'].solution['points'], atol=1e-4)
        # What cannot be used
        assert 'already' in error(session.marking.import_object, Path(tmp) / 'a_object_anatomy.yml')
        assert 'LEDs' in error(session.marking.import_object, Path(tmp) / 'a_object_leds.yml')
        session.result.header['dep-hash_calibration'] = 'another'
        assert 'another calibration' in error(session.marking.import_object, Path(tmp) / 'a_object_xyplane.yml', 'x')


def test_objects_from_elsewhere():
    """Files with nothing but positions: no header, clicks, point names or quality of the points."""
    import warnings
    from bbo import header as bbo_header
    from multitrackpy import markedobjects as mo
    from multitrackpy.session import Session
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        main, rig, result = write_result(tmp, objects=False)

        def write(name, text, form='behaviortracking-object'):
            (tmp / f'a_object_{name}.yml').write_text(f'format: {form}\n' + text)
        write('screen', "coordinate_system: camera_system\nkind: rectangle\npoints:\n  corner0: {coords: [-10, 18, 12]}\n"
                        "  corner1: {coords: [10, 18, 12]}\n  corner2: {coords: [10, 18, 0]}\n")
        write('floor', "coordinate_system: camera_system\nkind: xyplane\npoints:\n  p0: {coords: [-8, -8, -3]}\n"
                       "  p1: {coords: [8, -8, -3]}\n  p2: {coords: [8, 8, -3.0]}\n")
        write('head', "coordinate_system: tracking_leds\nkind: anatomy\nunit: cm\npoints:\n  nose: {coords: [1.6, 0, 1.9]}\n"
                      "  eye_left: {coords: [0.3, 0.6, 1.5]}\n  eye_right: {coords: [0.3, -0.6, 1.5]}\n  ear: {coords: null}\n")
        write('ball', "coordinate_system: camera_system\ntime: dynamic\nfiles: {points: ball.csv}\n", 'multitrackpy-object')  # former name
        (tmp / 'ball.csv').write_text("fridx\tpoint\tx\ty\tz\tnote\n5\tcenter\t1\t2\t3\tgood\n6\tcenter\t2\t2\t3\t-\n"
                                      "6\tedge\t2.5\t2\t3\t-\n")
        write('metres', "coordinate_system: camera_system\nunit: m\npoints:\n  p: {coords: [0.1, 0, 0]}\n")
        write('lost', "points:\n  p: {coords: [0.1, 0, 0]}\n")
        before = {f.name: f.read_bytes() for f in tmp.iterdir()}
        session = Session(main)
        objects = session.marking.objects
        assert sorted(objects) == ['ball', 'floor', 'head', 'screen'] and session.modified == set()
        drawn = [p['xyz'] for p in session.scene.geometry(('object', 'screen'), 'camera_system', 0)]
        assert any(np.any(np.all(np.isclose(xyz, [-10, 18, 0]), axis=-1)) for xyz in drawn)  # with its fourth corner
        assert any('metres' in n and 'are in m' in n for n in session.notes) and any('lost' in n for n in session.notes)
        assert objects['head'].point_names == ['eye_left', 'eye_right', 'nose', 'ear']
        # They define xyplane and anat, and are shown
        assert session.scene.systems() == ['camera_system', 'xyplane', 'tracking_leds', 'anat']
        assert np.allclose(session.scene.fixed['xyplane'].apply([8, -8, -2.0]), [16, 0, 1])
        assert np.allclose(session.scene.points_in('ball', 'camera_system', [5, 6, 7]),
                           [[[1, 2, 3], [np.nan] * 3], [[2, 2, 3], [2.5, 2, 3]], [[np.nan] * 3] * 2], equal_nan=True)
        # They do not depend on the poses, and are not written unless they are changed
        session.correcting.reject(40)
        assert 'head' not in session.modified
        written = [f.name for f in session.save()]
        assert not any('_object_' in f for f in written) and sum('_to_xyplane' in f or '_to_anat' in f for f in written) == 2
        assert all((tmp / name).read_bytes() == text for name, text in before.items() if '_object_' in name)

        # Clicks replace single positions, and only as soon as they give one
        def click(name, point, xyz, fridx, cams):
            for cam in cams:
                session.marking.set_click(name, point, fridx, cam, rig.project_pixels(np.array([xyz], dtype=float))[cam, 0])
        click('ball', 'center', [2, 2, 4], 6, (0, 1))
        click('ball', 'center', [9, 9, 9], 5, (0,))
        click('ball', 'center', [3, 2, 3], 7, (0, 1))
        click('floor', 'p2', [8, 9, -3], 0, (0, 1))
        click('floor', 'p0', [9, 9, 9], 0, (0,))
        click('head', 'ear', result.R[10] @ [0, 1, 1] + result.t[10], 10, (0, 1))
        expected = {'ball': [[[1, 2, 3], [np.nan] * 3], [[2, 2, 4], [2.5, 2, 3]], [[3, 2, 3], [np.nan] * 3]],
                    'floor': [[-8, -8, -3], [8, -8, -3], [8, 9, -3]],
                    'head': [[0.3, 0.6, 1.5], [0.3, -0.6, 1.5], [1.6, 0, 1.9], [0, 1, 1]]}
        session.save()
        for opened in (session, Session(main)):
            for name, points in expected.items():
                assert np.allclose(opened.marking.objects[name].solution['points'], points, atol=0.01, equal_nan=True), name
                assert np.allclose(mo.read_points(tmp / f'a_object_{name}.yml')['points'], points, atol=0.01, equal_nan=True)
        stored = yaml.safe_load((tmp / 'a_object_floor.yml').read_text())
        assert list(stored['points']['p0']) == ['coords'] and stored['points']['p2']['n_views'] == 2
        assert stored['given'] == {'points': {'p2': [8, 8, -3]}}
        opened.marking.remove_click('floor', 'p2')  # back to what the file had
        assert np.allclose(opened.marking.objects['floor'].solution['points'][2], [8, 8, -3])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', bbo_header.GeneratorMismatchWarning)
            for name in ('ball', 'floor', 'head'):
                assert bbo_header.check_header(tmp / f'a_object_{name}.yml', recursive=True), name
        # Other LEDs: all positions follow
        moved = mo.move_given(objects['ball'].given, np.diag([-1.0, -1, 1]), np.array([0, 0, 1.0]))
        assert np.allclose(moved['points']['edge'], [[-2.5, -2, 4]]) and moved['fridx'] is objects['ball'].given['fridx']


def test_importing_with_other_leds(screenshots=None):
    """An anatomy of a recording with slightly other LEDs: aligned, or by tracking again with these LEDs."""
    if not HAVE_GUI:
        return
    import warnings
    from bbo import header as bbo_header
    from multitrackpy import results, tracker
    from multitrackpy.gui import retracking
    from multitrackpy.gui.mainwindow import MainWindow
    from multitrackpy.gui.panels import marking as marking_module
    from multitrackpy.session import CORRECTED, RETRACKED, Session
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    turn, shift = Rotation.from_euler('zyx', [4, -3, 5], degrees=True).as_matrix(), np.array([0.1, -0.2, 0.05])
    noise = np.random.default_rng(1).normal(scale=0.01, size=MODEL.shape)
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as tmp2:
        # The other recording: its LEDs were found independently, so they differ a little, also in coordinate system
        theirs, rig, _ = write_result(tmp)
        there = results.TrackingResult.load(theirs)
        there.R, there.t = there.R @ turn.T, there.t - there.R @ turn.T @ shift
        there.model = objectmodel.ObjectModel((MODEL + noise) @ turn.T + shift, unit='cm')
        there.meta['leds'] = None
        there.save(theirs)
        anatomy = mo.MarkedObject.load(Path(tmp) / 'a_object_anatomy.yml')
        anatomy.save(theirs, rig, there)
        ours, _, true = write_result(tmp2, objects=False)
        before = {f.name: f.read_bytes() for f in Path(tmp2).iterdir()}

        # How the LEDs differ
        comparison = mo.compare_leds(Path(tmp) / 'a_object_anatomy.yml', true)
        text = '\n'.join(comparison.lines('other recording', 'recording here'))
        assert not comparison.identical and len(comparison.pairs) == 8 and 0.003 < comparison.distance.max() < 0.05
        assert '8 in common' in text and 'mean 0.0' in text and 'Only in' not in text and 'rotation by 7' in text, text
        fewer = objectmodel.ObjectModel(MODEL[1:], unit='cm')
        assert 'Only in the old model: led0' in tracker.compare_models(true.model, fewer).lines()
        assert tracker.compare_models(true.model, true.model).identical
        assert not tracker.compare_models(true.model, objectmodel.ObjectModel(MODEL * 2)).fits
        assert mo.compare_leds(Path(tmp) / 'a_object_xyplane.yml', true) is None

        window = MainWindow()
        window.show()
        assert window.open(ours)
        session, marking = window.session, window.work.panels['marking']
        window.set_frame(40)
        question = retracking.ImportQuestion('anatomy', comparison, session.retracking.problem(), marking)
        assert question.retrack.isEnabled() and '8 in common' in question.informativeText()
        if screenshots is not None:
            question.show()
            app.processEvents()
            question.grab().save(str(Path(screenshots) / "10_import.png"))
        question.close()
        questions, answers = [], [None, retracking.ALIGN]
        marking._ask_import = lambda name, leds: (questions.append(name), answers.pop(0))[1]
        file = Path(tmp) / 'a_object_anatomy.yml'
        assert not marking.import_object(file) and not session.marking.objects and not session.modified  # cancelled

        def nose():
            return session.scene.points_in('anatomy', 'camera_system', 40)[0, 2]

        expected = true.R[40] @ [1.6, 0.0, 1.9] + true.t[40]
        assert marking.import_object(file) and np.allclose(nose(), expected, atol=0.06)
        assert questions == ['anatomy'] * 2 and np.array_equal(session.result.model.space_coords, MODEL)
        aligned = session.marking.objects['anatomy'].given['points']['nose']

        # A second object keeps the first one, which is only known by its position: it has to follow the LEDs
        answers = [retracking.RETRACK, retracking.RETRACK]
        session.correcting.reject(50)
        assert 'not saved' in session.retracking.problem()
        session.undo()
        session.modified.discard(CORRECTED)
        original = marking_module.track_again
        marking_module.track_again = lambda *args: False  # cancelled
        assert not marking.import_object(file, 'again') and 'cancelled' in marking.info.text()
        marking_module.track_again = original
        old, summary = session.result, window.session.result.summary()
        assert marking.import_object(file, 'again'), marking.info.text()
        new = session.result
        assert new is not old and np.allclose(new.model.space_coords, there.model.space_coords, atol=1e-6)
        assert np.allclose(session.marking.objects['again'].given['points']['nose'],
                           mo.read_points(file)['points'][2], atol=1e-6)  # as it is
        assert np.allclose(nose(), expected, atol=0.06) and not np.allclose(
            session.marking.objects['anatomy'].given['points']['nose'], aligned, atol=0.05)
        assert np.count_nonzero(np.isfinite(new.t[:, 0])) >= 119 and np.array_equal(new.fridx, old.fridx)
        assert {f.name: f.read_bytes() for f in Path(tmp2).iterdir()} == before  # nothing is written yet
        shown = [np.stack(i.getData(), axis=1) for i in window.video_views[1].overlay.items()
                 if type(i).__name__ == 'ScatterPlotItem']
        leds = rig.project_pixels(new.model.space_coords @ new.R[40].T + new.t[40])[1]
        assert any(xy.shape == leds.shape and np.allclose(xy, leds, atol=1e-3) for xy in shown)
        # Undo and redo: first the object, then the tracking
        assert session.undo() == 'again'
        window.undo()
        assert session.result is old and session.marking.objects['anatomy'].given['points']['nose'] == aligned
        assert old.summary() == summary and np.allclose(nose(), expected, atol=0.06)
        window.undo(redo=True)
        assert session.result is new and session.redo() == 'again' and RETRACKED in session.history.names()
        # Saved: the files belong together, and give the same again
        assert window.save() and not session.modified
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', bbo_header.GeneratorMismatchWarning)
            for name in ('a_object_leds.yml', ours.name, 'a_object_anatomy.yml', 'a_object_again.yml'):
                assert bbo_header.check_header(Path(tmp2) / name, recursive=True), name
        assert not (Path(tmp2) / 'a_corrections.csv').exists()
        again = Session(ours)
        assert again.detections is not None and again.result.meta['calibration'] == './calibration.yml'
        assert again.result.meta['model_replaced']['old_poses_used'] and not again.missing[4:]
        assert np.allclose(again.result.t[40], new.t[40], atol=1e-3)
        assert np.allclose(again.marking.objects['anatomy'].solution['points'], session.marking.objects['anatomy'].solution['points'],
                           atol=1e-3)
        # The same LEDs now: no question any more
        assert marking.import_object(file, 'third') and not answers[1:] and len(questions) == 4
        # LEDs with other names, in another order, and one less: everything that shows them follows
        fewer = objectmodel.ObjectModel(MODEL[[5, 2, 7, 1, 0, 3, 6]], led_names=[f'new{i}' for i in range(7)], unit='cm')
        fewer.save(Path(tmp) / 'fewer.yml')
        session.save()
        assert retracking.track_again(session, Path(tmp) / 'fewer.yml')
        window.work.session_changed()
        assert [r[0] for r in session.correcting.led_table(40)] == fewer.led_names == [
            window.work.panels['correcting'].leds.topLevelItem(k).text(0) for k in range(7)]
        window.set_frame(41)
        window.set_frame(40)
        assert np.allclose(nose(), expected, atol=0.06)
        window.undo()
        assert session.result is new and window.work.panels['correcting'].leds.topLevelItemCount() == 8
        session.save()
        # Not while "Track around" is running
        answers = [retracking.RETRACK]
        window.work.busy = "\"Track around\" is running"
        session.result.model.space_coords[0] += 0.01
        assert not marking.import_object(file, 'fourth') and 'Track around' in marking.info.text()
        session.result.model.space_coords[0] -= 0.01
        window.work.busy = None
        # What goes wrong is said, and changes nothing
        command = [sys.executable, '-c', "import sys; print('Solving poses: 5/10 frames', flush=True); sys.exit('broken')"]
        session.retracking.command =lambda *args: command
        try:
            retracking.track_again(session, file)
            raise AssertionError("no error")
        except ValueError as e:
            assert str(e) == 'broken' and session.result is new
        # Cancelling ends the process
        command[2] = "import time; print('Solving poses: 5/10 frames', flush=True); time.sleep(60)"
        dialogs = []

        def cancel():
            dialogs.append(app.activeModalWidget())
            dialogs[0].reject()

        QtCore.QTimer.singleShot(1500, cancel)
        assert not retracking.track_again(session, file)
        assert dialogs[0].label.text() == "Solving poses: 5 of 10" and dialogs[0].process._process.poll() is not None
        session.modified.clear()
        window.close()
        app.processEvents()


def test_tools_in_the_window(screenshots=None):
    """Dragging clicks, lens, scene list, remembered settings, and picking in the 3d view."""
    if not HAVE_GUI:
        print("GUI packages are not installed: skipped")
        return
    from PySide6 import QtGui, QtTest
    from multitrackpy import scene as sc
    from multitrackpy.gui import view3d
    from multitrackpy.gui.mainwindow import MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as tmp:
        main, rig, result = write_result(tmp)
        settings = QtCore.QSettings(str(Path(tmp) / 'settings.ini'), QtCore.QSettings.IniFormat)
        window = MainWindow(settings)
        window.show()
        assert window.open(main) and window.recent_menu.isEnabled()
        app.processEvents()
        session, marking, view = window.session, window.work.panels['marking'], window.video_views[0]
        window.set_frame(40)
        rng = np.random.default_rng(0)
        view.set_image(view.frame, rng.integers(0, 255, (1080, 1440), dtype=np.uint8))
        app.processEvents()

        def mouse(kind, xy, buttons):
            viewport = view.graphics.viewport()
            pos = view.graphics.mapFromScene(view.box.mapViewToScene(QtCore.QPointF(*xy)))
            button = QtCore.Qt.NoButton if kind == QtCore.QEvent.MouseMove else QtCore.Qt.LeftButton
            app.sendEvent(viewport, QtGui.QMouseEvent(kind, QtCore.QPointF(pos), viewport.mapToGlobal(QtCore.QPointF(pos)),
                                                      button, buttons, QtCore.Qt.NoModifier))
            QtTest.QTest.qWait(30)

        def drag(start, end):
            left, none = QtCore.Qt.LeftButton, QtCore.Qt.NoButton
            mouse(QtCore.QEvent.MouseMove, start, none)
            mouse(QtCore.QEvent.MouseButtonPress, start, left)
            for k in (0.3, 0.6, 1.0):
                mouse(QtCore.QEvent.MouseMove, np.add(start, np.multiply(np.subtract(end, start), k)), left)
            visible = view.lens.isVisible()
            mouse(QtCore.QEvent.MouseButtonRelease, end, left)
            return visible

        # With real mouse events: a click of the marked object moves, and the image does not
        marking.select('xyplane', 'p2')
        marking.mark.setChecked(True)
        (point,), (start,), _ = (v[:1] for v in session.marking.clicks_in_view('xyplane', 40, 0))
        before, n_clicks = view.box.viewRange(), len(session.marking.objects['xyplane'].click_point)
        assert point == 0 and drag(start, start + [80, 60])  # the lens shows meanwhile
        assert not view.lens.isVisible() and view.box.viewRange() == before and marking.current_point() == 'p0'
        obj = session.marking.objects['xyplane']
        moved = obj.click_xy[(obj.click_point == 0) & (obj.click_camera == 0)]
        assert len(obj.click_point) == n_clicks and np.abs(moved - (start + [80, 60])).max() < 4
        window.undo()
        assert np.allclose(session.marking.clicks_in_view('xyplane', 40, 0)[1][0], start)
        window.undo(redo=True)
        assert np.abs(session.marking.clicks_in_view('xyplane', 40, 0)[1] - start).max(axis=1).min() > 50
        window.undo()
        # Next to it, the image is moved
        assert not drag(start + [200, 0], start + [260, 0]) and view.box.viewRange() != before
        # A marked LED, dragged onto a blob
        window.work.panels['correcting'].mark.setChecked(True)
        view.fit()
        blob, widths = session.blobs(40, 0)[0], (window.docks['frame'].width(), window.views.width())
        window.work.panels['correcting'].click(40, 0, *(blob + [60, 60]), tolerance=1)
        app.processEvents()
        assert 'not enough' in window.work.panels['frame'].text.text()  # a long line, which must not push the views away
        assert (window.docks['frame'].width(), window.views.width()) == widths
        drag(blob + [60, 60], blob + 2)
        assert np.allclose(session.correcting.led_marks(40, 0)[0][1], blob)
        window.undo(), window.undo()
        # Lens
        window.lens_action.setChecked(True)
        mouse(QtCore.QEvent.MouseMove, (700, 500), QtCore.Qt.NoButton)
        assert view.lens.isVisible() and not view.lens.pixmap().isNull()
        view.lens.show_at(view.image, view.tone.tone, 255, 0.0, 0.0)  # at the corner of the image
        if screenshots is not None:
            window.grab().save(str(Path(screenshots) / "7_tools.png"))

        # Scene list: an icon that is on can be seen on a selected row, too (it has the colour of the background)
        tree, display = window.work.panels['scene'].list, window.work.display
        icon, highlight = tree._icons[('3d', True)], tree.palette().highlight().color().rgb()
        for mode, same in ((QtGui.QIcon.Normal, True), (QtGui.QIcon.Selected, False)):
            image = icon.pixmap(18, 18, mode).toImage()
            colors = {image.pixel(x, y) for x in range(image.width()) for y in range(image.height())}
            assert (highlight in colors) == same
        # Press on an icon and drag down
        keys = [(sc.SYSTEM, 'camera_system'), (sc.SYSTEM, 'xyplane'), (sc.SYSTEM, 'tracking_leds'), (sc.SYSTEM, 'anat')]
        window.resizeDocks([window.docks['scene'], window.docks['marking']], [600, 150], QtCore.Qt.Vertical)
        app.processEvents()
        tree.scrollToItem(tree._rows[keys[0]], QtWidgets.QAbstractItemView.PositionAtTop)
        at = [QtCore.QPoint(tree.columnViewportPosition(2) + 10, tree.visualItemRect(tree._rows[k]).center().y()) for k in keys]
        assert not any(display.is_shown(k, 'video') for k in keys)
        QtTest.QTest.mousePress(tree.viewport(), QtCore.Qt.LeftButton, pos=at[0])
        for pos in at[1:3]:
            app.sendEvent(tree.viewport(), QtGui.QMouseEvent(
                QtCore.QEvent.MouseMove, QtCore.QPointF(pos), tree.viewport().mapToGlobal(QtCore.QPointF(pos)),
                QtCore.Qt.NoButton, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier))
        QtTest.QTest.mouseRelease(tree.viewport(), QtCore.Qt.LeftButton, pos=at[2])
        assert [display.is_shown(k, 'video') for k in keys] == [True, True, True, False]
        QtTest.QTest.mouseClick(tree.viewport(), QtCore.Qt.LeftButton, pos=at[0])
        assert [display.is_shown(k, 'video') for k in keys] == [False, True, True, False]

        # Import and removal through the panel
        assert not marking.import_object(Path(tmp) / 'a_object_xyplane.yml') and 'already' in marking.info.text()
        assert marking.import_object(Path(tmp) / 'a_object_xyplane.yml', 'copy') and marking.current_object() == 'copy'
        assert (sc.OBJECT, 'copy') in tree._rows and 'imported' in marking.info.text()
        marking.remove_object()  # has no files: no question
        assert (sc.OBJECT, 'copy') not in tree._rows and marking.current_object() is not None
        session.modified.clear()

        # Picking in the 3d view
        if view3d.available() is None:
            import pyvista as pv
            view_3d = window.views_3d[0]
            view_3d.plotter.close()
            view_3d.plotter = pv.Plotter(off_screen=True, window_size=(900, 700))
            view_3d._drawn, view_3d._first = {}, True
            display.set_shown(('object_trajectory', 'leds'), '3d', True)
            view_3d.plotter.screenshot(None, return_img=True)
            base = view_3d.base.currentText()
            xyz = session.scene.geometry((sc.OBJECT, 'xyplane'), base, 40)[0]['xyz']
            renderer = view_3d.plotter.renderer
            for k, (x, y) in enumerate(view_3d._on_screen(xyz)):  # the same as VTK itself
                renderer.SetWorldPoint(*xyz[k], 1.0)
                renderer.WorldToDisplay()
                assert np.allclose(renderer.GetDisplayPoint()[:2], (x * 900, (1 - y) * 700), atol=1)
                assert view_3d.pick(x + 0.003, y) == ('point', 'xyplane', f'p{k}')
            path = session.scene.geometry(('object_trajectory', 'leds'), base, 40)[0]
            found = [view_3d.pick(x, y, 0.002) for x, y in view_3d._on_screen(path['xyz'][20:30])]
            frames = [f[1] for f in found if f is not None and f[0] == 'frame']
            assert len(frames) >= 5 and len(set(frames) & set(range(20, 30))) >= 5
            assert view_3d.pick(0.01, 0.01) is None
            widget = QtWidgets.QWidget()
            widget.resize(900, 700)

            def click(x, y):
                pos = QtCore.QPointF(900 * x, 700 * y)
                for kind in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.MouseButtonRelease):
                    view_3d.eventFilter(widget, QtGui.QMouseEvent(kind, pos, pos, QtCore.Qt.LeftButton,
                                                                  QtCore.Qt.LeftButton, QtCore.Qt.NoModifier))
                app.processEvents()

            click(*view_3d._on_screen(xyz)[3])
            assert marking.current_object() == 'xyplane' and marking.current_point() == 'p3'
            window.work.pick('leds', 'led4')
            assert window.work.panels['correcting'].current_led() == 'led4'
            picked = [(at, view_3d.pick(*at, 12 / 700)) for at in view_3d._on_screen(path['xyz'][60:])]
            at, (_, fridx) = next((at, hit) for at, hit in picked if hit is not None and hit[0] == 'frame')
            click(*at)
            assert window.work.fridx == fridx >= 50

        # Settings: the arrangement of the views is there again, if that is chosen
        assert not window.remember_action.isChecked()
        window.remember_action.setChecked(True)
        window.views.dock_of(window.video_views[3]).close()
        app.processEvents()
        docks = window.views.docks
        window.views.splitDockWidget(docks[2], docks[0], QtCore.Qt.Vertical)  # camera 1 below camera 3
        docks[1].setFloating(True)
        app.processEvents()

        def arrangement(window):
            docks = window.views.docks
            below = docks[0].x() == docks[2].x() and docks[0].y() > docks[2].y()
            return below, [dock.isFloating() for dock in docks], [dock.isHidden() for dock in docks]

        arranged = (True, [False, True, False, False, False], [False, False, False, True, False])
        assert arrangement(window) == arranged
        window.close()
        app.processEvents()
        settings.sync()
        window = MainWindow(QtCore.QSettings(str(Path(tmp) / 'settings.ini'), QtCore.QSettings.IniFormat))
        window.show()
        assert window.lens_action.isChecked() and window.memory.recent() == [str(main)]
        assert window.open(window.memory.recent()[0])
        app.processEvents()
        assert [v.i_cam for v in window.video_views] == [0, 1, 2, 3] and arrangement(window) == arranged
        assert window.video_views[0].lens_on
        # Not chosen: kept for the next result, but the program starts with the standard arrangement
        window.remember_action.setChecked(False)
        assert window.open(main)
        app.processEvents()
        assert arrangement(window) == arranged
        window.close()
        app.processEvents()
        window.memory.settings.sync()
        window = MainWindow(QtCore.QSettings(str(Path(tmp) / 'settings.ini'), QtCore.QSettings.IniFormat))
        stored = window.memory.settings.allKeys()
        assert 'recent' in stored and not {'geometry', 'state', 'panel_timeline', 'docks_4'} & set(stored)
        window.show()
        assert not window.remember_action.isChecked() and window.open(main) and len(window.video_views) == 4
        assert not any(dock.isFloating() for dock in window.views.docks)
        # Settings that cannot be read do not keep a result from opening
        window.remember_action.setChecked(True)
        window.close()
        app.processEvents()
        window.memory.settings.setValue('docks_4', 'nonsense'), window.memory.settings.setValue('recent', '3')
        window.memory.settings.sync()
        window = MainWindow(QtCore.QSettings(str(Path(tmp) / 'settings.ini'), QtCore.QSettings.IniFormat))
        assert window.remember_action.isChecked() and window.memory._kept['docks_4'] == 'nonsense'
        assert window.memory.recent() == [] and window.open(main) and len(window.video_views) == 4
        window.close()
        app.processEvents()


def test_tone():
    if not HAVE_GUI:
        return
    from multitrackpy.gui.tone import Tone, ToneControl
    ramp = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert Tone().apply(ramp) is ramp  # nothing to do, nothing copied
    shown = Tone(20, 60).apply(ramp).ravel()
    assert shown[0] == shown[20] == 0 and shown[40] == 128 and shown[60] == shown[200] == 255
    bright = Tone(gamma=2).apply(ramp).ravel()
    assert bright[0] == 0 and bright[255] == 255 and bright[64] == 128 and np.all(np.diff(bright.astype(int)) >= 0)
    # Other types, and colour
    assert np.abs(Tone(80, 240, 2).apply(ramp.astype(np.uint16) * 4, full=1020).astype(int)
                  - Tone(20, 60, 2).apply(ramp)).max() <= 1
    assert Tone(2, 100).apply(np.stack([ramp] * 3, axis=-1)).shape == (16, 16, 3)
    assert Tone(3.2, 3.6).apply(np.array([3.2, 3.4, 3.6], dtype=np.float32)).tolist() == [0, 128, 255]  # averages
    dark = np.random.default_rng(0).integers(10, 21, (400, 400), dtype=np.uint8)
    dark[:20, :20] = 255  # LEDs
    auto = Tone.auto(dark, gamma=1.5)
    assert (auto.low, auto.high, auto.gamma) == (10, 20, 1.5)
    assert np.isclose(Tone.auto(np.zeros((9, 9))).high, 0.1) and Tone(gamma=0).gamma == 0.25
    # The controls: limits take each other along, dark values have finer steps
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    control = ToneControl()
    control.changed.connect(control.set_tone)
    assert control.text() == 'Range'
    control.boxes['high'].setValue(30)
    control.boxes['low'].setValue(12.5)
    assert control.tone == Tone(12.5, 30) and control.text() == 'Range 12.5 - 30'
    control.boxes['low'].setValue(50)
    assert control.tone.low == 50 and np.isclose(control.tone.high, 50.1)
    control.boxes['high'].setValue(8)
    assert control.tone.high == 8 and np.isclose(control.tone.low, 7.9)
    control.sliders['high'].setValue(500)
    assert np.isclose(control.tone.high, 255 / 4)
    control.sliders['high'].setValue(1000), control.sliders['low'].setValue(1000)
    assert control.tone.limits()[1] <= 255.01 and control.tone.low < 255
    app.processEvents()


def test_player():
    """Which frames are shown when, with a clock that is set by hand."""
    if not HAVE_GUI:
        return
    from multitrackpy.gui.player import AHEAD, Player
    app = QtCore.QCoreApplication.instance() or QtWidgets.QApplication([])

    def play(rate, reading, last=100, seconds=1.0, jump=None, readers=1, drawing=0.0):
        """reading, drawing: seconds per frame. Returns [(time, frame)] of what was shown."""
        now, shown, asked, due = [0.0], [], [], [None]
        free = [0.0] * readers  # when each reader has finished

        def ask(fridx):
            k = int(np.argmin(free))
            free[k] = max(free[k], now[0]) + reading
            asked.append((free[k], fridx))

        def show(fridx):
            shown.append((now[0], fridx))
            now[0] += drawing

        player = Player(clock=lambda: now[0])
        player.rate = rate
        player.load.connect(ask)
        player.show.connect(show)
        player.start(0, last)
        while player.playing and now[0] < seconds:
            assert len(player.planned) <= AHEAD
            if not player._timer.isActive():
                due[0] = None
            elif due[0] is None:
                due[0] = now[0] + player._timer.interval() / 1000
            read = min(asked, default=(np.inf, -1))
            if due[0] is not None and due[0] <= read[0]:
                now[0], due[0] = max(now[0], due[0]), None
                player._timer.stop()
                player._show()
            else:
                asked.remove(read)
                now[0] = max(now[0], read[0])
                player.loaded(read[1])
            if jump is not None and now[0] > 0.5:
                asked.clear()
                player.moved(jump)
                jump, due[0] = None, None
        assert player.playing == (now[0] >= seconds)
        player.stop()
        return shown

    # Reading is fast enough: every frame, in time
    shown = play(25, 0.01)
    assert [f for _, f in shown] == list(range(1, len(shown) + 1)) and len(shown) in (24, 25)
    assert max(abs(t - 0.01 - f / 25) for t, f in shown) < 0.003
    # It is not: frames are left out, and the speed is right nevertheless, after a moment to find out how many
    shown = play(100, 0.05, last=1000, seconds=3.0)
    late = [t - 0.05 - f / 100 for t, f in shown]
    assert len(shown) >= 50 and max(map(abs, late)) < 0.2 and max(map(abs, late[15:])) < 0.04, late
    # Every frame, whatever it takes
    shown = play(None, 0.05)
    assert [f for _, f in shown] == list(range(1, len(shown) + 1)) and len(shown) >= 18
    # Reading goes on while a frame is drawn, and several readers wait at the same time
    shown = play(None, 0.05, drawing=0.02, readers=3)
    assert [f for _, f in shown] == list(range(1, len(shown) + 1)) and len(shown) >= 40, len(shown)
    shown = [f for _, f in play(25, 0.08, readers=3)]  # one reader could not do that
    assert shown[3:] == list(range(shown[3], shown[3] + len(shown) - 3)) and len(shown) >= 21 and shown[3] <= 6, shown
    # It ends with the last frame
    assert [f for _, f in play(25, 0.01, last=3)] == [1, 2, 3] and play(1000, 0.05, last=70)[-1][1] == 70
    # Another place is chosen meanwhile: goes on from there
    frames = [f for _, f in play(25, 0.01, jump=60)]
    k = frames.index(61)
    assert frames[:k] == list(range(1, k + 1)) and frames[k:] == list(range(61, 61 + len(frames) - k)) and k < 15


def wait(milliseconds):
    """Runs the event loop. (QTest.qWait keeps the GIL, so that the threads that read the videos stand still.)"""
    loop = QtCore.QEventLoop()
    QtCore.QTimer.singleShot(milliseconds, loop.quit)
    loop.exec()


def test_playing_and_rectangles_in_the_window(screenshots=None):
    """With videos that a fake reader makes up."""
    if not HAVE_GUI:
        print("GUI packages are not installed: skipped")
        return
    import time
    from PySide6 import QtGui
    from multitrackpy import detection, scene as sc
    from multitrackpy.gui.mainwindow import MainWindow, PLAY_RATES
    from multitrackpy.session import Session
    from multitrackpy.gui.tone import Tone
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    read, cameras = [], []  # frames; names of the videos they are from

    class FakeReader:  # the brightness says which frame it is
        def __init__(self, video):
            self.name = Path(str(video)).stem

        def __len__(self):
            return 400

        def get_data(self, frame):
            time.sleep(0.005)
            read.append(frame)
            cameras.append(self.name)
            return np.full((1080, 1440), frame % 250, dtype=np.uint8)

        def close(self):
            pass

    original, detection.open_reader = detection.open_reader, FakeReader
    try:
        with tempfile.TemporaryDirectory() as tmp:
            main, rig, result = write_result(tmp, objects=False)
            for i in range(4):
                (Path(tmp) / f'cam{i + 1}.ccv').write_bytes(b'x')
            settings = QtCore.QSettings(str(Path(tmp) / 'settings.ini'), QtCore.QSettings.IniFormat)
            window = MainWindow(settings)
            window.show()
            assert window.open(main) and window.session.video_found == [True] * 4
            window.set_frame(20)
            wait(200)
            for view in window.views_3d[:]:  # cannot draw without OpenGL
                window.views.dock_of(view).close()
            shown = []  # at every change of the frame: whether all images are those of this frame
            window.player.show.connect(lambda fridx: shown.append(
                (fridx, [int(v.image[0, 0]) for v in window.video_views])))

            window.rate_box.setCurrentIndex(PLAY_RATES.index(None))
            window.play_action.trigger()
            assert window.player.playing and window.play_action.text() == "&Stop"
            start = time.perf_counter()
            from multitrackpy.gui.benchmark import _Updates
            updates = _Updates(window)
            wait(1000)
            # The window is sent to the screen once per frame: each time may have to wait for the screen
            assert updates.n <= 1.2 * len(shown) + 3, (updates.n, len(shown))
            window.removeEventFilter(updates)
            assert 'images/s' in window.rate_label.text()
            window.play_action.trigger()
            print(f"  playing every frame: {len(shown) / (time.perf_counter() - start):.0f} images/s in 4 views")
            assert not window.player.playing and window.work.fridx == 20 + len(shown) and len(shown) > 5
            assert [f for f, _ in shown] == list(range(21, 21 + len(shown)))
            assert all(values == [fridx % 250] * 4 for fridx, values in shown)  # images and overlays change together
            assert max(read.count(frame) for frame in set(read)) <= 4  # once per camera: no image is read twice
            wait(100)
            assert window.work.fridx == shown[-1][0]
            # With a speed; jumping meanwhile, another view, and stepping, which pauses
            window.rate_box.setCurrentIndex(PLAY_RATES.index(1000))
            shown.clear()
            window.play_action.trigger()
            wait(150)
            window.work.panels['timeline'].choose(100)
            window.add_video_view(1)
            wait(1200)
            assert not window.player.playing and window.work.fridx == 399 and max(f for f, _ in shown) == 399  # the end
            window.set_frame(10)
            window.rate_box.setCurrentIndex(PLAY_RATES.index(5))
            window.play_action.trigger()
            wait(100)
            window.step(1)
            assert not window.player.playing and window.work.fridx == 11
            window.set_frame(40)
            wait(200)

            # Only cameras with a view on the screen are read; a view that comes back has the current frame
            views, docks = window.video_views, window.views
            for view in (views[0], views[2], views[1]):  # camera 2 has a second view
                docks.dock_of(view).hide()
            wait(50)
            cameras.clear()
            window.rate_box.setCurrentIndex(PLAY_RATES.index(None))
            window.play_action.trigger()
            wait(300)
            window.play_action.trigger()
            window.set_frame(300)
            wait(100)
            assert set(cameras) == {'cam2', 'cam4'} and views[0].image[0, 0] == 40
            for view in (views[0], views[2], views[1]):
                docks.dock_of(view).show()
            wait(200)
            assert all(view.fridx == 300 and view.image[0, 0] == 50 for view in views)
            window.set_frame(40)
            wait(200)

            # Averages, in all views of a camera, while others show their frames
            views[1].average.number.setValue(50)
            views[1].average._start(False)
            assert 'averaging 50 frames' in views[4].message.toPlainText()
            wait(1200)
            frames = np.linspace(0, 399, 50).round().astype(int)
            for view in (views[1], views[4]):
                assert np.isclose(view.image[0, 0], np.mean(frames % 250), atol=1e-3)
                assert view.message.toPlainText() == 'average of 50 frames of the recording'
            cameras.clear()
            window.set_frame(41)
            wait(200)
            assert set(cameras) <= {'cam1', 'cam3', 'cam4'} and views[0].image[0, 0] == 41
            assert np.isclose(views[1].image[0, 0], np.mean(frames % 250), atol=1e-3)
            views[1].average.ended.emit(False)
            wait(200)
            assert views[1].image[0, 0] == views[4].image[0, 0] == 41 and views[1].message.toPlainText() == ''
            window.reading.averages.start(0, 11, around=True, every=True)
            wait(600)
            assert all(np.isclose(view.image[0, 0], 41) and 'around time 41' in view.message.toPlainText() for view in views)
            window.reading.averages.start(0, 5000)  # takes long: ended before it is there
            wait(100)
            window.reading.averages.end(0, every=True)
            window.set_frame(40)
            wait(300)
            assert window.reading.averages.shown == {} and all(view.image[0, 0] == 40 for view in views)

            # Range and gamma: per camera, in all of its views
            def grey(view):
                view.image_item.render()
                return QtGui.QColor(view.image_item.qimage.pixel(0, 0)).red()

            views[1].tone.boxes['high'].setValue(80)
            assert views[1].tone.tone == Tone(0, 80) and views[4].i_cam == 1 and views[4].tone.tone == Tone(0, 80)
            assert views[0].tone.tone == Tone() and grey(views[4]) == 128
            assert views[4].tone.text() == 'Range 0 - 80' and grey(views[0]) == 40
            views[4].tone.boxes['gamma'].setValue(2)
            assert views[1].tone.tone == Tone(0, 80, 2) and grey(views[1]) == 180
            views[0].tone.autoWanted.emit()
            assert views[0].tone.tone.low == 40
            views[1].tone.forAll.emit()
            assert all(view.tone.tone == Tone(0, 80, 2) for view in views)
            views[2].tone.changed.emit(Tone())
            if screenshots is not None:
                views[0].tone.menu().actions()[0].defaultWidget().grab().save(str(Path(screenshots) / "9_tone.png"))

            # A rectangle: complete with three corners
            session, marking = window.session, window.work.panels['marking']
            screen = np.array([[-6, -5, -2.0], [6, -5, -2], [6, 4, -2], [-6, 4, -2]])
            marking.object_created(session.marking.add_object('screen', kind='rectangle'))
            assert 'at least 3' in marking.info.text() and marking.current_point() == 'corner0'
            for p in screen[:3]:
                for i_cam in (0, 1, 2):
                    marking.click(40, i_cam, *rig.project_pixels(p[None])[i_cam, 0])
                marking.select_next()
            assert marking.current_point() == 'corner3' and '12.00 × 9.00 cm' in marking.info.text()
            assert 'missing corner' in marking.info.text()
            polygon = session.scene.geometry((sc.OBJECT, 'screen'), 'camera_system', 40)[1]['xyz']
            assert np.allclose(polygon, screen, atol=0.01)
            for i_cam in (0, 1, 2):
                marking.click(40, i_cam, *rig.project_pixels(screen[3:] + [[0.4, 0, 0]])[i_cam, 0])
            assert 'off by up to 0.1' in marking.info.text(), marking.info.text()
            if screenshots is not None:
                app.processEvents()
                window.grab().save(str(Path(screenshots) / "10_rectangle.png"))
            assert 'corner0' in marking.session.marking.objects['screen'].point_names
            marking.select('screen', 'corner0')
            marking.remove_point()
            assert 'needs the point corner0' in marking.info.text()
            assert window.save()
            stored = yaml.safe_load(naming.object_file(Path(tmp) / 'a', 'screen').read_text())['rectangle']
            assert list(stored) == ['corners'] and np.shape(stored['corners']) == (4, 3)
            again = Session(main).marking.objects['screen']
            assert np.allclose(fit_rectangle(again.solution['points'][:4]).corners, stored['corners'], atol=2e-3)
            # Range and gamma: kept for the next result, and for the next start only if that is chosen
            def started_again():
                window.close()
                app.processEvents()
                window.memory.settings.sync()
                again = MainWindow(QtCore.QSettings(str(Path(tmp) / 'settings.ini'), QtCore.QSettings.IniFormat))
                again.show()
                assert again.player.rate is None and again.open(main)
                return again, [again.work.display.tone(i) for i in range(4)]

            tones = [Tone(0, 80, 2), Tone(0, 80, 2), Tone(), Tone(0, 80, 2)]
            assert not window.remember_ranges_action.isChecked() and window.open(main)
            assert [window.work.display.tone(i) for i in range(4)] == tones
            window.remember_ranges_action.setChecked(True)
            window, found = started_again()
            assert found == tones and window.video_views[0].tone.tone == tones[0]
            assert window.remember_ranges_action.isChecked() and not window.remember_action.isChecked()
            window.remember_ranges_action.setChecked(False)
            window, found = started_again()
            assert found == [Tone()] * 4 and 'ranges_4' not in window.memory.settings.allKeys()
            window.play_action.trigger()
            window.close()  # while it plays
            app.processEvents()
    finally:
        detection.open_reader = original


def test_benchmark():
    """multitrackpy-gui RESULT --benchmark, with videos that are made up."""
    if not HAVE_GUI:
        return
    import contextlib
    import io
    from multitrackpy import detection
    from multitrackpy.gui import benchmark
    from multitrackpy.gui.mainwindow import MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    class FakeReader:
        def __init__(self, video):
            pass

        def get_data(self, frame):
            return np.zeros((1080, 1440), dtype=np.uint8)

        def close(self):
            pass

    kept = detection.open_reader, benchmark.SECONDS
    detection.open_reader, benchmark.SECONDS = FakeReader, 0.3
    try:
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as printed:
            main, _, _ = write_result(tmp)
            for i in range(4):
                (Path(tmp) / f'cam{i + 1}.ccv').write_bytes(b'x')
            window = MainWindow()
            window.show()
            assert window.open(main)
            app.processEvents()
            n_3d = len(window.views_3d)
            benchmark.Benchmark(window).run()
            window.close()
            app.processEvents()
    finally:
        detection.open_reader, benchmark.SECONDS = kept
    lines = printed.getvalue().splitlines()
    assert '4 videos' in lines[0] and len(lines) == (9 if n_3d else 6), lines
    assert all('images/s' in line or 'ms per image' in line for line in lines[1:]), lines
    assert all('computing' in line for line in lines if 'CPU' in line), lines


def test_locations():
    """Looking for files that were moved, without the GUI."""
    from multitrackpy import locations
    with tempfile.TemporaryDirectory() as tmp:
        new = Path(tmp) / 'mnt' / 'lab'
        for file in ('rec1/cam1/video.ccv', 'rec1/cam2/video.ccv', 'rec2/video.ccv', 'flat/a.ccv'):
            (new / file).parent.mkdir(parents=True, exist_ok=True)
            (new / file).write_text(file)
        missing = [Path('/old/share/rec1/cam1/video.ccv'), Path('/old/share/rec1/cam2/video.ccv')]
        # Any folder on the way gives the widest move, which then holds for the other recordings as well
        for folder in (new, new / 'rec1', new / 'rec1' / 'cam2'):
            moves = locations.search(missing, folder)
            assert moves == [('/old/share', str(new))], (folder, moves)
        assert locations.moved('/old/share/rec2/video.ccv', moves) == new / 'rec2/video.ccv'
        assert locations.moved('/old/share/rec3/video.ccv', moves) is None
        assert locations.moved('/old/shared/rec2/video.ccv', moves) is None
        assert locations.moved('/old/share/rec2/video.ccv', moves, lambda f: f.stat().st_size == 1) is None
        # Two files for which only one of the same name is there, in a folder that says nothing: not guessed
        assert locations.search(missing, new / 'rec2') == []
        assert locations.search(['/x/y/a.ccv'], new / 'flat') == [('/x/y', str(new / 'flat'))]
        assert locations.search(missing, Path(tmp) / 'nothing') == []


def test_locating_files_in_the_window(screenshots=None):
    """A result whose other files are not at their recorded place."""
    if not HAVE_GUI:
        print("GUI packages are not installed: skipped")
        return
    from multitrackpy import results
    from multitrackpy.locations import FilesMissing
    from multitrackpy.gui.mainwindow import MainWindow
    from multitrackpy.session import Session
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / 'results').mkdir()
        main, rig, _ = write_result(tmp / 'results')
        old, new = tmp / 'old' / 'rec', tmp / 'new' / 'rec'
        new.mkdir(parents=True)
        result = results.TrackingResult.load(main)
        for key, name in (('calibration', 'calibration.yml'), ('detections', 'a_detections.h5')):
            (main.parent / name).rename(new / name)
            result.meta[key] = result.header[f'dep-file_{key}'] = str(old / name)
        result.meta['videos'] = [str(old / f'cam{i + 1}.ccv') for i in range(4)]
        for i in range(4):
            (new / f'cam{i + 1}.ccv').write_bytes(b'x' * (i + 1))
            result.header[f'dep-size_video{i}'] = '3' if i == 3 else str(i + 1)  # camera 4: another file
        result.save(main)
        try:
            Session(main)
            raise AssertionError("no error without calibration")
        except FilesMissing as e:
            assert e.files == [old / 'calibration.yml']

        settings = QtCore.QSettings(str(tmp / 'settings.ini'), QtCore.QSettings.IniFormat)
        window = MainWindow(settings)
        window.show()
        # The calibration is asked for: a wrong folder, then giving up
        answers = [str(tmp), '']
        texts = []
        window._ask_folder = lambda text, title: (texts.append(text), answers.pop(0))[1]
        assert not window.open(main) and window.session is None and window.memory.moves == [] and answers == []
        assert str(old / 'calibration.yml') in texts[0] and 'Not found in' in texts[1]
        # Another file of the same name is not taken
        (tmp / 'wrong').mkdir()
        (tmp / 'wrong' / 'calibration.yml').write_text('calibs: []')
        answers = [str(tmp / 'wrong'), str(tmp / 'new')]
        assert window.open(main) and window.memory.moves == [(str(tmp / 'old'), str(tmp / 'new'))]
        session = window.session
        assert session.detections is not None and session.video_found == [True, True, True, False]
        assert session.missing == [old / 'cam4.ccv'] and window.locate_action.isEnabled()
        assert not window.work.panels['frame'].locate.isHidden()
        # The video of another size is not taken; then the right one
        window.set_frame(33)
        assert not window.locate(tmp / 'new') and 'not the same files' in window.work.panels['frame'].notes.text() and window.session is session
        (tmp / 'other').mkdir()
        (tmp / 'other' / 'cam4.ccv').write_bytes(b'xxx')
        answers = [str(tmp / 'other')]
        window.locate_dialog()
        assert window.session.video_found == [True] * 4 and window.session.missing == [] and window.work.fridx == 33
        assert window.work.panels['frame'].locate.isHidden() and not window.locate_action.isEnabled() and window.work.panels['frame'].notes.isHidden()
        # What is marked is stored as usual
        window.session.marking.set_option('anatomy', 'mouse')
        assert window.save() and Session(main, window.memory.moves).marking.options['anatomy'] == ('mouse', 40.0)
        window.close()
        app.processEvents()
        settings.sync()
        # The next time, nothing is asked
        window = MainWindow(QtCore.QSettings(str(tmp / 'settings.ini'), QtCore.QSettings.IniFormat))
        window._ask_folder = None
        assert len(window.memory.moves) == 2 and window.open(main) and window.session.missing == []
        window.close()
        app.processEvents()


def test_dragging_a_dock_out():
    """A dock gets its frame when the drag has ended. On Wayland, Qt waits for that while it handles a mouse event, and
    then misses the release of the button."""
    if not HAVE_GUI:
        return
    from PySide6 import QtTest
    from multitrackpy.gui.docks import ViewRegion
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    for by_desktop in (True, False):
        region = ViewRegion()
        region.resize(800, 600)
        for name in 'abc':
            region.add_view(QtWidgets.QLabel(name), name)
        region.tile()
        region.show()
        wait(50)
        dock, during = region.docks[2], []

        def has_frame():
            return not dock.windowFlags() & QtCore.Qt.FramelessWindowHint

        def drag(floating):
            dock.setWindowFlags(QtCore.Qt.Tool | QtCore.Qt.FramelessWindowHint)  # as some desktops do
            dock.show()
            if by_desktop:
                wait(400)
            during.append(has_frame())

        dock.topLevelChanged.connect(drag, QtCore.Qt.SingleShotConnection)
        start = dock.mapTo(region, QtCore.QPoint(40, 8))
        QtTest.QTest.mousePress(region.windowHandle(), QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, start)
        for k in (5, 3000):  # not above the region, where it would be docked again
            QtTest.QTest.mouseMove(region.windowHandle(), start + QtCore.QPoint(k, k))
        assert during == [False] and dock.isFloating(), (during, dock.isFloating())
        wait(400)
        if by_desktop:  # it has ended, without a release
            assert QtWidgets.QWidget.mouseGrabber() is None and has_frame()
        else:
            assert QtWidgets.QWidget.mouseGrabber() is dock and not has_frame()
        QtTest.QTest.mouseRelease(region.windowHandle(), QtCore.Qt.LeftButton, QtCore.Qt.NoModifier,
                                  start + QtCore.QPoint(3000, 3000))
        wait(400)
        assert QtWidgets.QWidget.mouseGrabber() is None and has_frame() and dock.isFloating() and dock.isVisible()
        region.close_all()
        region.close()
        app.processEvents()


def test_time_field():
    """The field shows and takes times; cameras 2 to 4 started early here, so they begin below zero."""
    if not HAVE_GUI:
        return
    from dataclasses import replace
    from PySide6 import QtCore, QtTest, QtWidgets
    from multitrackpy.gui.mainwindow import MainWindow
    from multitrackpy.results import TrackingResult
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as tmp:
        main, _, _ = write_result(tmp, n_frames=30, objects=False)
        result = TrackingResult.load(main)
        replace(result, times=result.fridx - 5.0, meta={**result.meta, 'frame_offsets': [0, -5, -5, -5]}).save(main)
        window = MainWindow()
        window.show()
        assert window.open(main)
        app.processEvents()
        box, views = window.frame_box, window.video_views
        window.set_frame(2)
        assert box.text() == '-3' and [v.frame_label.text() for v in views] == ['no frame'] + ['frame 2'] * 3

        def type_in(text):
            box.setFocus()
            box.selectAll()
            QtTest.QTest.keyClicks(box, text)
            QtTest.QTest.keyClick(box, QtCore.Qt.Key_Return)
            return window.work.fridx, box.text(), [v.frame for v in views]

        assert type_in('12.3') == (17, '12', [12, 17, 17, 17])  # the closest one
        assert type_in('-4') == (1, '-4', [-1, 1, 1, 1])
        window.step(10)
        assert box.text() == '6'
        axis = window.work.panels['timeline'].strip_plot.getAxis('bottom')
        assert axis.tickStrings([0, 5, 7.5, 10 ** 6], 1, 5) == ['-5', '0', '', '']
        window.close()


def test_a_result_that_is_not_there():
    """The program says so and goes on: it can be closed, and ended with Ctrl+C."""
    if not HAVE_GUI:
        return
    import signal
    import subprocess
    import time
    from multitrackpy.gui.mainwindow import MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as tmp:
        missing = naming.tracking_file(Path(tmp) / 'not_mounted' / 'a')
        window = MainWindow()
        window.show()
        assert not window.open(missing)  # does not wait for an answer
        box, = window.findChildren(QtWidgets.QMessageBox)
        assert 'Is its drive connected?' in box.text() and not box.isModal()
        assert app.activeModalWidget() is None and window.close() and not window.isVisible()
        app.processEvents()

        command = [sys.executable, '-c', "import sys; from multitrackpy.gui.app import main; sys.exit(main())",
                   str(missing), '--no-3d']
        options = dict(env={**os.environ, 'XDG_CONFIG_HOME': tmp}, stderr=subprocess.PIPE, text=True)
        ended = subprocess.run(command + ['--benchmark'], timeout=60, **options)
        assert ended.returncode == 1 and 'Is its drive connected?' in ended.stderr, ended
        with subprocess.Popen(command, **options) as program:
            try:
                for line in program.stderr:
                    if 'Is its drive connected?' in line:
                        break
                time.sleep(0.5)
                assert program.poll() is None  # it stays open
                program.send_signal(signal.SIGINT)
                assert program.wait(10) == -signal.SIGINT
            finally:
                program.kill()


if __name__ == '__main__':
    for name, fun in list(globals().items()):
        if name.startswith('test_'):
            fun(*sys.argv[1:2]) if 'window' in name or '3d' in name else fun()
            assert plugins.problems == {}, plugins.problems  # errors in panels do not end the program
            print(f"{name}: ok")
