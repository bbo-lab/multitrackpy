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

from multitrackpy import markedobjects as mo, naming, objectmodel, provenance, transformations as tf  # noqa: E402

try:
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6 import QtWidgets
    import pyqtgraph  # noqa: F401
    HAVE_GUI = True
except ImportError:
    HAVE_GUI = False


def write_result(folder, n_frames=120):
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

    rng = np.random.default_rng(0)

    def click(obj, name, point, fridx, cams):
        xy = rig.project_pixels(np.asarray(point, dtype=float)[None])[:, 0]
        for cam in cams:
            obj.set_click(name, fridx, cam, xy[cam] + rng.normal(scale=0.2, size=2))

    plane = mo.MarkedObject('xyplane', mo.CAMERA_SYSTEM, kind=mo.KIND_XYPLANE)
    for i, p in enumerate([[-8, -8, -3.0], [8, -8, -3], [8, 8, -3], [-8, 8, -3]]):
        click(plane, f'p{i}', p, 0, (0, 1, 2))
    anatomy = mo.MarkedObject('anatomy', mo.TRACKING_LEDS, kind=mo.KIND_ANATOMY)
    for name, x in {'eye_left': [0.3, 0.6, 1.5], 'eye_right': [0.3, -0.6, 1.5], 'nose': [1.6, 0.0, 1.9]}.items():
        for fridx in (10, 40, 90):
            click(anatomy, name, result.R[fridx] @ x + result.t[fridx], fridx, (fridx % 4, (fridx + 2) % 4))
    for obj in (plane, anatomy):
        obj.save(main, rig, result)
    tf.save(tf.world_from_xyplane(plane, rig), main)
    tf.save(tf.anat_from_anatomy(anatomy, 'rat'), main)
    return main, rig, result


def test_session_opens_a_result():
    from multitrackpy.gui.session import Session  # no Qt in there
    with tempfile.TemporaryDirectory() as tmp:
        main, rig, result = write_result(tmp)
        for file in (main, main.with_suffix('.csv'), naming.object_file(main.parent / 'a', 'anatomy')):
            session = Session(file)  # any file of the result
            assert session.tracking_file == main and session.prefix == main.parent / 'a'
        assert session.n_cams == 4 and session.video_found == [False] * 4 and len(session.notes) == 1
        assert sorted(session.objects) == ['anatomy', 'xyplane']
        assert session.scene.systems() == ['camera_system', 'world', 'tracking_leds', 'anat']
        assert session.frame_range() == (0, 399)  # the detections know the length of the videos
        assert session.camera_frame(17, 2) == 17 and session.camera_frame(4000, 0) == -1
        blobs = session.blobs(17, 2)
        leds = rig.project_pixels(MODEL @ result.R[17].T + result.t[17])[2]
        assert blobs.shape[1] == 2 and np.linalg.norm(blobs[:, None] - leds[None], axis=2).min(axis=0).max() < 8
        text = session.frame_text(17)
        assert text[0] == 'frame 17' and 'status: ok' in text and any(line.startswith('rms') for line in text)
        assert session.frame_text(7)[1] == 'status: failed' and session.frame_text(300)[1] == 'not tracked'
        assert session.problem_frames().tolist() == [7] and session.index(300) is None
        try:
            Session(Path(tmp) / 'other_object_x.yml')
            raise AssertionError("no error for a file without result")
        except FileNotFoundError:
            pass


def test_status_strip():
    if not HAVE_GUI:
        return
    from multitrackpy.gui.timeline import status_strip, STATUS_COLORS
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
        assert len(window.video_views) == 4 and len(window.mdi.subWindowList()) == 5
        assert len(window.views_3d) == (1 if view3d.available() is None else 0)
        assert window.fridx == 0 and window.frame_box.maximum() == 399

        def shot(name):
            app.processEvents()
            if screenshots is not None:
                window.grab().save(str(Path(screenshots) / f"{name}.png"))

        window.set_frame(40)
        app.processEvents()
        view = window.video_views[1]
        assert view.fridx == 40 and view.frame == 40 and 'frame 40' in window.frame_text.text()
        assert len(view.blob_item.getData()[0]) == len(window.session.blobs(40, 1))
        n_default = len(view._overlay)
        assert n_default > 0  # LEDs and the marked objects are projected
        shot('1_default')
        # Scene list: switch things on for the videos, here and through the list
        display = window.display
        for key in ((sc.SYSTEM, 'anat'), (sc.SYSTEM, 'world'), (sc.OBJECT_TRAJECTORY, 'leds'), (sc.SYSTEM_TRAJECTORY, 'anat')):
            display.set_shown(key, 'video', True)
            display.set_shown(key, '3d', True)
        assert len(view._overlay) > n_default
        rows = window.scene_list._rows
        row = rows[(sc.OBJECT, 'xyplane')]
        assert not row.isDisabled() and rows[(sc.OBJECT_TRAJECTORY, 'leds')].parent() is rows[(sc.OBJECT, 'leds')]
        window.scene_list._on_click(row, 2)
        assert not display.is_shown((sc.OBJECT, 'xyplane'), 'video') and display.is_shown((sc.OBJECT, 'xyplane'), '3d')
        window.scene_list._on_click(row, 2)
        cameras = rows[(sc.CAMERAS, sc.POSITIONS)]
        window.scene_list._on_click(cameras, 2)  # cameras are not projected into the videos
        assert not display.is_shown((sc.CAMERAS, sc.POSITIONS), 'video')
        window.scene_list._on_click(cameras.parent(), 1)  # the group switches both camera rows
        assert display.is_shown((sc.CAMERAS, sc.FIELDS_OF_VIEW), '3d')
        window.window_box.setValue(15)
        assert display.window == 15
        shot('2_everything')
        # Navigation
        window.go_to_problem(-1)
        assert window.fridx == 7 and 'status: failed' in window.frame_text.text()
        window.go_to_problem(1)
        assert window.fridx == 7  # there is no further one
        window.timeline.frameChosen.emit(250)
        assert window.fridx == 250 and 'not tracked' in window.frame_text.text()
        window.set_frame(10 ** 6)
        assert window.fridx == 399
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
        window.tile()
        shot('3_follow')
        assert window.open(main)
        app.processEvents()
        assert len(window.video_views) == 4 and len(window.mdi.subWindowList()) == 5
        window.close()
        app.processEvents()


if __name__ == '__main__':
    for name, fun in list(globals().items()):
        if name.startswith('test_'):
            fun(*sys.argv[1:2]) if name == 'test_main_window' else fun()
            print(f"{name}: ok")
