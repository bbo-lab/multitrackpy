"""Parts that are one file each in a folder of the package (multitrackpy/plugins.py): files can be added and removed
without changing anything else, and one that does not work does not keep the program from running.

Run with pytest, or directly: python tests/test_extensions.py
"""
import importlib
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from test_gui import HAVE_GUI, write_result  # noqa: E402

import multitrackpy  # noqa: E402
from multitrackpy import plugins  # noqa: E402

FOLDERS = ['multitrackpy.kinds', 'multitrackpy.things', 'multitrackpy.methods', 'multitrackpy.gui.curves',
           'multitrackpy.gui.panels']  # all that are loaded file by file


def example(package):
    """The file that is shown as an example in the __init__.py of a package."""
    lines = importlib.import_module(package).__doc__.split('\n')
    return '\n'.join(line[4:] for line in lines if line.startswith('    '))


@contextmanager
def added(package, **files):
    """As if files (name=text) were in the folder of a package."""
    folder = importlib.import_module(package)
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in files.items():
            (Path(tmp) / f'{name}.py').write_text(text)
        importlib.invalidate_caches()
        before = dict(plugins.problems)
        folder.__path__.append(tmp)
        try:
            yield
        finally:
            folder.__path__.remove(tmp)
            for name in files:
                sys.modules.pop(f'{package}.{name}', None)
            plugins.problems.clear()
            plugins.problems.update(before)


def test_nothing_is_left_out():
    """All files that belong to multitrackpy work."""
    for package in FOLDERS:
        assert plugins.modules(package), package
    assert plugins.problems == {}


def test_adding_a_kind():
    """The example of kinds/__init__.py, files that do not work, and an object whose kind is not there any more."""
    from multitrackpy import kinds, textio
    from multitrackpy.session import Session
    head, raises = "from multitrackpy.kinds import Kind\nclass Broken(Kind):\n    ", ''.join(
        f"\n    def {name}(self, *args):\n        raise RuntimeError('broken')\n" for name in ('polygon', 'describe', 'info'))
    broken = {'no_start': f"{head}DEFINES = 'somewhere'",
              'other_start': f"{head}LIVES_IN, DEFINES = 'tracking_leds', 'xyplane'",
              'no_rule': f"{head}LIVES_IN, DEFINES = 'camera_system', 'nowhere'",
              'raises': f"{head}TEXT = 'raises'{raises}"}
    package = 'multitrackpy.kinds'
    with tempfile.TemporaryDirectory() as tmp:
        with added(package, box=example(package), **broken):
            main, rig, _ = write_result(tmp)
            assert {'box', 'no_rule', 'raises', 'xyplane'} <= set(kinds.available())
            assert kinds.systems() == ['camera_system', 'xyplane', 'box_corner', 'nowhere', 'tracking_leds', 'anat']
            session = Session(main)
            marking, floor = session.marking, np.array([[2, 1, -3.0], [2, 5, -3], [-1, 1, -3]])

            def mark(name):
                for point, xyz in zip(marking.objects[name].point_names or ['p0', 'p1', 'p2'], floor):
                    for i_cam, xy in enumerate(rig.project_pixels(xyz[None])[:, 0]):
                        marking.set_click(name, point, 0, i_cam, xy)

            assert marking.add_object('crate', kind='box').point_names == ['corner', 'along_x', 'along_y']
            assert 'box_corner' not in session.scene.systems()
            for name, kind in (('crate', 'box'), ('a', 'no_rule'), ('b', 'raises')):
                if name != 'crate':
                    marking.add_object(name, kind=kind)
                mark(name)
                assert session.scene.geometry(('object', name), 'xyplane', 40)[0]['xyz'].shape == (3, 3)
            assert session.scene.systems() == ['camera_system', 'xyplane', 'box_corner', 'tracking_leds', 'anat']
            made = session.scene.fixed['box_corner']
            assert np.allclose(made.apply(floor), [[0, 0, 0], [4, 0, 0], [0, 3, 0]], atol=1e-3)
            assert 'does not work' in marking.system_problem('nowhere')
            names = [file.name for file in session.save()]
            assert 'a_transformation_camera_system_to_box_corner.yml' in names and 'a_object_b.yml' in names
            assert Session(main).marking.made_from['box_corner'] == 'crate'
            if HAVE_GUI:
                from PySide6 import QtWidgets
                from multitrackpy.gui.mainwindow import MainWindow
                from multitrackpy.gui.panels.marking import NewObjectDialog
                app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
                window = MainWindow()
                window.show()
                assert window.open(main)
                panel = window.work.panels['marking']
                assert panel.select('crate') and 'box_corner is defined\n4.00 cm along x' in panel.info.text()
                assert panel.select('b') and panel.info.text() == 'raises, fixed in camera_system'
                dialog = NewObjectDialog(window.session, window)
                dialog.kind.setCurrentIndex(dialog.kind.findData('box'))
                assert 'box_corner' in dialog.kind.currentText() and dialog.name.text() == 'box'
                window.close()
                app.processEvents()
            said = ' '.join(plugins.problems)
            assert all(name in said for name in broken) and len(plugins.problems) == 4, plugins.problems
        # Without its file, the object is shown as points; what it says about itself is kept
        session = Session(main)
        assert any('a_object_crate.yml' in note and "'box'" in note for note in session.notes)
        assert session.scene.systems() == ['camera_system', 'xyplane', 'tracking_leds', 'anat']
        geometry = session.scene.geometry(('object', 'crate'), 'camera_system', 40)
        assert len(geometry) == 1 and np.allclose(geometry[0]['xyz'], floor, atol=1e-3)
        session.marking.add_point('crate', 'other')
        file = session.save()[0]
        assert file.name == 'a_object_crate.yml' and textio.read_yaml(file)['kind'] == 'box'
        assert (Path(tmp) / 'a_transformation_camera_system_to_box_corner.yml').is_file()
        try:
            session.marking.add_object('another', kind='box')
            raise AssertionError("no error for a kind that is not there")
        except ValueError:
            pass


def test_adding_a_thing():
    """The example of things/__init__.py, and files that do not work."""
    from multitrackpy.session import Session
    head = "from multitrackpy.things import Item, Thing\nclass Broken(Thing):\n"
    item = head + "    def items(self, scene):\n        yield Item((self.name, 'x'), 'x', 'Others', shown=('3d', 'video'))\n"
    fails = "(self, *args):\n        raise RuntimeError('broken')\n"
    broken = {'no_thing': "x = 1", 'no_items': f"{head}    def items{fails}", 'no_geometry': f"{item}    def geometry{fails}",
              'no_place': item.replace("'video'", "'radio'"), 'no_answer': f"{item}    def available{fails}",
              'no_color': f"{item}    def color{fails}    def geometry(self, *args):\n        return []\n",
              'bad_shape': f"{item}    def geometry(self, *args):\n        return [dict(kind='polygon', xyz=[1, 2, 3])]\n"}
    orphan = item.replace("'Others'", "'Objects', parent=('not', 'there')") + (
        "    def geometry(self, *args):\n        return [dict(kind='points', xyz=[[0, 0, 0]], labels=['here'])]\n")
    package, plumb = 'multitrackpy.things', ('plumb', 'leds')
    with tempfile.TemporaryDirectory() as tmp, added(package, plumb=example(package), orphan=orphan, **broken):
        main, _, _ = write_result(tmp)
        session = Session(main)
        scene, keys = session.scene, [item.key for item in session.scene.items()]
        assert keys.index(('object', 'leds')) < keys.index(('object_trajectory', 'leds')) < keys.index(plumb)
        line, = scene.geometry(plumb, 'xyplane', 40)
        center = scene.points_in('leds', 'xyplane', 40)[0].mean(axis=0)
        assert np.allclose(line['xyz'], [[center, [center[0], center[1], 0]]])
        assert np.allclose(scene.geometry(plumb, 'camera_system', 40)[0]['xyz'][0, 0],
                           scene.points_in('leds', 'camera_system', 40)[0].mean(axis=0))
        assert scene.geometry(plumb, 'xyplane', 7) == []  # no pose
        if HAVE_GUI:
            from PySide6 import QtWidgets
            from multitrackpy.gui.mainwindow import MainWindow
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MainWindow()
            window.show()
            assert window.open(main)
            window.set_frame(40)
            display, rows = window.work.display, window.work.panels['scene'].list._rows
            assert rows[plumb].text(0) == 'line down to the xy plane' and not rows[plumb].isDisabled()
            assert display.is_shown(plumb, '3d') and not display.is_shown(plumb, 'video')
            assert rows[('orphan', 'x')].parent() is rows[plumb].parent()  # its parent is not there
            n_drawn = len(window.video_views[0].overlay.items())
            display.set_shown(plumb, 'video', True)
            assert len(window.video_views[0].overlay.items()) > n_drawn
            window.close()
            app.processEvents()
        else:
            for item in scene.items():
                scene.geometry(item.key), scene.color(item.key)
        said = ' '.join(plugins.problems)
        assert all(name in said for name in broken) and len(plugins.problems) == len(broken), plugins.problems


def test_adding_a_method():
    """The example of methods/__init__.py in a complete run, and files that do not work."""
    from multitrackpy import detection, methods, naming, objectmodel, pipeline
    from multitrackpy.results import TrackingResult
    from multitrackpy.session import Session
    from test_synthetic import MODEL
    head = "from multitrackpy.methods import TrackingMethod\n"
    broken = {'no_method': "x = 1", 'wrong_options': head + "class Wrong(TrackingMethod):\n    option_groups = {'w_opts': dict}\n"}

    class FakeReader:
        def __init__(self, video):
            pass

        def __len__(self):
            return 50

        def get_meta_data(self):
            return {'sensor': {'offset': [0, 0]}, 'fps': 100}

        def close(self):
            pass

    kept, detection.open_reader = detection.open_reader, FakeReader
    package = 'multitrackpy.methods'
    try:
        with tempfile.TemporaryDirectory() as tmp:
            write_result(tmp)
            videos = [Path(tmp) / f'cam{i + 1}.ccv' for i in range(4)]
            for video in videos:
                video.write_bytes(b'x')
            args = Path(tmp) / 'calibration.yml', videos, Path(tmp) / 'b'
            with added(package, still=example(package), **broken):
                assert list(methods.available()) == ['new', 'legacy', 'still'] and 'still_opts' in pipeline.option_groups()
                pipeline.run(*args, model=objectmodel.ObjectModel(MODEL, unit='cm'), method='still', progress=False,
                             still_opts={'height': 1.5})
                said = ' '.join(plugins.problems)
                assert all(name in said for name in broken) and len(plugins.problems) == 2, plugins.problems
                shown = subprocess.run([sys.executable, '-c', f"import {package} as m; m.__path__.append({m_path(package)!r}); "
                                        "from multitrackpy.__main__ import main; main()", '--help'],
                                       capture_output=True, text=True, timeout=120).stdout
                assert 'options for still LEDs' in shown and '--still_height' in shown and 'legacy,still' in shown
            # Without its file, the result can be opened, but is not tracked again
            main = naming.tracking_file(args[2])
            result = TrackingResult.load(main)
            assert len(result.fridx) == 50 and np.allclose(result.t, [0, 0, 1.5])
            assert result.meta['method'] == 'still' and result.meta['still_opts'] == {'height': 1.5}
            assert 'still method, which is not known here' in Session(main).retracking.problem()
            for error, wrong in ((ValueError, {'method': 'still'}), (TypeError, {'still_opts': {}})):
                try:
                    pipeline.run(*args, progress=False, **wrong)
                    raise AssertionError(f"no error for {wrong}")
                except error:
                    pass
    finally:
        detection.open_reader = kept


def m_path(package):
    """The folder that added() has put to those of a package."""
    return importlib.import_module(package).__path__[-1]


def test_adding_a_curve():
    """The example of gui/curves/__init__.py, and files that do not work."""
    from multitrackpy.gui import curves
    from multitrackpy.session import Session
    head = "from multitrackpy.gui.curves import Curve\ndef curves(session):\n    "
    broken = {'not_python': "def curves(session)", 'missing': "import not_there", 'no_function': "x = 1",
              'raises': f"{head}yield Curve('fine', lambda s, b: None)\n    raise ValueError('no')",
              'too_short': f"{head}yield Curve('short', lambda s, b: [1, 2], start=True)",
              'same_name': f"{head}yield Curve('pitch', lambda s, b: None)",
              'wrong_text': f"{head}yield Curve('text', lambda s, b: None, text='{{:d}}')",
              '_helper': "raise RuntimeError('not loaded on its own')"}
    package = 'multitrackpy.gui.curves'
    with tempfile.TemporaryDirectory() as tmp, added(package, speed=example(package), **broken):
        main, _, result = write_result(tmp)
        session = Session(main)
        found = curves.available(session)
        assert [name for name in found if name in ('pitch', 'speed', 'rms', 'short')] == ['pitch', 'rms', 'speed', 'short']
        assert 'text' not in found and 'fine' not in found and found['pitch'].plot == 'angles'
        speed = found['speed'].calculate(session, 'camera_system')
        assert speed.shape == (120,) and np.isnan(speed[0])
        assert np.isclose(speed[41], np.linalg.norm(result.t[41] - result.t[40]), atol=1e-3)
        assert np.all(np.isnan(found['short'].calculate(session, 'camera_system')))
        found['short'].calculate(session, 'xyplane')
        said = ' '.join(plugins.problems)
        assert all(name in said for name in (*broken, 'Curve short') if name not in ('_helper', 'too_short')), said
        assert '_helper' not in said and len(plugins.problems) == 7
        if not HAVE_GUI:
            return
        from PySide6 import QtWidgets
        from multitrackpy.gui.mainwindow import MainWindow
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        window = MainWindow()
        window.show()
        assert window.open(main)
        notes, timeline = window.work.panels['frame'].notes, window.work.panels['timeline']
        assert 'not_there' in notes.text() and notes.isVisible()
        timeline.boxes['speed'].setChecked(True)
        window.set_frame(41)
        app.processEvents()
        plots = timeline.curve_plots
        assert 'short' in plots and plots['speed'].label.text() == f'speed {speed[41]:.1f} cm/frame'
        assert np.allclose(plots['speed'].curves['speed'].getData()[1], speed, equal_nan=True)
        window.close()
        app.processEvents()


PANEL = "from multitrackpy.gui.panels import Action, Panel\nclass {0}(Panel):\n    TITLE = '{0}'\n"
TOOL = PANEL.format('Stamp').replace("TITLE = 'Stamp'", '''IS_TOOL = True
    ACTIONS = [Action('&Mark/More', 'Stamp', lambda panel: panel.work.use_tool(panel, not panel.active()), 'X')]
    stamps = ()

    def click(self, fridx, i_cam, x, y, remove=False, tolerance=10.0):
        self.stamps += ((fridx, i_cam, x, y),)
        self.work.toolChanged.emit()

    def draw(self, view):
        for fridx, i_cam, x, y in self.stamps:
            if (fridx, i_cam) == (view.fridx, view.i_cam):
                view.overlay.text((x, y), 'stamp', (255, 0, 0), (0, 0), z=20)

    def state(self):
        return self.stamps

    def set_state(self, state):
        self.stamps = tuple(map(tuple, state))
''')


def test_adding_a_panel():
    """The example of gui/panels/__init__.py, a tool without dock, and files that do not work."""
    if not HAVE_GUI:
        return
    from PySide6 import QtCore, QtGui, QtWidgets
    from multitrackpy.gui.mainwindow import MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    fails = "\n        raise RuntimeError('broken')\n"
    broken = {'no_panel': "x = 1", 'two': PANEL.format('One') + PANEL.format('Two'),
              'no_place': PANEL.format('Nowhere') + "    AREA = 'middle'\n",
              'not_made': PANEL.format('NotMade') + "    def __init__(self, work):" + fails,
              'no_refresh': PANEL.format('NoRefresh') + "    def refresh(self):" + fails,
              'no_drawing': PANEL.format('NoDrawing') + "    def draw(self, view):" + fails,
              'same_key': PANEL.format('SameKey') + "    ACTIONS = [Action('&Mark', 'Again', lambda panel: None, 'M')]\n"}
    package = 'multitrackpy.gui.panels'
    with tempfile.TemporaryDirectory() as tmp, added(package, height=example(package), stamp=TOOL, **broken):
        main, _, result = write_result(tmp)
        window = MainWindow()
        window.show()
        assert window.open(main)
        app.processEvents()
        panels = window.work.panels
        assert {'height', 'stamp', 'no_refresh', 'same_key', 'timeline'} <= set(panels) and 'not_made' not in panels
        assert not {'no_panel', 'two', 'no_place'} & set(panels) and 'stamp' not in window.docks
        said = ' '.join(plugins.problems)
        assert all(name in said for name in ('no_panel', 'two', 'Nowhere', 'NotMade', 'NoRefresh', 'NoDrawing', 'Key M'))
        assert len(plugins.problems) == 7, plugins.problems

        def action(text):
            return next(a for a in window.findChildren(QtGui.QAction) if a.text() == text)

        # The example: follows the frame, and has an entry in a menu that was there already
        window.set_frame(40)
        assert window.docks['height'].isVisible() and panels['height'].label.text() == f"z = {result.t[40, 2]:.2f}"
        assert action("To the highest position") in window._menus['&Go'].actions()
        action("To the highest position").trigger()
        assert window.work.fridx == np.nanargmax(result.t[:, 2])
        # The tool: switched on by its key, which switches the other one off; gets the clicks and draws
        marking, view = panels['marking'], window.video_views[1]
        marking.select('xyplane', 'p0')
        action("&Marking tool on / off").trigger()
        assert marking.active() and action("&Marking tool on / off").shortcut().toString() == 'M'
        action("Stamp").trigger()
        assert panels['stamp'].active() and not marking.active() and not marking.mark.isChecked()
        n_marked, n_drawn = len(window.session.marking.objects['xyplane'].click_point), len(view.overlay.items())

        class Click:
            accepted = False

            def button(self):
                return QtCore.Qt.LeftButton

            def scenePos(self):
                return view.box.mapViewToScene(QtCore.QPointF(700, 500))

            def accept(self):
                self.accepted = True

        click = Click()
        view._on_click(click)
        assert click.accepted and len(view.overlay.items()) == n_drawn + 1
        assert len(window.session.marking.objects['xyplane'].click_point) == n_marked
        (fridx, i_cam, x, y), = panels['stamp'].stamps
        assert (fridx, i_cam) == (window.work.fridx, 1) and np.allclose((x, y), (700, 500), atol=0.1)
        # The state of a panel is there again with the next result
        assert window.open(main) and window.work.panels['stamp'] is not panels['stamp']
        assert window.work.panels['stamp'].stamps == ((fridx, i_cam, x, y),) and window.work.tool is None
        window.close()
        app.processEvents()


def use_everything(folder):
    """What a removed file could keep from working: opening, showing, playing, marking, correcting and saving. folder: with
    the files of test_gui.write_result(), which were made with the complete package."""
    from PySide6 import QtWidgets
    from test_gui import wait
    from multitrackpy import kinds, matlab_export, naming, pipeline
    from multitrackpy.gui.mainwindow import MainWindow
    app = QtWidgets.QApplication([])
    assert 'pose_opts' in pipeline.option_groups()
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(folder, tmp, dirs_exist_ok=True)
        main = naming.tracking_file(Path(tmp) / 'a')
        assert matlab_export.export(main).is_file()
        window = MainWindow()
        window.show()
        assert window.open(main), "not opened"
        work = window.work
        for item in window.session.scene.items():
            for where in ('3d', 'video') if item.in_videos else ('3d',):
                work.display.set_shown(item.key, where, True)
        window.session.retracking.problem()
        if 'timeline' in work.panels:
            for box in work.panels['timeline'].boxes.values():
                box.setChecked(True)
        for fridx in (40, 41, 7, 300):
            window.set_frame(fridx)
            app.processEvents()
        window.session.correcting.reject(50)
        window.session.marking.add_point('xyplane', 'p4')
        for name, kind in kinds.available().items():
            window.session.marking.add_object(f'new_{name}', kind.LIVES_IN or 'camera_system', kind=name)
        work.session_changed()
        window.undo(), window.undo(redo=True)
        window.set_frame(60)
        for panel in work.panels.values():
            if panel.IS_TOOL:
                work.use_tool(panel, True)
                work.select_next(1)
                panel.click(60, 0, 700.0, 500.0)
                assert panel.grab(60, 0, 700.0, 500.0, tolerance=30) is not None, panel
        work.pick('xyplane', 'p1'), work.pick('leds', 'led4')
        window.toggle_playing()
        wait(300)
        window.toggle_playing()
        assert work.fridx > 60, "not played"
        assert window.save(), "not saved"
        assert window.open(main), "not opened again"
        window.close()
        app.processEvents()
    assert plugins.problems == {}, plugins.problems
    print("everything used")


def test_removing_each_file():
    """Each file that can be left out is removed from a copy of the package."""
    if not HAVE_GUI:
        return
    source = Path(multitrackpy.__file__).parent
    others = [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p and Path(p) != source.parent]
    files = [Path(module.__file__).relative_to(source) for package in FOLDERS for module in plugins.modules(package)]
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as made:
        write_result(made)
        copy = Path(tmp) / 'multitrackpy'
        shutil.copytree(source, copy, ignore=shutil.ignore_patterns('__pycache__'))
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join([tmp, str(Path(__file__).parent), *others])}
        for file in files:
            text = (copy / file).read_text()
            (copy / file).unlink()
            shutil.rmtree((copy / file).parent / '__pycache__', ignore_errors=True)
            done = subprocess.run([sys.executable, '-c', "import sys, multitrackpy, test_extensions as t; "
                                   "print(multitrackpy.__file__); t.use_everything(sys.argv[1])", made],
                                  env=env, cwd=tmp, capture_output=True, text=True, timeout=120)
            assert done.returncode == 0 and 'everything used' in done.stdout, f"without {file}: {done.stderr[-2000:]}"
            assert str(copy) in done.stdout, "the copy was not used"
            (copy / file).write_text(text)


if __name__ == '__main__':
    for name, fun in list(globals().items()):
        if name.startswith('test_'):
            fun()
            print(f"{name}: ok")
