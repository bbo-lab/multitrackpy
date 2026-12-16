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

FOLDERS = ['multitrackpy.gui.curves', 'multitrackpy.gui.panels']  # all that are loaded file by file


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
        found['short'].calculate(session, 'world')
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


def use_everything():
    """What a removed file could keep from working: opening, showing, playing, marking, correcting and saving."""
    from PySide6 import QtWidgets
    from test_gui import wait
    from multitrackpy.gui.mainwindow import MainWindow
    app = QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as tmp:
        main, rig, result = write_result(tmp)
        window = MainWindow()
        window.show()
        assert window.open(main), "not opened"
        work = window.work
        if 'timeline' in work.panels:
            for box in work.panels['timeline'].boxes.values():
                box.setChecked(True)
        for fridx in (40, 41, 7, 300):
            window.set_frame(fridx)
            app.processEvents()
        window.session.correcting.reject(50)
        window.session.marking.add_point('xyplane', 'p4')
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
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / 'multitrackpy'
        shutil.copytree(source, copy, ignore=shutil.ignore_patterns('__pycache__'))
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join([tmp, str(Path(__file__).parent), *others])}
        for file in files:
            text = (copy / file).read_text()
            (copy / file).unlink()
            shutil.rmtree((copy / file).parent / '__pycache__', ignore_errors=True)
            done = subprocess.run([sys.executable, '-c', "import multitrackpy, test_extensions as t; "
                                   "print(multitrackpy.__file__); t.use_everything()"],
                                  env=env, capture_output=True, text=True, timeout=120)
            assert done.returncode == 0 and 'everything used' in done.stdout, f"without {file}: {done.stderr[-2000:]}"
            assert str(copy) in done.stdout, "the copy was not used"
            (copy / file).write_text(text)


if __name__ == '__main__':
    for name, fun in list(globals().items()):
        if name.startswith('test_'):
            fun()
            print(f"{name}: ok")
