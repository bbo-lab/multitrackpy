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

FOLDERS = ['multitrackpy.gui.curves']  # all that are loaded file by file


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
    lines = curves.__doc__.split('\n')
    example = '\n'.join(line[4:] for line in lines if line.startswith('    '))
    assert 'def speed' in example
    head = "from multitrackpy.gui.curves import Curve\ndef curves(session):\n    "
    broken = {'not_python': "def curves(session)", 'missing': "import not_there", 'no_function': "x = 1",
              'raises': f"{head}yield Curve('fine', lambda s, b: None)\n    raise ValueError('no')",
              'too_short': f"{head}yield Curve('short', lambda s, b: [1, 2], start=True)",
              'same_name': f"{head}yield Curve('pitch', lambda s, b: None)",
              'wrong_text': f"{head}yield Curve('text', lambda s, b: None, text='{{:d}}')",
              '_helper': "raise RuntimeError('not loaded on its own')"}
    with tempfile.TemporaryDirectory() as tmp, added('multitrackpy.gui.curves', speed=example, **broken):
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
        assert 'not_there' in window.notes.text() and window.notes.isVisible()
        timeline = window.timeline
        timeline.boxes['speed'].setChecked(True)
        window.set_frame(41)
        app.processEvents()
        assert 'short' in timeline.plots and timeline.plots['speed'].label.text() == f'speed {speed[41]:.1f} cm/frame'
        shown = timeline.plots['speed'].curves['speed'].getData()[1]
        assert np.allclose(shown, speed, equal_nan=True)
        window.close()
        app.processEvents()


def use_everything():
    """What a removed file could keep from working: opening, showing, playing on, marking and saving."""
    from PySide6 import QtWidgets
    from multitrackpy.gui.mainwindow import MainWindow
    app = QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as tmp:
        main, rig, result = write_result(tmp)
        window = MainWindow()
        window.show()
        assert window.open(main), "not opened"
        for box in window.timeline.boxes.values():
            box.setChecked(True)
        for fridx in (40, 41, 7, 300):
            window.set_frame(fridx)
            app.processEvents()
        window.session.correcting.reject(50)
        window._on_retracked()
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
