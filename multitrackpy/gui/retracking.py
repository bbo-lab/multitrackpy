"""Importing an object of a recording with other LEDs: the question how, and tracking again with these LEDs."""
import os
import re
import signal
import subprocess
import tempfile
from pathlib import Path

from PySide6 import QtCore, QtWidgets

import multitrackpy

ALIGN, RETRACK = 'align', 'retrack'


def usable_cpus():
    """Processes for tracking: half of the cores, so that the computer can still be used."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    return max(1, min(8, n // 2))


class ImportQuestion(QtWidgets.QMessageBox):
    """How to import an object if the LEDs of its recording are not exactly the same. ask() returns ALIGN, RETRACK or
    None."""

    def __init__(self, name, comparison, problem=None, parent=None):
        """comparison: tracker.ModelComparison. problem: why tracking again is not possible, None if it is."""
        super().__init__(QtWidgets.QMessageBox.Question, "Import object",
                         f"The LEDs of the other recording are not exactly the same as here. How should '{name}' be "
                         f"imported?", QtWidgets.QMessageBox.Cancel, parent)
        self.setInformativeText(
            "\n".join(comparison.lines('other recording', 'recording here')) +
            "\n\nImport aligned: its points are moved by the rigid alignment of the LEDs. The poses stay as they are."
            "\n\nTrack again: the LEDs of the other recording replace those here, and the points are taken over as they "
            "are. The poses here are converted and refined with the detections. Files are only changed when you save."
            + ("" if problem is None else f"\n\nTracking again is not possible: {problem}."))
        self.align = self.addButton("Import aligned", QtWidgets.QMessageBox.AcceptRole)
        self.retrack = self.addButton("Track again", QtWidgets.QMessageBox.AcceptRole)
        self.retrack.setEnabled(problem is None)
        self.setDefaultButton(self.align)

    def ask(self):
        self.exec()
        return {self.align: ALIGN, self.retrack: RETRACK}.get(self.clickedButton())


class _Process(QtCore.QThread):
    """Runs a command and reads the progress that it prints (progress.py)."""
    progress = QtCore.Signal(str, int, int)  # what is done, how much, of how much

    def __init__(self, command, folder, parent=None):
        super().__init__(parent)
        self.command, self.folder = command, Path(folder)
        self.error, self._process, self._stopped = None, None, False

    def run(self):
        env = dict(os.environ)  # the same multitrackpy as here
        env['PYTHONPATH'] = os.pathsep.join(
            [str(Path(multitrackpy.__file__).parents[1])] + [p for p in [env.get('PYTHONPATH')] if p])
        errors = self.folder / 'errors.txt'
        try:
            with open(errors, 'wb') as err:
                # In a session of its own, so that stop() also reaches the processes that it starts
                self._process = subprocess.Popen(self.command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                                 stderr=err, env=env, start_new_session=True)
                if self._stopped:
                    self.stop()
                text = ''
                while data := os.read(self._process.stdout.fileno(), 4096):
                    text = (text + data.decode(errors='replace'))[-4096:]
                    found = re.findall(r'([^\r\n:]+): (\d+)/(\d+) ', text)
                    if found:
                        self.progress.emit(found[-1][0], int(found[-1][1]), int(found[-1][2]))
                self._process.stdout.close()
                if self._process.wait() != 0:
                    lines = errors.read_text(errors='replace').strip().splitlines()
                    self.error = lines[-1] if lines else "tracking ended unexpectedly"
        except OSError as e:
            self.error = str(e)

    def stop(self):
        self._stopped = True
        if self._process is not None and self._process.poll() is None:
            if hasattr(os, 'killpg'):
                try:
                    os.killpg(self._process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            else:
                self._process.terminate()


class RetrackingDialog(QtWidgets.QDialog):
    """Progress of tracking again, with a button to cancel it. Nothing else can be changed meanwhile."""

    def __init__(self, command, folder, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Track again with other LEDs")
        self.label = QtWidgets.QLabel("Reading the detections ...")
        self.bar = QtWidgets.QProgressBar()
        self.bar.setRange(0, 0)
        self.bar.setMinimumWidth(380)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        buttons.rejected.connect(self.reject)
        layout = QtWidgets.QVBoxLayout(self)
        for widget in (self.label, self.bar, buttons):
            layout.addWidget(widget)
        self.process = _Process(command, folder, self)
        self.process.progress.connect(self._on_progress)
        self.process.finished.connect(self.accept)

    def _on_progress(self, what, done, total):
        self.label.setText(f"{what.strip()}: {done} of {total}")
        self.bar.setRange(0, total)
        self.bar.setValue(done)

    def run(self):
        """Returns whether it was done; False if it was cancelled. Raises ValueError if it failed."""
        self.process.start()
        done = self.exec() == QtWidgets.QDialog.Accepted
        self.process.stop()
        self.process.wait()
        if done and self.process.error is not None:
            raise ValueError(self.process.error)
        return done


def track_again(session, leds_file, parent=None):
    """Tracks the recording of a session again with the LEDs in leds_file, and takes the result over into the session.
    Returns False if that was cancelled. Raises ValueError if it failed; the session is then unchanged."""
    with tempfile.TemporaryDirectory(prefix='multitrackpy_') as folder:
        if not RetrackingDialog(session.retracking.command(leds_file, folder, usable_cpus()), folder, parent).run():
            return False
        session.retracking.adopt(leds_file, folder)
    return True
