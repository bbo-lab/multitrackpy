"""Correcting the pose of a frame: the dock with its candidates and LEDs, and what a click in a video does. The work
is done by session/correcting.py; this only collects the input and draws the marks."""
import logging

import numpy as np
from PySide6 import QtCore, QtWidgets

from multitrackpy import scene as sc
from multitrackpy.gui.panels import Action, Panel
from multitrackpy.naming import LEDS

logger = logging.getLogger(__name__)
ORDER = 30
MARK_COLOR, PREVIEW_COLOR = (200, 140, 255), (255, 120, 60)  # LEDs marked by hand; a candidate pose


class _Tracking(QtCore.QThread):
    """Correcting.track_around in the background."""

    def __init__(self, correcting, fridx, max_frames, parent=None):
        super().__init__(parent)
        self.correcting, self.fridx, self.max_frames = correcting, fridx, max_frames
        self.changes, self.error = {}, None

    def run(self):
        try:
            self.changes = self.correcting.track_around(self.fridx, self.max_frames, self.isInterruptionRequested)
        except Exception as e:
            if not isinstance(e, ValueError):
                logger.exception("Tracking around a correction")
            self.error = str(e)


class CorrectionPanel(Panel):
    TITLE, BEHIND, IS_TOOL = "Correction", 'marking', True
    ACTIONS = [
        Action("&Correct", "Mark &LEDs on / off", lambda panel: panel.mark.toggle(), "L"),
        *(Action("&Correct/Select LED", f"LED in row {k + 1}", lambda panel, k=k: panel.select_led(k), str(k + 1))
          for k in range(9)),
        Action("&Correct"),
        Action("&Correct", "&Use selected candidate", lambda panel: panel.use.click(),
               tip="The selected candidate is the pose of this frame"),
        Action("&Correct", "&No pose", lambda panel: panel.reject.click(), tip="Reject the pose of this frame"),
        Action("&Correct", "&Remove correction", lambda panel: panel.remove.click(),
               tip="Take the correction of this frame back"),
        Action("&Correct", "&Track around", lambda panel: panel.around.click(),
               tip="Follow the pose of this frame into those around it")]

    def __init__(self, work):
        super().__init__(work)
        self.correcting, self.fridx = self.session.correcting, -1
        self._tracking = None
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)

        self.candidates = QtWidgets.QTreeWidget()
        self.candidates.setHeaderLabels(["Candidate", "Score", ""])
        self.candidates.setRootIsDecorated(False)
        self.candidates.setMaximumHeight(110)
        self.candidates.setToolTip("Poses that explain an ambiguous frame about equally well. The selected one is shown "
                                   "in the videos; a double click takes it")
        self.use = QtWidgets.QToolButton(text="Use candidate")
        self.use.setToolTip("The selected candidate is the pose of this frame")

        self.mark = self.tool_button("Mark LEDs", "Tool: a left click in a video marks the selected LED there, a right "
                                                  "click removes the mark under the cursor (L)")
        self.snap = QtWidgets.QCheckBox("Snap to blobs")
        self.snap.setChecked(True)
        self.snap.setToolTip("Marks go to the centre of the detected blob under the cursor")
        self.leds = QtWidgets.QTreeWidget()
        self.leds.setHeaderLabels(["LED", "Cameras", "Error (px)"])
        self.leds.setRootIsDecorated(False)
        self.leds.setUniformRowHeights(True)
        self.leds.header().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)

        self.reject = QtWidgets.QToolButton(text="No pose")
        self.reject.setToolTip("Reject the pose: this frame has none")
        self.remove = QtWidgets.QToolButton(text="Remove correction")
        self.remove.setToolTip("Take the correction back: the frame gets the pose that tracking gives it")
        self.around = QtWidgets.QToolButton(text="Track around")
        self.around.setToolTip("Follow the pose of this frame forwards and backwards, for wrong frames around it. Ends "
                               "where the poses agree, or at another correction. Can be undone")
        self.max_frames = QtWidgets.QSpinBox()
        self.max_frames.setRange(1, 100000)
        self.max_frames.setValue(200)
        self.max_frames.setPrefix("± ")
        self.max_frames.setToolTip("Frames to follow the pose for at most, in each direction")

        def row(*widgets):
            layout = QtWidgets.QHBoxLayout()
            for widget in widgets:
                layout.addWidget(widget)
            layout.addStretch(1)
            return layout

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.info)
        layout.addWidget(self.candidates)
        layout.addLayout(row(self.use, self.reject, self.remove))
        layout.addLayout(row(self.mark, self.snap))
        layout.addWidget(self.leds, 1)
        layout.addLayout(row(self.around, self.max_frames))

        self.use.clicked.connect(self.use_candidate)
        self.candidates.itemDoubleClicked.connect(lambda *args: self.use_candidate())
        self.reject.clicked.connect(lambda: self._do(self.correcting.reject, self.fridx))
        self.remove.clicked.connect(lambda: self._do(self.correcting.remove_correction, self.fridx))
        self.around.clicked.connect(self.track_around)
        self.leds.currentItemChanged.connect(lambda *args: work.toolChanged.emit())
        self.candidates.currentItemChanged.connect(lambda *args: work.toolChanged.emit())

    # -----------------------------------------------------------------------------------------------------------------
    def busy(self):
        return self._tracking is not None

    def current_led(self):
        item = self.leds.currentItem()
        return None if item is None else item.text(0)

    def preview(self):
        """(R, t) of the selected candidate if it is not the pose of the frame, None otherwise."""
        k = self.candidates.indexOfTopLevelItem(self.candidates.currentItem()) if self.candidates.currentItem() else -1
        found = self.correcting.candidates(self.fridx)
        return found[k][:2] if 0 <= k < len(found) and not found[k][3] else None

    def set_frame(self, fridx):
        self.fridx = fridx
        self.refresh()

    def refresh(self, message=None):
        """Shows the current frame as it is now. message: what went wrong, instead of its state."""
        session, correcting, fridx, led = self.session, self.correcting, self.fridx, self.current_led()
        for tree in (self.leds, self.candidates):
            tree.blockSignals(True)
            tree.clear()
        for name, cams, rms in correcting.led_table(fridx):
            item = QtWidgets.QTreeWidgetItem(self.leds, [name, ' '.join(str(c + 1) for c in cams),
                                                         '' if not np.isfinite(rms) else f"{rms:.2f}"])
            if name == led:
                self.leds.setCurrentItem(item)
        if self.leds.currentItem() is None and self.leds.topLevelItemCount():
            self.leds.setCurrentItem(self.leds.topLevelItem(0))
        for k, (_, _, score, chosen) in enumerate(correcting.candidates(fridx)):
            item = QtWidgets.QTreeWidgetItem(self.candidates, [str(k + 1), f"{score:.1f}", "pose" if chosen else ''])
            if chosen:
                self.candidates.setCurrentItem(item)
        for tree in (self.leds, self.candidates):
            tree.blockSignals(False)
        self.candidates.setVisible(self.candidates.topLevelItemCount() > 0)
        self.use.setVisible(self.candidates.topLevelItemCount() > 0)
        i = session.index(fridx)
        tracked = i is not None
        free = tracked and not self.busy()
        self.use.setEnabled(free and self.candidates.topLevelItemCount() > 0)
        self.reject.setEnabled(free)
        self.remove.setEnabled(free and fridx in correcting.corrections)
        self.mark.setEnabled(not self.busy())
        self.around.setEnabled(free and correcting.source is not None and bool(np.isfinite(session.result.t[i, 0])))
        self.info.setText(message or (
            "tracking around the correction..." if self.busy() else
            f"time {session.time_text(fridx)}: " + (correcting.correction_text(fridx) if tracked else "not tracked")))

    def _do(self, fun, *args):
        """Runs a change of the session, and says so if it is not possible. Returns whether it was."""
        if self.busy():
            return False
        try:
            fun(*args)
        except ValueError as e:
            self.refresh(str(e))
            return False
        self.refresh()
        self.work.session_changed(by=self)
        return True

    # -----------------------------------------------------------------------------------------------------------------
    def use_candidate(self):
        item = self.candidates.currentItem()
        return item is not None and self._do(self.correcting.choose_candidate, self.fridx,
                                             self.candidates.indexOfTopLevelItem(item))

    def select_led(self, k):
        if 0 <= k < self.leds.topLevelItemCount():
            self.leds.setCurrentItem(self.leds.topLevelItem(k))

    def select(self, name, point=None):
        names = list(self.session.result.model.led_names)
        if name != LEDS or point not in names:
            return False
        self.select_led(names.index(point))
        return True

    def select_next(self, step=1):
        n = self.leds.topLevelItemCount()
        if n:
            self.select_led((self.leds.indexOfTopLevelItem(self.leds.currentItem()) + step) % n)

    def grab(self, fridx, i_cam, x, y, tolerance=10.0):
        """The LED that is marked there."""
        if not self.active() or self.busy():
            return None
        return self.correcting.led_mark_at(fridx, i_cam, (x, y), tolerance)

    def drop(self, led, fridx, i_cam, x, y, tolerance=10.0):
        xy = self.correcting.snap(fridx, i_cam, (x, y), tolerance) if self.snap.isChecked() else (x, y)
        return self._do(self.correcting.set_led_mark, fridx, i_cam, led, xy)

    def click(self, fridx, i_cam, x, y, remove=False, tolerance=10.0):
        """tolerance: also for the blob to snap to."""
        if not self.active():
            return False
        if remove:
            led = self.correcting.led_mark_at(fridx, i_cam, (x, y), tolerance)
            return led is not None and self._do(self.correcting.remove_led_mark, fridx, i_cam, led)
        led = self.current_led()
        return led is not None and self.drop(led, fridx, i_cam, x, y, tolerance)

    def draw(self, view):
        """The LEDs that are marked in this frame, and the candidate pose that is selected."""
        marks = self.correcting.led_marks(view.fridx, view.i_cam)
        if marks:
            view.overlay.points(np.array([xy for _, xy in marks]), MARK_COLOR, 's', size=16, width=2, z=14)
            for led, xy in marks:
                view.overlay.text(xy, led, MARK_COLOR, (1.15, 0.0), z=15)
        pose = self.preview() if self.fridx == view.fridx else None
        if pose is not None:
            xy = sc.project(self.session.rig, view.i_cam, self.session.result.model.space_coords @ pose[0].T + pose[1])
            view.overlay.points(xy[np.isfinite(xy[:, 0])], PREVIEW_COLOR, 'd', size=13, width=1.5, z=13)

    # -----------------------------------------------------------------------------------------------------------------
    def track_around(self):
        """Starts following the pose of the frame in the background; _on_tracked takes over the result."""
        if self.busy():
            return
        self.work.busy = "poses are being changed by \"Track around\""
        self._tracking = _Tracking(self.correcting, self.fridx, self.max_frames.value(), self)
        self._tracking.finished.connect(self._on_tracked)
        self.refresh()
        self._tracking.start()

    def _on_tracked(self):
        job, self._tracking = self._tracking, None
        if job is None:  # stopped
            return
        self.work.busy = None
        if job.error is None:
            self.correcting.set_poses(job.fridx, job.changes)
        self.refresh(job.error or f"{len(job.changes)} frames around time {self.session.time_text(job.fridx)} changed"
                                  + (" (undo takes them back)" if job.changes else ": the poses agree already"))
        self.work.session_changed(by=self)

    def stop(self):
        """Ends tracking in the background without taking over anything."""
        self.work.busy = None
        job, self._tracking = self._tracking, None
        if job is not None:
            job.requestInterruption()
            job.wait()
