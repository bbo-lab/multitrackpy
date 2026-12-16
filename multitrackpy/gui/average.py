"""Averages of many frames of a video, which show dark things that are lost in the noise of single frames."""
import numpy as np
from PySide6 import QtCore, QtWidgets


def frames_to_average(session, i_cam, n, around=None):
    """Frames (sorted) of the video of camera i_cam: n of them, spread over the recording, or those next to the frame
    index `around`."""
    first, last = session.frame_range()
    if around is None:
        fridx = np.linspace(first, last, min(n, last - first + 1)).round().astype(int)
    else:
        start = int(np.clip(around - n // 2, first, max(first, last - n + 1)))
        fridx = range(start, min(start + n, last + 1))
    return sorted({f for f in (session.camera_frame(int(i), i_cam) for i in fridx) if f >= 0})


class AverageControl(QtWidgets.QToolButton):
    """Button with a popup that asks for an average, and shows how far it is."""
    wanted = QtCore.Signal(int, bool, bool)  # number of frames; next to the current one (else: spread); all videos
    ended = QtCore.Signal(bool)  # back to single frames; all videos

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setText("Average")
        self.setToolTip("Average many frames, to see dark things that do not move (e.g. for marking the xy plane)")
        self.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        panel = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(panel)
        self.number = QtWidgets.QSpinBox()
        self.number.setRange(2, 5000)
        self.number.setValue(100)
        self.number.setToolTip("More frames: less noise, but it takes longer")
        self.where = QtWidgets.QComboBox()
        self.where.addItems(["spread over the recording", "around this frame"])
        self.where.setToolTip("Spread: what moves disappears. Around this frame: what stands still at the moment stays")
        grid.addWidget(QtWidgets.QLabel("Frames"), 0, 0)
        grid.addWidget(self.number, 0, 1)
        grid.addWidget(self.where, 0, 2)
        for row, (label, signal) in enumerate((("Average", self._start), ("Single frames", self._end)), 1):
            for column, (which, every) in enumerate((("this video", False), ("all videos", True)), 1):
                button = QtWidgets.QPushButton(f"{label}: {which}")
                button.clicked.connect(lambda checked=False, signal=signal, every=every: signal(every))
                grid.addWidget(button, row, column)
        menu, action = QtWidgets.QMenu(self), QtWidgets.QWidgetAction(self)
        action.setDefaultWidget(panel)
        menu.addAction(action)
        self.setMenu(menu)

    def _start(self, every):
        self.menu().close()
        self.wanted.emit(self.number.value(), self.where.currentIndex() == 1, every)

    def _end(self, every):
        self.menu().close()
        self.ended.emit(every)
