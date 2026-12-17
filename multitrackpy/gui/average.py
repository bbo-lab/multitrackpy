"""Averages of many frames of a video, which show dark things that are lost in the noise of single frames."""
import numpy as np
from PySide6 import QtCore, QtWidgets

from multitrackpy.gui.widgets import set_popup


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


class Averages(QtCore.QObject):
    """The averages that are shown now, in all views of a camera in place of its frames."""

    def __init__(self, reading):
        """reading: reading.Reading, whose views they are for."""
        super().__init__(reading)
        self.reading, self.work = reading, reading.work
        self.shown = {}  # camera -> {'n': frames, 'what': text, 'shown': arguments of VideoView.set_average}
        reading.source.averageReady.connect(self._on_average)

    def add(self, view):
        """A new view."""
        view.average.wanted.connect(lambda n, around, every: self.start(view.i_cam, n, around, every))
        view.average.ended.connect(lambda every: self.end(view.i_cam, every))
        if view.i_cam in self.shown:
            view.set_average(*self.shown[view.i_cam]['shown'])

    def _views(self, i_cam):
        return [view for view in self.reading.views if view.i_cam == i_cam]

    def start(self, i_cam, n, around=False, every=False):
        """n: number of frames. around: next to the current one, else spread. every: for all cameras."""
        fridx, player = self.work.fridx, self.reading.player
        for i in sorted({view.i_cam for view in self.reading.views}) if every else [i_cam]:
            frames = frames_to_average(self.work.session, i, n, fridx if around else None)
            if not self.reading.source.average(i, frames):
                self.work.message.emit(f"Camera {i + 1}: no frames to average", 5000)
                continue
            what = f"around time {self.work.session.time_text(fridx)}" if around else "of the recording"
            self.shown[i] = {'n': len(frames), 'what': what}
            self._show(i, f"averaging {len(frames)} frames {what} ...")
        if player.playing:
            player.moved(fridx)

    def end(self, i_cam, every=False):
        """Shows single frames again."""
        for i in list(self.shown) if every else [i_cam]:
            if self.shown.pop(i, None) is not None:
                self.reading.source.end_average(i)
                for view in self._views(i):
                    view.set_average(None)
                    self.reading.update(view)

    def _on_average(self, i_cam, n, image, eight_bit):
        average = self.shown.get(i_cam)
        if average is None:
            return
        if image is None:
            text = "average: no frame could be read"
        elif n < average['n']:
            text = f"average of {n} of {average['n']} frames {average['what']} ..."
        else:
            text = f"average of {n} frames {average['what']}"
        self._show(i_cam, text, image, eight_bit)

    def _show(self, i_cam, *shown):
        self.shown[i_cam]['shown'] = shown
        for view in self._views(i_cam):
            view.set_average(*shown)


class AverageControl(QtWidgets.QToolButton):
    """Button with a popup that asks for an average, and shows how far it is."""
    wanted = QtCore.Signal(int, bool, bool)  # number of frames; next to the current one (else: spread); all videos
    ended = QtCore.Signal(bool)  # back to single frames; all videos

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setText("Average")
        self.setToolTip("Average many frames, to see dark things that do not move (e.g. for marking the xy plane)")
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
        set_popup(self, panel)

    def _start(self, every):
        self.menu().close()
        self.wanted.emit(self.number.value(), self.where.currentIndex() == 1, every)

    def _end(self, every):
        self.menu().close()
        self.ended.emit(every)
