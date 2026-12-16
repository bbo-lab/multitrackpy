"""Playing: decides which frame is shown when. It neither reads nor draws.

Reading videos is slow, so the images of the next frame are read before it is shown: images and what is projected into
them then change together. At a given speed, frames are left out if reading cannot keep up; without one ("every
frame"), each frame is shown as soon as its images are there."""
import math
import time
from collections import deque

from PySide6 import QtCore


class Player(QtCore.QObject):
    load = QtCore.Signal(int)  # the images of this frame are needed; loaded() has to be called when they are there
    show = QtCore.Signal(int)  # this frame has to be shown now
    playingChanged = QtCore.Signal(bool)

    def __init__(self, parent=None, clock=time.perf_counter):
        super().__init__(parent)
        self._clock = clock
        self.playing = False
        self.rate = 25.0  # frames per second, None: every frame
        self._last = 0
        self._current, self._next = -1, None  # frame that is shown; frame that is being read or waits for its time
        self._start = (0.0, 0)  # (time, frame) that the speed is counted from
        self._asked, self._latency = 0.0, 0.0  # when _next was asked for; how long reading takes
        self._shown = deque(maxlen=30)  # times of the last frames
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setTimerType(QtCore.Qt.PreciseTimer)
        self._timer.timeout.connect(self._show)

    def start(self, fridx, last):
        """Plays from frame fridx to frame last."""
        if fridx >= last or self.playing:
            return
        self._last, self._latency, self.playing = last, 0.0, True
        self.playingChanged.emit(True)
        self.moved(fridx)

    def stop(self):
        if self.playing:
            self.playing = False
            self._timer.stop()
            self._next = None
            self.playingChanged.emit(False)

    def set_rate(self, rate):
        self.rate = rate
        if self.playing:
            self.moved(self._current)

    def moved(self, fridx):
        """Another frame is shown now, for another reason than playing: goes on from there."""
        if self.playing:
            self._timer.stop()
            self._shown.clear()
            self._current = fridx
            self._ask(fridx)  # its own images first

    def _ask(self, fridx):
        self._next, self._asked = fridx, self._clock()
        self.load.emit(fridx)

    def loaded(self, fridx):
        """The images of a frame are there."""
        if not self.playing or fridx != self._next:
            return
        now = self._clock()
        if fridx == self._current:  # it is shown already: time counts from here
            self._start = now, fridx
            self._ask_next()
            return
        self._latency += 0.3 * (now - self._asked - self._latency)
        due = now if self.rate is None else self._start[0] + (fridx - self._start[1]) / self.rate
        self._timer.start(max(1, int(round(1000 * (due - now)))))  # at least 1 ms: the window has to react

    def _ask_next(self):
        if self._current >= self._last:
            self.stop()
            return
        fridx = self._current + 1
        if self.rate is not None:  # the frame that will be due when it is read
            t, first = self._start
            fridx = max(fridx, first + math.ceil((self._clock() + self._latency - t) * self.rate - 1e-6))
        self._ask(min(fridx, self._last))

    def _show(self):
        self._current = self._next
        self._shown.append(self._clock())
        self.show.emit(self._current)
        if self.playing:  # unless it was stopped or moved by what showed the frame
            self._ask_next()

    def images_per_second(self):
        """How many frames are really shown, None if that is not known yet."""
        if len(self._shown) < 2 or self._shown[-1] <= self._shown[0]:
            return None
        return (len(self._shown) - 1) / (self._shown[-1] - self._shown[0])
