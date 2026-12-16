"""Playing: decides which frame is shown when. It neither reads nor draws.

Reading videos is slow, so the images of the next frames are read before they are shown: images and what is projected
into them then change together. Reading is mostly waiting, so several frames are on their way at the same time, also
while one is drawn. At a given speed, frames are left out if reading or drawing cannot keep up; without one ("every
frame"), each frame is shown as soon as its images are there."""
import math
import time
from collections import OrderedDict, deque

from PySide6 import QtCore

AHEAD = 18  # frames that are read in advance, at most: bridges the moments in which a network share is slow
AHEAD_LATE = 6  # the same if reading cannot keep up with the speed: more would only wait for each other


class Player(QtCore.QObject):
    load = QtCore.Signal(int)  # the images of this frame are needed; loaded() has to be called when they are there
    show = QtCore.Signal(int)  # this frame has to be shown now
    playingChanged = QtCore.Signal(bool)

    def __init__(self, parent=None, clock=time.perf_counter):
        super().__init__(parent)
        self._clock = clock
        self.playing = False
        self.rate = 25.0  # frames per second, None: every frame
        self._last, self._current = 0, -1  # last frame to play; frame that is shown
        self.planned = OrderedDict()  # frame -> [when it was asked for, whether its images are there]
        self._start = None  # (time, frame) that the speed is counted from, None: as soon as the current frame is there
        self._latency = 0.0  # how long reading takes
        self._ahead = 2  # frames that are read in advance now: more and more, until it is known how long reading takes
        self._skipping = False  # whether frames had to be left out last, as reading cannot keep up
        self._run = 0  # changes when playing goes on from another place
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
            self._run += 1
            self._timer.stop()
            self.planned.clear()
            self.playingChanged.emit(False)

    def set_rate(self, rate):
        self.rate = rate
        if self.playing:
            self.moved(self._current)

    def moved(self, fridx):
        """Another frame is shown now, for another reason than playing: goes on from there."""
        if self.playing:
            self._run += 1
            self._timer.stop()
            self._shown.clear()
            self.planned.clear()
            self._current, self._start, self._ahead, self._skipping = fridx, None, 2, False
            self._ask(fridx)  # its own images first

    def _ask(self, fridx):
        self.planned[fridx] = [self._clock(), False]
        self.load.emit(fridx)

    def loaded(self, fridx):
        """The images of a frame are there."""
        if not self.playing or fridx not in self.planned or self.planned[fridx][1]:
            return
        now = self._clock()
        if self._start is None:  # it is shown already: time counts from here
            self._start = now, fridx
            self._latency = max(self._latency, now - self.planned[fridx][0])  # zero if it was in the cache
            self.planned.clear()
            if fridx >= self._last:
                self.stop()
            else:
                self._plan()
            return
        self.planned[fridx][1] = True
        if self._ahead < (AHEAD_LATE if self._skipping else AHEAD):
            self._ahead += 1
        elif self._skipping and self._ahead > AHEAD_LATE:
            self._ahead -= 1
        self._latency += 0.5 * (now - self.planned[fridx][0] - self._latency)
        self._wait()

    def _due(self, fridx):
        return self._start[0] + (fridx - self._start[1]) / self.rate

    def _plan(self):
        """Asks for further frames, as many as are read in advance."""
        run, last, first_asked = self._run, next(reversed(self.planned), self._current), True
        while self.playing and run == self._run and len(self.planned) < self._ahead and last < self._last:
            last += 1
            if self.rate is not None:  # not before the frame that will be due when it is read
                t, first = self._start
                possible = first + math.ceil((self._clock() + self._latency - t) * self.rate - 1e-6)
                if first_asked:  # those after it follow without a gap in any case
                    self._skipping, first_asked = possible > last, False
                last = max(last, possible)
            last = min(last, self._last)
            self._ask(last)

    def _wait(self):
        """Starts the timer for the next frame, if its images are there."""
        if self.planned and not self._timer.isActive():
            fridx, (_, ready) = next(iter(self.planned.items()))
            if ready:
                wait = 0 if self.rate is None else self._due(fridx) - self._clock()
                self._timer.start(max(1, int(round(1000 * wait))))  # at least 1 ms: the window has to react

    def _show(self):
        if not self.planned:
            return
        self._current, _ = self.planned.popitem(last=False)
        if self.rate is not None:  # late: those are left out that are followed by one that is due as well
            now = self._clock()
            while self.planned and next(iter(self.planned.values()))[1] and self._due(next(iter(self.planned))) <= now:
                self._current, _ = self.planned.popitem(last=False)
        run = self._run
        self._shown.append(self._clock())
        self._plan()  # before drawing, so that the next images are read meanwhile
        if run == self._run:
            self.show.emit(self._current)
        if self.playing and run == self._run:  # unless it was stopped or moved by what showed the frame
            if self._current >= self._last:
                self.stop()
            else:
                self._wait()

    def images_per_second(self):
        """How many frames are really shown, None if that is not known yet."""
        if len(self._shown) < 2 or self._shown[-1] <= self._shown[0]:
            return None
        return (len(self._shown) - 1) / (self._shown[-1] - self._shown[0])
