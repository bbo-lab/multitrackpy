"""Frames of the videos for display: reader threads, a small cache, and requests that are dropped when a newer one
arrived before they were started.

Reading from a network share is mostly waiting, not work. So each video has several readers, which wait at the same time:
for playing, several frames are read ahead."""
import logging
import threading
import time
from collections import OrderedDict, deque

import numpy as np
from PySide6 import QtCore

logger = logging.getLogger(__name__)
READERS = 3  # per video


class _Queue:
    """The frames of one video that are to be read. Used by the main thread and by the readers."""

    def __init__(self):
        self._lock = threading.Lock()
        self._waiting, self._reading = deque(), set()

    def add(self, frame, drop):
        """drop: frames that no reader has started with are not needed any more."""
        with self._lock:
            if drop:
                self._waiting.clear()
            if frame not in self._reading and frame not in self._waiting:
                self._waiting.append(frame)

    def next(self):
        with self._lock:
            if not self._waiting:
                return None
            frame = self._waiting.popleft()
            self._reading.add(frame)
            return frame

    def done(self, frame):
        with self._lock:
            self._reading.discard(frame)

    def clear(self):
        with self._lock:
            self._waiting.clear()


class _Reader(QtCore.QObject):
    """Lives in a thread of its own and reads frames of one video."""
    frameRead = QtCore.Signal(int, int, object)  # camera, frame, image (None: could not be read)
    averaged = QtCore.Signal(int, int, int, object, bool)  # camera, job, frames so far, mean or None, 8 bit video

    def __init__(self, i_cam, video, queue):
        super().__init__()
        self.i_cam, self.video, self.queue = i_cam, video, queue
        self.job, self.frames = 0, []  # set by the main thread: the average that is wanted, and its frames
        self._reader = None

    def _open(self):
        if self._reader is None:
            from multitrackpy.detection import open_reader
            self._reader = open_reader(self.video)
        return self._reader

    @QtCore.Slot()
    def read(self):
        """Reads what is in the queue, until it is empty."""
        while (frame := self.queue.next()) is not None:
            image = None
            try:
                image = self._open().get_data(frame)
            except Exception as e:  # a frame that cannot be read is shown as missing
                logger.warning(f"{self.video}, frame {frame}: {e}")
            self.frameRead.emit(self.i_cam, frame, image)

    @QtCore.Slot(int)
    def average(self, job):
        """Mean of self.frames; what there is of it is sent every now and then. Ends early if `job` is replaced."""
        frames = self.frames
        total, n, eight_bit, sent = None, 0, True, time.monotonic()
        for k, frame in enumerate(frames, 1):
            if job != self.job:
                return
            try:
                image = np.asarray(self._open().get_data(frame)).squeeze()
                total = image.astype(np.float64) if total is None else total + image
                n, eight_bit = n + 1, image.dtype == np.uint8
            except Exception as e:
                logger.warning(f"{self.video}, frame {frame}: {e}")
            if k == len(frames) or (n and time.monotonic() - sent > 0.5):
                mean = None if total is None else (total / n).astype(np.float32)
                self.averaged.emit(self.i_cam, job, k, mean, eight_bit)
                sent = time.monotonic()

    @QtCore.Slot()
    def close(self):
        if self._reader is not None:
            try:
                self._reader.close()
            except Exception:
                pass
            self._reader = None


class FrameSource(QtCore.QObject):
    """request(i_cam, frame) answers with the signal frameReady(i_cam, frame, image), at once if the frame is in
    the cache. image is None for frames that cannot be read."""
    frameReady = QtCore.Signal(int, int, object)
    averageReady = QtCore.Signal(int, int, object, bool)  # camera, frames so far, mean or None, 8 bit video

    def __init__(self, videos, cache_frames=40, parent=None):
        """cache_frames: per video; clearly more than player.AHEAD, else frames are dropped before they are shown."""
        super().__init__(parent)
        self._cache = [OrderedDict() for _ in videos]
        self._cache_frames = cache_frames
        self._job = 0  # number of the last average that was asked for
        self._queues, self._threads, self._readers = [_Queue() for _ in videos], [], []
        for i_cam, video in enumerate(videos):
            readers = []
            for _ in range(READERS if video is not None else 0):
                thread = QtCore.QThread(self)
                reader = _Reader(i_cam, video, self._queues[i_cam])
                reader.moveToThread(thread)
                reader.frameRead.connect(self._on_read)
                reader.averaged.connect(self._on_averaged)
                thread.start()
                readers.append(reader)
                self._threads.append(thread)
            self._readers.append(readers)

    def has_video(self, i_cam):
        return bool(self._readers[i_cam])

    def request(self, i_cam, frame, ahead=False):
        """ahead: in addition to what was asked for before. Else, earlier requests are dropped that are still waiting."""
        if not self._readers[i_cam] or frame < 0:
            self.frameReady.emit(i_cam, frame, None)
            return
        cache, queue = self._cache[i_cam], self._queues[i_cam]
        if frame in cache:
            if not ahead:
                queue.clear()
            cache.move_to_end(frame)
            self.frameReady.emit(i_cam, frame, cache[frame])
            return
        queue.add(frame, drop=not ahead)
        for reader in self._readers[i_cam]:
            QtCore.QMetaObject.invokeMethod(reader, 'read', QtCore.Qt.QueuedConnection)

    def average(self, i_cam, frames):
        """Averages frames of a video: answers with averageReady several times, with more and more of the frames.
        Returns whether there is a video."""
        if not self._readers[i_cam] or not frames:
            return False
        reader = self._readers[i_cam][0]  # the others go on with single frames
        self._job += 1
        reader.frames, reader.job = list(frames), self._job
        QtCore.QMetaObject.invokeMethod(reader, 'average', QtCore.Qt.QueuedConnection, QtCore.Q_ARG(int, self._job))
        return True

    def end_average(self, i_cam):
        for reader in self._readers[i_cam]:
            reader.job = 0

    def _on_averaged(self, i_cam, job, n, image, eight_bit):
        if any(reader.job == job for reader in self._readers[i_cam]):
            self.averageReady.emit(i_cam, n, image, eight_bit)

    def _on_read(self, i_cam, frame, image):
        if image is not None:
            cache = self._cache[i_cam]
            cache[frame] = image
            while len(cache) > self._cache_frames:
                cache.popitem(last=False)
        self._queues[i_cam].done(frame)  # only now: until it is in the cache, it must not be read again
        self.frameReady.emit(i_cam, frame, image)

    def close(self):
        for queue in self._queues:
            queue.clear()
        for readers in self._readers:
            for reader in readers:
                reader.job = 0
        for reader in [reader for readers in self._readers for reader in readers]:
            QtCore.QMetaObject.invokeMethod(reader, 'close', QtCore.Qt.BlockingQueuedConnection)
        for thread in self._threads:
            thread.quit()
        for thread in self._threads:
            thread.wait(5000)
        self._readers = [[] for _ in self._readers]
