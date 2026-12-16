"""Frames of the videos for display: one reader thread per video (reading is slow, e.g. from a network share), a
small cache, and requests that are dropped when a newer one arrived before they were started."""
import logging
import time
from collections import OrderedDict

import numpy as np
from PySide6 import QtCore

logger = logging.getLogger(__name__)


class _Reader(QtCore.QObject):
    """Lives in a thread of its own and reads the frames of one video."""
    frameRead = QtCore.Signal(int, int, object)  # camera, frame, image (None: could not be read)
    opened = QtCore.Signal(int, int)  # camera, number of frames
    averaged = QtCore.Signal(int, int, int, object, bool)  # camera, job, frames so far, mean or None, 8 bit video

    def __init__(self, i_cam, video):
        super().__init__()
        self.i_cam, self.video = i_cam, video
        self.wanted = -1  # set by the main thread: the newest request
        self.job, self.frames = 0, []  # set by the main thread: the average that is wanted, and its frames
        self._reader = None

    def _open(self):
        if self._reader is None:
            from multitrackpy.detection import open_reader
            self._reader = open_reader(self.video)
            self.opened.emit(self.i_cam, len(self._reader))
        return self._reader

    @QtCore.Slot(int)
    def read(self, frame):
        if frame != self.wanted:  # a newer request is waiting already
            return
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

    def __init__(self, videos, cache_frames=24, parent=None):
        super().__init__(parent)
        self._cache = [OrderedDict() for _ in videos]
        self._cache_frames = cache_frames
        self._pending = [None] * len(videos)  # the newest frame that was asked for and is not there yet
        self._job = 0  # number of the last average that was asked for
        self._threads, self._readers = [], []
        self.n_frames = [None] * len(videos)
        for i_cam, video in enumerate(videos):
            reader, thread = None, None
            if video is not None:
                thread = QtCore.QThread(self)
                reader = _Reader(i_cam, video)
                reader.moveToThread(thread)
                reader.frameRead.connect(self._on_read)
                reader.averaged.connect(self._on_averaged)
                reader.opened.connect(self._on_opened)
                thread.start()
            self._threads.append(thread)
            self._readers.append(reader)

    def has_video(self, i_cam):
        return self._readers[i_cam] is not None

    def request(self, i_cam, frame):
        reader = self._readers[i_cam]
        if reader is None or frame < 0:
            self.frameReady.emit(i_cam, frame, None)
            return
        cache = self._cache[i_cam]
        if frame in cache:
            cache.move_to_end(frame)
            self.frameReady.emit(i_cam, frame, cache[frame])
            return
        if self._pending[i_cam] == frame:  # it is being read already
            return
        reader.wanted = self._pending[i_cam] = frame
        QtCore.QMetaObject.invokeMethod(reader, 'read', QtCore.Qt.QueuedConnection, QtCore.Q_ARG(int, frame))

    def average(self, i_cam, frames):
        """Averages frames of a video: answers with averageReady several times, with more and more of the frames.
        Single frames of this video have to wait meanwhile. Returns whether there is a video."""
        reader = self._readers[i_cam]
        if reader is None or not frames:
            return False
        self._job += 1
        reader.frames, reader.job = list(frames), self._job
        QtCore.QMetaObject.invokeMethod(reader, 'average', QtCore.Qt.QueuedConnection, QtCore.Q_ARG(int, self._job))
        return True

    def end_average(self, i_cam):
        if self._readers[i_cam] is not None:
            self._readers[i_cam].job = 0

    def _on_averaged(self, i_cam, job, n, image, eight_bit):
        reader = self._readers[i_cam]
        if reader is not None and reader.job == job:
            self.averageReady.emit(i_cam, n, image, eight_bit)

    def _on_opened(self, i_cam, n_frames):
        self.n_frames[i_cam] = n_frames

    def _on_read(self, i_cam, frame, image):
        if self._pending[i_cam] == frame:
            self._pending[i_cam] = None
        if image is not None:
            cache = self._cache[i_cam]
            cache[frame] = image
            while len(cache) > self._cache_frames:
                cache.popitem(last=False)
        self.frameReady.emit(i_cam, frame, image)

    def close(self):
        for reader, thread in zip(self._readers, self._threads):
            if reader is None:
                continue
            reader.wanted, reader.job = -1, 0
            QtCore.QMetaObject.invokeMethod(reader, 'close', QtCore.Qt.BlockingQueuedConnection)
            thread.quit()
            thread.wait(5000)
        self._readers = [None] * len(self._readers)
