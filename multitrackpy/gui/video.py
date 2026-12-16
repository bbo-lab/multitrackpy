"""Frames of the videos for display: one reader thread per video (reading is slow, e.g. from a network share), a
small cache, and requests that are dropped when a newer one arrived before they were started."""
import logging
from collections import OrderedDict

from PySide6 import QtCore

logger = logging.getLogger(__name__)


class _Reader(QtCore.QObject):
    """Lives in a thread of its own and reads the frames of one video."""
    frameRead = QtCore.Signal(int, int, object)  # camera, frame, image (None: could not be read)
    opened = QtCore.Signal(int, int)  # camera, number of frames

    def __init__(self, i_cam, video):
        super().__init__()
        self.i_cam, self.video = i_cam, video
        self.wanted = -1  # set by the main thread: the newest request
        self._reader = None

    @QtCore.Slot(int)
    def read(self, frame):
        if frame != self.wanted:  # a newer request is waiting already
            return
        image = None
        try:
            if self._reader is None:
                from multitrackpy.detection import open_reader
                self._reader = open_reader(self.video)
                self.opened.emit(self.i_cam, len(self._reader))
            image = self._reader.get_data(frame)
        except Exception as e:  # a frame that cannot be read is shown as missing
            logger.warning(f"{self.video}, frame {frame}: {e}")
        self.frameRead.emit(self.i_cam, frame, image)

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

    def __init__(self, videos, cache_frames=24, parent=None):
        super().__init__(parent)
        self._cache = [OrderedDict() for _ in videos]
        self._cache_frames = cache_frames
        self._pending = [None] * len(videos)  # the newest frame that was asked for and is not there yet
        self._threads, self._readers = [], []
        self.n_frames = [None] * len(videos)
        for i_cam, video in enumerate(videos):
            reader, thread = None, None
            if video is not None:
                thread = QtCore.QThread(self)
                reader = _Reader(i_cam, video)
                reader.moveToThread(thread)
                reader.frameRead.connect(self._on_read)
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
            reader.wanted = -1
            QtCore.QMetaObject.invokeMethod(reader, 'close', QtCore.Qt.BlockingQueuedConnection)
            thread.quit()
            thread.wait(5000)
        self._readers = [None] * len(self._readers)
