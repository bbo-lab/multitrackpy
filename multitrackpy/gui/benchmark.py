"""multitrackpy-gui RESULT --benchmark: where the time goes when playing, on this computer and its screen.

Reading the videos, drawing and the 3d view are measured together and on their own."""
import os
import time

from PySide6 import QtCore, QtWidgets

SECONDS = 5


def _wait(seconds):
    loop = QtCore.QEventLoop()
    QtCore.QTimer.singleShot(int(1000 * seconds), loop.quit)
    loop.exec()


class _Updates(QtCore.QObject):
    """Counts how often the window is painted and sent to the screen, and how long that takes."""

    def __init__(self, window):
        super().__init__()
        self.n, self.seconds, self._inside = 0, 0.0, False
        window.installEventFilter(self)

    def eventFilter(self, window, event):
        if event.type() != QtCore.QEvent.UpdateRequest or self._inside:
            return False
        self.n, self._inside = self.n + 1, True
        start = time.perf_counter()
        window.event(event)
        self.seconds += time.perf_counter() - start
        self._inside = False
        return True


class Benchmark:
    def __init__(self, window):
        self.window, self.spent, self.shown, self.updates = window, {}, [], _Updates(window)
        # Every measurement takes other frames, so that none is in a cache
        tracked = window.session.result.fridx
        self.step = min(3000, len(tracked) // 20)
        self.start = int(tracked[len(tracked) // 3])
        window.player.show.connect(lambda fridx: self.shown.append(time.perf_counter()))
        self._timed(window, 'set_frame', 'computing')
        for view in window.views_3d:
            self._timed(view, 'set_frame', 'the 3d view in it')

    def _timed(self, owner, name, label):
        original = getattr(owner, name)

        def call(*args):
            start = time.perf_counter()
            try:
                return original(*args)
            finally:
                self.spent[label] = self.spent.get(label, 0.0) + time.perf_counter() - start

        setattr(owner, name, call)

    def play(self, what, rate=None):
        from multitrackpy.gui.mainwindow import PLAY_RATES
        window = self.window
        self.start += self.step
        window.rate_box.setCurrentIndex(PLAY_RATES.index(rate))
        window.set_frame(self.start)
        _wait(1)
        self.shown.clear()
        self.spent.clear()
        self.updates.n, self.updates.seconds = 0, 0.0
        cpu = time.process_time()
        window.player.start(window.fridx, window.session.frame_range()[1])
        _wait(SECONDS)
        window.player.stop()
        n, cpu = len(self.shown), (time.process_time() - cpu) / SECONDS
        if n < 2:
            print(f"{what:34s} not played", flush=True)
            return
        speed = (n - 1) / (self.shown[-1] - self.shown[0])
        self.spent['painting and sending'] = self.updates.seconds
        parts = ', '.join(f"{name} {1000 * t / n:.1f}" for name, t in self.spent.items())
        print(f"{what:34s} {speed:6.1f} images/s  {1000 / speed:6.1f} ms per image (of these: {parts})  "
              f"CPU {cpu:.2f} cores, {self.updates.n / n:.1f} updates of the window per image", flush=True)

    def read(self):
        """Only reading, as far ahead as when playing."""
        from multitrackpy.gui.player import AHEAD
        window, source = self.window, self.window.source
        self.start += self.step
        cameras = window._cameras_to_read()
        if not cameras:
            return
        counts, loop = dict.fromkeys(cameras, 0), QtCore.QEventLoop()
        begin = time.perf_counter()

        def on_frame(i_cam, frame, image):
            if i_cam not in counts:
                return
            counts[i_cam] += 1
            following = window.session.camera_frame(self.start + counts[i_cam] + AHEAD - 1, i_cam)
            if time.perf_counter() - begin < SECONDS and following >= 0:
                source.request(i_cam, following, ahead=True)
            else:
                loop.quit()

        source.frameReady.disconnect(window._on_frame)
        source.frameReady.connect(on_frame)
        for i_cam in cameras:
            for k in range(AHEAD):
                source.request(i_cam, window.session.camera_frame(self.start + k, i_cam), ahead=True)
        loop.exec()
        seconds = time.perf_counter() - begin
        source.frameReady.disconnect(on_frame)
        source.frameReady.connect(window._on_frame)
        print(f"{'only reading':34s} {min(counts.values()) / seconds:6.1f} images/s", flush=True)
        _wait(1)

    def paint(self):
        """Only painting the videos and plots, into an image that is not sent to the screen."""
        window = self.window
        views = [view.graphics for view in window.video_views if view.can_be_seen()]
        views += [window.timeline.strip_plot, *window.timeline.plots.values()]
        start = time.perf_counter()
        for _ in range(20):
            for view in views:
                view.viewport().grab()
        print(f"{'only painting videos and plots':34s} {1000 * (time.perf_counter() - start) / 20:6.1f} ms per image",
              flush=True)

    def run(self):
        window = self.window
        screen = window.screen()
        print(f"{QtWidgets.QApplication.platformName()}, screen {screen.size().width()} x {screen.size().height()}, scale "
              f"{window.devicePixelRatioF():.2f}, {screen.refreshRate():.0f} Hz, window {window.width()} x "
              f"{window.height()}, {len(window._cameras_to_read())} videos, {len(window.views_3d)} 3d views")
        self.read()
        self.paint()
        self.play("everything, every frame")
        self.play("everything, 25 frames/s", 25)
        images = {view.i_cam: view._image for view in window.video_views}
        request = window.source.request
        window.source.request = lambda i_cam, frame, ahead=False: window.source.frameReady.emit(
            i_cam, frame, images.get(i_cam))
        self.play("without reading")
        if not window.views_3d:
            return
        views_3d, window.views_3d = window.views_3d, []
        self.play("without reading, 3d view still")
        for view in views_3d:
            window.views.dock_of(view).close()
        self.play("without reading, without 3d view")
        window.source.request = request
        self.play("without 3d view")


def run(window):
    """Measures and ends the program, without remembering anything about the window."""
    _wait(2)
    if window.session is None:
        print("No result was opened")
    else:
        window.settings = None
        Benchmark(window).run()
    os._exit(0)  # not through closing: there is nothing to save, and readers may be busy
