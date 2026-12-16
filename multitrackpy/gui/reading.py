"""Which images are read for the video views: those of the current frame, those that the player needs next, and averages."""
from PySide6 import QtCore

from multitrackpy.gui.average import Averages
from multitrackpy.gui.video import FrameSource


class Reading(QtCore.QObject):
    """For one open result. It also tells the video views which frame they show, right before it asks for the images."""

    def __init__(self, work, player, parent=None):
        """work: workspace.Workspace. player: player.Player, which says what it needs, and is told what is there."""
        super().__init__(parent)
        session = work.session
        self.work, self.player, self.views = work, player, []  # views: videoview.VideoView
        self.source = FrameSource([v if found else None for v, found in zip(session.videos, session.video_found)]
                                  + [None] * (session.n_cams - len(session.videos)), parent=self)
        self.averages = Averages(self)
        self._awaited = {}  # frame index -> {camera: frame of its video}, what is being read for the player
        self.source.frameReady.connect(self._on_frame)
        work.frameChanged.connect(self._on_frame_changed)
        player.load.connect(self._load)
        player.playingChanged.connect(self._on_playing)

    def add(self, view):
        """A new view. It gets its image when it is shown."""
        self.views.append(view)
        view.appeared.connect(lambda: self.update(view))
        self.averages.add(view)

    def cameras(self):
        """The cameras that frames are needed of: those with a view on the screen that shows single frames."""
        return sorted({view.i_cam for view in self.views if view.can_be_seen()} - set(self.averages.shown))

    def update(self, view):
        """Gets the image of the current frame for a view that did not have it."""
        if view.i_cam not in self.averages.shown:
            self.source.request(view.i_cam, view.frame)
            self.player.moved(self.work.fridx)  # this request may have replaced the one that the player waits for

    def _on_frame_changed(self, fridx):
        for view in self.views:
            if not view.is_hidden():  # else when it is shown again
                view.set_frame(fridx)
        for i_cam in self.cameras():
            self.source.request(i_cam, self.work.session.camera_frame(fridx, i_cam), ahead=self.work.playing)
        if not self.work.playing:
            self.player.moved(fridx)

    def _on_frame(self, i_cam, frame, image):
        for view in self.views:
            if view.i_cam == i_cam:
                view.set_image(frame, image)
        for fridx, cameras in list(self._awaited.items()):
            if cameras.get(i_cam) == frame:
                del cameras[i_cam]
                if not cameras and self._awaited.pop(fridx, None) is not None:
                    self.player.loaded(fridx)

    def _load(self, fridx):
        """Reads the images of a frame that is not shown yet; they wait in the cache of the source."""
        wanted = {i_cam: self.work.session.camera_frame(fridx, i_cam) for i_cam in self.cameras()}
        self._awaited = {f: cameras for f, cameras in self._awaited.items() if f in self.player.planned}
        if not wanted:
            self.player.loaded(fridx)
            return
        self._awaited[fridx] = dict(wanted)
        for i_cam, frame in wanted.items():
            self.source.request(i_cam, frame, ahead=len(self.player.planned) > 1)  # the first one: drops what is waiting

    def _on_playing(self, on):
        self._awaited = {}

    def close(self):
        self.player.load.disconnect(self._load)
        self.player.playingChanged.disconnect(self._on_playing)
        self.views = []
        self.source.close()
        self.deleteLater()
