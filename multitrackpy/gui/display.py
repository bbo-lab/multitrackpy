"""What is shown where (the state behind the scene list), and in which colours."""
from numbers import Integral

from PySide6 import QtCore

from multitrackpy.gui.tone import Tone

VIEW_3D, VIEW_VIDEO = '3d', 'video'
AXIS_COLORS = {'x': (230, 60, 60), 'y': (60, 190, 60), 'z': (70, 110, 240)}
_PALETTE = [(255, 200, 0), (0, 200, 255), (255, 110, 200), (150, 230, 90), (255, 140, 50), (180, 150, 255),
            (90, 220, 190), (240, 240, 120)]
_GREY = (170, 170, 170)


class Display(QtCore.QObject):
    """Which things of the scene are shown in the 3d views and in the videos. The toggles apply to all views."""
    changed = QtCore.Signal()
    toneChanged = QtCore.Signal(int)  # camera

    def __init__(self, scene, parent=None):
        super().__init__(parent)
        self.scene = scene
        self.tones = {}  # camera -> tone.Tone (range and gamma of its video), if it is not the default
        self.shown = {VIEW_3D: set(), VIEW_VIDEO: set()}
        self.window = None  # trajectories: frames before and after the current one (None: the whole recording)
        self._cache, self._version = {}, 0  # geometry that does not depend on the frame; counts the changes of the scene
        for item in scene.items():
            for where in item.shown:
                self.shown[where].add(item.key)

    def is_shown(self, key, where):
        return key in self.shown[where]

    def set_shown(self, key, where, on):
        if on != (key in self.shown[where]):
            (self.shown[where].add if on else self.shown[where].discard)(key)
            self.changed.emit()

    def tone(self, i_cam):
        return self.tones.get(i_cam, Tone())

    def set_tone(self, i_cam, tone):
        """Range and gamma of the video of a camera, in all of its views."""
        self.tones[i_cam] = tone
        self.toneChanged.emit(i_cam)

    def set_window(self, window):
        self.window = window
        self.scene_changed()

    def scene_changed(self):
        """To call when objects or transformations of the scene changed."""
        self._cache, self._version = {}, self._version + 1
        self.changed.emit()

    def color(self, key):
        color = self.scene.color(key)
        return _GREY if color is None else _PALETTE[color % len(_PALETTE)] if isinstance(color, Integral) else tuple(color)

    def geometry(self, key, base, fridx):
        """(primitives, stamp): scene.geometry with the settings of the display. What does not depend on the frame, such as
        whole trajectories and what does not move in `base`, is kept; the stamp changes when the primitives may have
        changed."""
        if not self.scene.still(key, base, self.window):
            return self.scene.geometry(key, base, fridx, window=self.window), (self._version, fridx)
        if (key, base) not in self._cache:
            self._cache[(key, base)] = self.scene.geometry(key, base, fridx, window=self.window)
        return self._cache[(key, base)], (self._version, None)
