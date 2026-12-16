"""What is shown where (the state behind the scene list), and in which colours."""
from PySide6 import QtCore

from multitrackpy import scene as sc
from multitrackpy.gui.tone import Tone
from multitrackpy.naming import CAMERA_SYSTEM, LEDS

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
        self.tones = {}  # camera -> tone.Tone (contrast and gamma of its video), if it is not the default
        self.shown = {VIEW_3D: set(), VIEW_VIDEO: set()}
        self.window = None  # trajectories: frames before and after the current one (None: the whole recording)
        self._cache = {}
        for key in ((sc.OBJECT, LEDS), (sc.SYSTEM, CAMERA_SYSTEM), (sc.CAMERAS, sc.POSITIONS)):
            self.shown[VIEW_3D].add(key)
        self.shown[VIEW_VIDEO].add((sc.OBJECT, LEDS))
        for name, data in scene.objects.items():
            if name != LEDS:
                self.shown[VIEW_3D].add((sc.OBJECT, name))
                self.shown[VIEW_VIDEO].add((sc.OBJECT, name))

    def is_shown(self, key, where):
        return key in self.shown[where]

    def set_shown(self, key, where, on):
        if on != (key in self.shown[where]):
            (self.shown[where].add if on else self.shown[where].discard)(key)
            self.changed.emit()

    def tone(self, i_cam):
        return self.tones.get(i_cam, Tone())

    def set_tone(self, i_cam, tone):
        """Contrast and gamma of the video of a camera, in all of its views."""
        self.tones[i_cam] = tone
        self.toneChanged.emit(i_cam)

    def set_window(self, window):
        self.window = window
        self.scene_changed()

    def scene_changed(self):
        """To call when objects or transformations of the scene changed."""
        self._cache = {}
        self.changed.emit()

    def color(self, key):
        what, name = key
        if what in (sc.OBJECT, sc.OBJECT_TRAJECTORY) and name in self.scene.objects:
            return _PALETTE[list(self.scene.objects).index(name) % len(_PALETTE)]
        if what == sc.SYSTEM_TRAJECTORY:
            return _PALETTE[(3 + sc.SYSTEMS.index(name)) % len(_PALETTE)]
        return _GREY

    def geometry(self, key, base, fridx):
        """(primitives, stamp): scene.geometry with the settings of the display. Whole trajectories do not depend
        on the frame and are kept; the stamp changes when the primitives may have changed."""
        whole = key[0] in (sc.OBJECT_TRAJECTORY, sc.SYSTEM_TRAJECTORY) and self.window is None
        if not whole:
            return self.scene.geometry(key, base, fridx, window=self.window), (id(self._cache), fridx)
        if (key, base) not in self._cache:
            self._cache[(key, base)] = self.scene.geometry(key, base, fridx, window=None)
        return self._cache[(key, base)], (id(self._cache), None)
