"""An open result as the window shows it: what the panels, the views and the playback have in common."""
import numpy as np
from PySide6 import QtCore

from multitrackpy import plugins
from multitrackpy.gui.display import Display
from multitrackpy.naming import CAMERA_SYSTEM, XYPLANE


class Workspace(QtCore.QObject):
    """Attributes:

    session    session.Session: the result and the changes to it
    display    display.Display: what of it is shown where
    fridx      the current frame, see set_frame()
    base       the coordinate system that is chosen in the 3d view, see set_base()
    panels     name -> panels.Panel
    tool       the panel whose tool is switched on, None: none, see use_tool()
    busy       what changes poses in the background, as text: nothing else must change them meanwhile. None: nothing
    playing    whether it is the player that changes the frame now
    """
    frameChanged = QtCore.Signal(int)
    baseChanged = QtCore.Signal(str)
    toolChanged = QtCore.Signal()  # another tool, or it would mark something else: to be emitted by its panel
    changed = QtCore.Signal()  # there is something to save
    raiseWanted = QtCore.Signal(object)  # a panel that has to be seen
    locateWanted = QtCore.Signal()  # the user wants to say where missing files are
    message = QtCore.Signal(str, int)  # for the status bar; milliseconds, 0: until the next one

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session, self.display = session, Display(session.scene, self)
        self.fridx, self.playing = -1, False
        self.base = XYPLANE if XYPLANE in session.scene.systems() else CAMERA_SYSTEM
        self.panels, self.tool, self.busy = {}, None, None
        self._late = []  # panels that were not told about the current frame while playing

    def make_panels(self, classes, states):
        """classes: as panels.available() returns them. states: name -> what Panel.state() returned before."""
        for name, panel_class in classes.items():
            panel = plugins.call(f"Panel {panel_class.__name__}", panel_class, self)
            if panel is not None:
                self.panels[name] = panel
                if states.get(name) is not None:
                    self._call(panel, 'set_state', states[name])

    def panel_states(self):
        """For make_panels() of the next result."""
        return {name: self._call(panel, 'state') for name, panel in self.panels.items()}

    @staticmethod
    def _call(panel, method, *args, default=None):
        """A panel that does not work must not keep the others from working."""
        return plugins.call(f"Panel {type(panel).__name__}", getattr(panel, method), *args, default=default)

    # -----------------------------------------------------------------------------------------------------------------
    def set_frame(self, fridx):
        """Shows another frame everywhere."""
        fridx = int(np.clip(fridx, *self.session.frame_range()))
        if fridx == self.fridx:
            return
        self.fridx, self._late = fridx, []
        for panel in self.panels.values():
            # While playing only what can be seen (behind another tab, it counts as visible), the others afterwards
            if self.playing and panel.visibleRegion().isEmpty():
                self._late.append(panel)
            else:
                self._call(panel, 'set_frame', fridx)
        self.frameChanged.emit(fridx)

    def catch_up(self):
        """Playing has ended: all panels show the current frame."""
        late, self._late = self._late, []
        for panel in late:
            self._call(panel, 'set_frame', self.fridx)

    def set_base(self, base):
        if base and base != self.base:
            self.base = base
            self.baseChanged.emit(base)

    def session_changed(self, by=None):
        """To be called after something was changed in the session. by: the panel that did it, and shows it already."""
        if self.base not in self.session.scene.systems():
            self.set_base(CAMERA_SYSTEM)
        for panel in self.panels.values():
            if panel is not by:
                self._call(panel, 'refresh')
        self.display.scene_changed()  # all views draw again
        self.changed.emit()

    def show_notes(self, *more):
        """Shows what was not found or does not work, and further texts."""
        texts = self.session.notes + list(plugins.problems.values()) + list(more)
        for panel in self.panels.values():
            self._call(panel, 'set_notes', texts)

    # -----------------------------------------------------------------------------------------------------------------
    def use_tool(self, panel, on):
        """Switches the tool of a panel on or off. Another one that was on is switched off."""
        tool = panel if on else None if self.tool is panel else self.tool
        if tool is not self.tool:
            self.tool = tool
            self.toolChanged.emit()
            if tool is not None:
                self.raiseWanted.emit(tool)

    def select_next(self, step):
        """For the tool that is on, or the first one there is."""
        panel = self.tool or next((p for p in self.panels.values() if p.IS_TOOL), None)
        if panel is not None:
            self._call(panel, 'select_next', step)

    def select(self, name, point=None):
        """Selects an object, and maybe one of its points, in the panel that shows it. Returns this panel or None."""
        return next((p for p in self.panels.values() if self._call(p, 'select', name, point, default=False)), None)

    def pick(self, name, point):
        """A point was clicked in a 3d view."""
        panel = self.select(name, point)
        if panel is not None:
            self.raiseWanted.emit(panel)
        self.message.emit(f"{name}: {point}", 5000)

    def draw(self, view):
        """What the panels draw into a video. Returns the names of the layers that they have there."""
        layers = {('panel', name): panel for name, panel in self.panels.items()}
        for layer, panel in layers.items():
            with view.overlay.layer(layer):
                self._call(panel, 'draw', view)
        return set(layers)

    def plots(self):
        return [plot for panel in self.panels.values() for plot in self._call(panel, 'plots', default=[])]

    def close(self):
        for panel in self.panels.values():
            self._call(panel, 'stop')
            panel.deleteLater()
        self.panels, self.tool = {}, None
        self.deleteLater()
