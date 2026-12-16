"""The panels around the views. Every file in this folder is one (see multitrackpy/plugins.py), with all that belongs to it:
its dock, its entries in the menus, its tool for the mouse in the videos and what it draws there. For example height.py:

    import numpy as np
    from PySide6 import QtWidgets
    from multitrackpy.gui.panels import Action, Panel

    class HeightPanel(Panel):
        TITLE, AREA = 'Height', 'right'
        ACTIONS = [Action('&Go', "To the highest position", lambda panel: panel.go())]

        def __init__(self, work):
            super().__init__(work)
            self.label = QtWidgets.QLabel()
            QtWidgets.QVBoxLayout(self).addWidget(self.label)

        def refresh(self):
            i = self.session.index(self.work.fridx)
            self.label.setText("not tracked" if i is None else f"z = {self.session.result.t[i, 2]:.2f}")

        def go(self):
            self.work.set_frame(self.session.result.fridx[np.nanargmax(self.session.result.t[:, 2])])

Panels do not know each other. They share the Workspace (gui/workspace.py): it says which frame is shown, and a panel
that changed something in the session calls work.session_changed(), so that all others show it.
"""
from dataclasses import dataclass
from typing import Callable

from PySide6 import QtWidgets

from multitrackpy import plugins


@dataclass(frozen=True)
class Action:
    """An entry in a menu. Without text: a line between entries."""
    menu: str  # its title, with "&" before the letter that opens it. 'A/B': the menu B within the menu A
    text: str = None
    run: Callable = None  # run(panel)
    shortcut: str = None
    tip: str = None


class Panel(QtWidgets.QWidget):
    """One is made for each result that is opened."""
    TITLE = None  # of the dock, and in the menu "Views". None: there is no dock, e.g. for a tool without settings
    AREA = 'left'  # where the dock is at first: 'left', 'right', 'top' or 'bottom'
    BEHIND = None  # another panel (name of its file): at the same place as a tab, behind it
    SIZE = None  # width of the dock at the sides, height above and below
    ACTIONS = ()
    IS_TOOL = False  # whether it does something with the mouse in the videos

    def __init__(self, work):
        super().__init__()
        self.work, self.session, self.display = work, work.session, work.display

    # What there is to show. It is enough to have refresh(), the others are for panels that have less to do
    def refresh(self):
        """Shows everything as it is now. Called after a change in the session that was not made by this panel."""

    def set_frame(self, fridx):
        """Another frame is shown."""
        self.refresh()

    def set_notes(self, texts):
        """What the user should know, e.g. that files were not found."""

    def plots(self):
        """Graphics views (pyqtgraph) that change with every frame: they are painted together with the videos."""
        return []

    def state(self):
        """What is remembered for the next result and, if the user wants that, for the next start (for JSON)."""

    def set_state(self, state):
        """What state() returned, possibly that of another version."""

    def stop(self):
        """The result is closed: ends what runs in the background."""

    def select(self, name, point=None):
        """An object, and maybe one of its points, was chosen somewhere else. Returns whether this panel shows it."""
        return False

    # The tool. Coordinates are pixels of the video of camera i_cam, tolerance is how far the mouse may be away
    def tool_button(self, text, tip):
        """The button that switches the tool on and off. There is one tool at a time."""
        button = QtWidgets.QToolButton(text=text, checkable=True)
        button.setToolTip(tip)
        button.toggled.connect(lambda on: self.work.use_tool(self, on))
        self.work.toolChanged.connect(lambda: button.setChecked(self.work.tool is self))
        return button

    def active(self):
        """Whether the tool is switched on and has something to do."""
        return self.work.tool is self

    def click(self, fridx, i_cam, x, y, remove=False, tolerance=10.0):
        """A click with the left button, or with the right one (remove). Returns whether something changed."""
        return False

    def grab(self, fridx, i_cam, x, y, tolerance=10.0):
        """What is there that can be dragged (for drop()), None if there is nothing: the image is moved then."""
        return None

    def drop(self, grabbed, fridx, i_cam, x, y, tolerance=10.0):
        """What grab() returned was dragged to (x, y)."""

    def select_next(self, step=1):
        """Selects what the tool marks next."""

    def draw(self, view):
        """Draws into a video (videoview.VideoView) with view.overlay, over the things of the scene. If that depends on
        more than the session and the frame, work.toolChanged has to be emitted when it changes."""


def available():
    """The panels of all files: name of the file -> class."""
    found = {}
    for module in plugins.modules(__name__):
        classes = [c for c in vars(module).values()
                   if isinstance(c, type) and issubclass(c, Panel) and c.__module__ == module.__name__]
        if len(classes) == 1:
            found[module.__name__.rpartition('.')[2]] = classes[0]
        else:
            plugins.report(module.__name__, ValueError(f"it has {len(classes)} classes that are a Panel, not one"))
    return found
