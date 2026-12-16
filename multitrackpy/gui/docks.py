"""The docks of the window, and the area with the views: Qt docks in a main window of its own, as in bob2. Views can be
dragged to other places, next to each other or out of the window and back, and have no frames inside the main window."""
from math import ceil, sqrt

from PySide6 import QtCore, QtGui, QtWidgets

LEFT = QtCore.Qt.LeftDockWidgetArea
# A tool window: it stays above the main window, and the keys of the main window work in it
FRAME = (QtCore.Qt.Tool | QtCore.Qt.CustomizeWindowHint | QtCore.Qt.WindowTitleHint | QtCore.Qt.WindowSystemMenuHint
         | QtCore.Qt.WindowMaximizeButtonHint | QtCore.Qt.WindowCloseButtonHint)


class Dock(QtWidgets.QDockWidget):
    """A dock that gets the usual window frame when it is taken out of the window. On some desktops (Linux) Qt shows it
    without one, and then it cannot be resized.

    On Wayland, the desktop moves a dock that is dragged out. Qt waits for the end of that while it handles the mouse
    event that started it. The dock must not get a new window meanwhile. Afterwards, Qt does not notice that the button
    was released: all clicks in the program go to the dock, until it gets a release."""

    def __init__(self, title, parent=None):
        super().__init__(title, parent)
        self._mouse_events = 0  # that are being handled
        self._moved_by_desktop = False
        self.topLevelChanged.connect(lambda floating: self._check_frame())

    def _check_drag(self):
        if self._mouse_events:  # timers only run while an event is handled if Qt waits in there
            self._moved_by_desktop = True

    def showEvent(self, event):
        super().showEvent(event)
        self._check_frame()

    def event(self, event):
        if event.type() not in (QtCore.QEvent.MouseMove, QtCore.QEvent.MouseButtonRelease):
            return super().event(event)
        self._mouse_events += 1
        QtCore.QTimer.singleShot(0, self, self._check_drag)
        try:
            return super().event(event)
        finally:
            self._mouse_events -= 1
            if self._moved_by_desktop and not self._mouse_events:
                self._moved_by_desktop = False
                QtCore.QTimer.singleShot(0, self, self._release)
            elif event.type() == QtCore.QEvent.MouseButtonRelease:
                self._check_frame()

    def _release(self):
        """The release of the mouse button that Qt missed."""
        if QtWidgets.QWidget.mouseGrabber() is self:
            cursor = QtCore.QPointF(QtGui.QCursor.pos())
            QtWidgets.QApplication.sendEvent(self, QtGui.QMouseEvent(
                QtCore.QEvent.MouseButtonRelease, self.mapFromGlobal(cursor), cursor, QtCore.Qt.LeftButton,
                QtCore.Qt.NoButton, QtCore.Qt.NoModifier))
            if QtWidgets.QWidget.mouseGrabber() is self:
                self.releaseMouse()
        self._check_frame()

    def _check_frame(self):
        if self._needs_frame():
            QtCore.QTimer.singleShot(200, self, self._give_frame)  # after the release of a double click

    def _needs_frame(self):
        """Not while it is dragged: the frame follows with the release."""
        return (self.isFloating() and self.isVisible() and bool(self.windowFlags() & QtCore.Qt.FramelessWindowHint)
                and not self._mouse_events and QtWidgets.QWidget.mouseGrabber() is not self)

    def _give_frame(self):
        if not self._needs_frame():
            return
        geometry = self.geometry()
        self.setWindowFlags(FRAME)
        self.setGeometry(geometry)
        self.show()


class View(QtWidgets.QWidget):
    """What is in the docks of a ViewRegion: something that shows the current frame."""
    appeared = QtCore.Signal()  # it is shown (again), with the current frame

    def __init__(self, work, parent=None):
        """work: workspace.Workspace."""
        super().__init__(parent)
        self.work, self.session, self.display = work, work.session, work.display
        self.fridx = 0

    def set_frame(self, fridx):
        raise NotImplementedError

    def is_hidden(self):
        """Whether its dock was closed. (Not whether it can be seen: it may be behind others.)"""
        return isinstance(self.parent(), QtWidgets.QDockWidget) and self.parent().isHidden()

    def showEvent(self, event):
        super().showEvent(event)
        QtCore.QTimer.singleShot(0, self, self._appear)

    def _appear(self):
        if self.work.fridx >= 0:
            self.set_frame(self.work.fridx)
            self.appeared.emit()


class ViewRegion(QtWidgets.QMainWindow):
    """Closing the dock of a view hides it; dock.toggleViewAction() is an entry for a menu that shows it again, where it
    was."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(QtCore.Qt.Widget)
        self.setDockOptions(QtWidgets.QMainWindow.AnimatedDocks | QtWidgets.QMainWindow.AllowNestedDocks)
        self.docks = []  # in the order in which they were opened

    def add_view(self, widget, title, name=None):
        """name: identifies the dock in saveState(); default: one that is not in use."""
        names = {dock.objectName() for dock in self.docks}
        if name is None or name in names:
            name = next(f'view{i}' for i in range(len(names) + 1) if f'view{i}' not in names)
        dock = Dock(title, self)
        dock.setObjectName(name)
        dock.setWidget(widget)
        self.addDockWidget(LEFT, dock)
        self.docks.append(dock)
        dock.show()
        return dock

    def dock_of(self, widget):
        return next(dock for dock in self.docks if dock.widget() is widget)

    def close_all(self):
        """Closes all views for good."""
        docks, self.docks = self.docks, []
        for dock in docks:
            dock.widget().close()
            dock.hide()
            self.removeDockWidget(dock)  # it is deleted later: until then, saveState and restoreState must not find it
            dock.setObjectName('')
            dock.deleteLater()

    def tile(self, redock=False):
        """The views in a grid, in the order in which they were opened, without those that are hidden. redock: those
        outside of the window come back; else, they stay where they are."""
        docks = [dock for dock in self.docks if not dock.isHidden() and (redock or not dock.isFloating())]
        if not docks:
            return
        for dock in docks:
            dock.setFloating(False)
            self.removeDockWidget(dock)
        columns = ceil(sqrt(len(docks)))
        rows = [docks[i:i + columns] for i in range(0, len(docks), columns)]
        for above, row in zip([None] + rows, rows):  # first the rows, so that each has the whole width
            self.addDockWidget(LEFT, row[0])
            if above is not None:
                self.splitDockWidget(above[0], row[0], QtCore.Qt.Vertical)
        for row in rows:
            for before, dock in zip(row, row[1:]):
                self.addDockWidget(LEFT, dock)
                self.splitDockWidget(before, dock, QtCore.Qt.Horizontal)
            for dock in row:
                dock.show()
            self.resizeDocks(row, [100] * len(row), QtCore.Qt.Horizontal)
        self.resizeDocks([row[0] for row in rows], [100] * len(rows), QtCore.Qt.Vertical)


class OneUpdate(QtCore.QObject):
    """with OneUpdate(windows): what asks for painting in between is painted afterwards, once per window. (Not
    setUpdatesEnabled: switching it on again paints everything, also what did not change.)"""

    def __init__(self, windows):
        super().__init__()
        self._windows, self._waiting = list(windows), []

    def eventFilter(self, window, event):
        if event.type() != QtCore.QEvent.UpdateRequest:
            return False
        if window not in self._waiting:
            self._waiting.append(window)
        return True

    def __enter__(self):
        for window in self._windows:
            window.installEventFilter(self)
        return self

    def __exit__(self, *error):
        for window in self._windows:
            window.removeEventFilter(self)
        for window in self._waiting:  # Qt takes its own request as sent, and makes no further one
            QtCore.QCoreApplication.postEvent(window, QtCore.QEvent(QtCore.QEvent.UpdateRequest),
                                              QtCore.Qt.LowEventPriority.value)


def paint_at_once(graphics, window):
    """Has everything that a new frame changes painted at once. On its own, Qt sends the whole window to the screen after
    each video and each plot, 9 times per frame, and on some desktops each time waits for the screen. graphics: graphics
    views in this window or in docks outside of it."""
    app = QtCore.QCoreApplication
    with OneUpdate({view.window() for view in graphics} | {window}):
        for view in graphics:
            app.sendPostedEvents(view.scene(), QtCore.QEvent.MetaCall.value)
        app.sendPostedEvents(None, QtCore.QEvent.LayoutRequest.value)
