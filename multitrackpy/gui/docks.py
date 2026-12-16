"""The area with the views: Qt docks in a main window of its own, as in bob2. Views can be dragged to other places, next
to each other or out of the window and back, and have no window frames inside the main window."""
from math import ceil, sqrt

from PySide6 import QtCore, QtWidgets

LEFT = QtCore.Qt.LeftDockWidgetArea


class ViewDock(QtWidgets.QDockWidget):
    """The dock of a view. Closing it closes the view for good (a new one comes from the menu)."""

    def closeEvent(self, event):
        region = self.parent()
        if isinstance(region, ViewRegion) and self in region.docks:
            region.docks.remove(self)
            self.widget().close()
            region.removeDockWidget(self)  # it is deleted later: until then, saveState and restoreState must not find it
            self.setObjectName('')
        super().closeEvent(event)


class ViewRegion(QtWidgets.QMainWindow):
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
        dock = ViewDock(title, self)
        dock.setObjectName(name)
        dock.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        dock.setWidget(widget)
        self.addDockWidget(LEFT, dock)
        self.docks.append(dock)
        dock.show()
        return dock

    def dock_of(self, widget):
        return next(dock for dock in self.docks if dock.widget() is widget)

    def close_all(self):
        for dock in list(self.docks):
            dock.close()

    def tile(self):
        """All views in a grid, in the order in which they were opened; those outside of the window come back."""
        if not self.docks:
            return
        for dock in self.docks:
            dock.setFloating(False)
            self.removeDockWidget(dock)
        columns = ceil(sqrt(len(self.docks)))
        rows = [self.docks[i:i + columns] for i in range(0, len(self.docks), columns)]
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


def tool_bar(*widgets):
    """A row of controls for a view. What does not fit is behind an arrow at its end, so that views can be narrow."""
    bar = QtWidgets.QToolBar()
    bar.setMovable(False)
    for widget in widgets:
        bar.addWidget(widget)
    return bar
