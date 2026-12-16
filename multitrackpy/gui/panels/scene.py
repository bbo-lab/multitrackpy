"""The scene list: one row per thing that can be shown, with icons that say where it is displayed (3d views,
videos), in the manner of the object list of Blender."""
from PySide6 import QtCore, QtGui, QtWidgets

from multitrackpy.gui.display import VIEW_3D, VIEW_VIDEO
from multitrackpy.gui.panels import Panel

ORDER = 10
COLUMNS = {1: VIEW_3D, 2: VIEW_VIDEO}
_KEY = QtCore.Qt.UserRole


def _icon(where, on, palette):
    """A small cube (3d) or a film frame (video): coloured when on, grey when off, in white on a selected row (whose
    background has the colour of 'on'), and faint on rows that cannot be switched."""
    icon = QtGui.QIcon()
    roles = QtGui.QPalette
    for mode, role, alpha in (
            (QtGui.QIcon.Normal, roles.Highlight if on else roles.Text, 255 if on else 90),
            (QtGui.QIcon.Selected, roles.HighlightedText, 255 if on else 110),
            (QtGui.QIcon.Disabled, roles.Text, 35)):
        color = QtGui.QColor(palette.color(role))
        color.setAlpha(alpha)
        icon.addPixmap(_pixmap(where, on, color), mode)
    return icon


def _pixmap(where, on, color):
    size = 18
    pixmap = QtGui.QPixmap(size, size)
    pixmap.fill(QtCore.Qt.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    painter.setPen(QtGui.QPen(color, 1.4))
    if where == VIEW_3D:
        front, back = QtCore.QRectF(3, 7, 8, 8), QtCore.QRectF(7, 3, 8, 8)
        painter.drawRect(front)
        painter.drawRect(back)
        for a, b in ((front.topLeft(), back.topLeft()), (front.topRight(), back.topRight()),
                     (front.bottomLeft(), back.bottomLeft()), (front.bottomRight(), back.bottomRight())):
            painter.drawLine(a, b)
    else:
        painter.drawRoundedRect(QtCore.QRectF(2.5, 4.5, 13, 9), 1.5, 1.5)
        if on:
            painter.setBrush(color)
        painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(7, 6.5), QtCore.QPointF(7, 11.5), QtCore.QPointF(11.5, 9)]))
    painter.end()
    return pixmap


class ScenePanel(Panel):
    """Nothing to do for frames and changes: the list follows the display."""
    TITLE, SIZE = "Scene", 260

    def __init__(self, work):
        super().__init__(work)
        self.list = SceneList(self.session, self.display)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.list)


class SceneList(QtWidgets.QTreeWidget):
    def __init__(self, session, display, parent=None):
        super().__init__(parent)
        self.session, self.display = session, display
        self.setColumnCount(3)
        self.setHeaderLabels(['Scene', '3d', 'video'])
        self.setRootIsDecorated(True)
        self.setUniformRowHeights(True)
        self.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        header = self.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        for column in COLUMNS:
            header.setSectionResizeMode(column, QtWidgets.QHeaderView.Fixed)
            self.setColumnWidth(column, 40)
            self.headerItem().setTextAlignment(column, QtCore.Qt.AlignCenter)
        self._icons = {(where, on): _icon(where, on, self.palette()) for where in COLUMNS.values()
                       for on in (False, True)}
        self._rows = {}
        self._painting = None  # (column, on) while the mouse is dragged down the icons
        display.changed.connect(self.refresh)
        self.rebuild()

    def rebuild(self):
        """Builds the rows from the scene."""
        self.clear()
        self._rows, groups = {}, {}
        for item in self.session.scene.items():
            if item.group not in groups:
                groups[item.group] = QtWidgets.QTreeWidgetItem(self, [item.group])
                font = groups[item.group].font(0)
                font.setBold(True)
                groups[item.group].setFont(0, font)
            parent = self._rows[item.parent] if item.parent in self._rows else groups[item.group]
            row = QtWidgets.QTreeWidgetItem(parent, [item.label])
            row.setData(0, _KEY, item)
            self._rows[item.key] = row
        self.expandAll()
        self.refresh()

    def _columns(self, item):
        return [c for c, where in COLUMNS.items() if where == VIEW_3D or item.in_videos]

    def refresh(self):
        scene = self.session.scene
        if list(self._rows) != [item.key for item in scene.items()]:
            self.rebuild()
            return
        systems = scene.systems()
        for key, row in self._rows.items():
            item = row.data(0, _KEY)
            defined = any(scene.available(key, base) for base in systems)
            row.setDisabled(not defined)
            row.setToolTip(0, '' if defined else "Not defined (yet), or it does not move in any coordinate system")
            for column in self._columns(item):
                on = self.display.is_shown(key, COLUMNS[column])
                row.setIcon(column, self._icons[(COLUMNS[column], on)])
                row.setToolTip(column, f"Shown in the {'3d views' if column == 1 else 'videos'}: click to switch")
        for i in range(self.topLevelItemCount()):
            group = self.topLevelItem(i)
            for column, where in COLUMNS.items():
                keys = [k for k in self._keys_below(group) if column in self._columns(self._rows[k].data(0, _KEY))]
                if keys:
                    group.setIcon(column, self._icons[(where, all(self.display.is_shown(k, where) for k in keys))])

    def _keys_below(self, row):
        keys = []
        for i in range(row.childCount()):
            child = row.child(i)
            item = child.data(0, _KEY)
            if item is not None:
                keys.append(item.key)
            keys += self._keys_below(child)
        return keys

    # Pressing on an icon switches it; dragging on from there gives the other rows the same state, as in Blender
    def mousePressEvent(self, event):
        pos = event.position().toPoint()
        row, column = self.itemAt(pos), self.columnAt(pos.x())
        if event.button() != QtCore.Qt.LeftButton or row is None or column not in COLUMNS:
            super().mousePressEvent(event)
            return
        self._on_click(row, column)
        item = row.data(0, _KEY)
        keys = [item.key] if item is not None else [
            k for k in self._keys_below(row) if column in self._columns(self._rows[k].data(0, _KEY))
            and not self._rows[k].isDisabled()]
        on = bool(keys) and all(self.display.is_shown(k, COLUMNS[column]) for k in keys)
        self._painting = column, on

    mouseDoubleClickEvent = mousePressEvent

    def mouseMoveEvent(self, event):
        if self._painting is None:
            super().mouseMoveEvent(event)
            return
        column, on = self._painting
        row = self.itemAt(event.position().toPoint())
        item = None if row is None else row.data(0, _KEY)
        if item is not None and column in self._columns(item) and not row.isDisabled():
            self.display.set_shown(item.key, COLUMNS[column], on)

    def mouseReleaseEvent(self, event):
        if self._painting is None:
            super().mouseReleaseEvent(event)
        self._painting = None

    def _on_click(self, row, column):
        if column not in COLUMNS:
            return
        where, item = COLUMNS[column], row.data(0, _KEY)
        if item is None:  # a group: switches all rows below it
            keys = [k for k in self._keys_below(row) if column in self._columns(self._rows[k].data(0, _KEY))
                    and not self._rows[k].isDisabled()]
            on = not all(self.display.is_shown(k, where) for k in keys)
            for key in keys:
                self.display.set_shown(key, where, on)
        elif column in self._columns(item) and not row.isDisabled():
            self.display.set_shown(item.key, where, not self.display.is_shown(item.key, where))
