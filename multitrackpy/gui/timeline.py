"""Timeline: the angles of the head, a quality measure, the status of every frame as a strip, and the current frame."""
import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from multitrackpy import results
from multitrackpy.geometry import yaw_pitch_roll
from multitrackpy.naming import ANAT, CAMERA_SYSTEM, TRACKING_LEDS

MAX_COLUMNS = 4000
# Name, column of yaw_pitch_roll, colour, tip
ANGLES = (('pitch', 1, (235, 70, 70), "Positive: nose up"), ('roll', 2, (60, 170, 60), "Positive: right side down"),
          ('yaw', 0, (80, 130, 250), "Positive: turned to the left, seen from above"))
STATUS_COLORS = {results.STATUS_FAILED: (200, 60, 60), results.STATUS_OK: (60, 150, 80),
                 results.STATUS_RESOLVED: (70, 130, 200), results.STATUS_AMBIGUOUS: (230, 160, 40),
                 results.STATUS_MANUAL: (170, 110, 220)}
# If several frames share a column of the strip, the one that needs attention most is shown
_PRIORITY = [results.STATUS_OK, results.STATUS_RESOLVED, results.STATUS_MANUAL, results.STATUS_AMBIGUOUS,
             results.STATUS_FAILED]


def status_strip(fridx, status, first, last, n_columns=MAX_COLUMNS):
    """Colours (n, 3) uint8 of a strip over the frames first..last, and the number of frames per column. Frames
    that the result does not have are dark."""
    n_frames = last - first + 1
    per_column = max(1, int(np.ceil(n_frames / n_columns)))
    n = int(np.ceil(n_frames / per_column))
    rank = np.full(n * per_column, -1, dtype=int)
    order = np.zeros(max(_PRIORITY) + 1, dtype=int)
    order[_PRIORITY] = np.arange(len(_PRIORITY))
    inside = (fridx >= first) & (fridx <= last)
    rank[np.asarray(fridx)[inside] - first] = order[np.asarray(status)[inside]]
    worst = rank.reshape(n, per_column).max(axis=1)
    colors = np.full((n, 3), 40, dtype=np.uint8)
    for i, state in enumerate(_PRIORITY):
        colors[worst == i] = STATUS_COLORS[state]
    return colors, per_column


class Timeline(QtWidgets.QWidget):
    frameChosen = QtCore.Signal(int)

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.first, self.last = session.frame_range()
        result = session.result

        self.plot = pg.PlotWidget()
        self.plot.setMenuEnabled(False)
        self.plot.setMouseEnabled(x=True, y=False)
        self.plot.showAxis('left', True)
        self.plot.setLabel('bottom', 'frame')
        for axis in ('left', 'bottom'):
            self.plot.getAxis(axis).enableAutoSIPrefix(False)  # frame numbers as they are, not in thousands
        self.plot.setLimits(xMin=self.first - 1, xMax=self.last + 1)
        self.curve = self.plot.plot(pen=pg.mkPen((200, 200, 200), width=1), connect='finite')
        self.strip = pg.ImageItem(axisOrder='row-major')
        self.strip.setZValue(-10)
        self.plot.addItem(self.strip)
        self._strip_y = (0.0, 1.0)
        self.plot.getPlotItem().vb.sigXRangeChanged.connect(lambda *args: self._update_strip())
        self.cursor = pg.InfiniteLine(pos=self.first, angle=90, movable=True, pen=pg.mkPen((255, 255, 255), width=2))
        self.cursor.setZValue(20)
        self.plot.addItem(self.cursor)
        self.cursor.sigPositionChanged.connect(lambda: self._on_cursor(self.cursor))
        self.plot.scene().sigMouseClicked.connect(lambda event: self._on_click(event, self.plot))

        # The angles of the head, above and with the same frames
        self.angle_plot = pg.PlotWidget()
        self.angle_plot.setMenuEnabled(False)
        self.angle_plot.setMouseEnabled(x=True, y=False)
        self.angle_plot.setXLink(self.plot)
        self.angle_plot.setLabel('left', 'degrees')
        self.angle_plot.getAxis('bottom').setStyle(showValues=False)
        for plot in (self.plot, self.angle_plot):
            plot.getAxis('left').setWidth(58)  # the frames are at the same place in both
            plot.setMinimumHeight(60)
        self.angle_plot.getAxis('left').enableAutoSIPrefix(False)
        self.angle_plot.setLimits(xMin=self.first - 1, xMax=self.last + 1)
        self.angle_plot.addLine(y=0, pen=pg.mkPen((90, 90, 90), width=1))
        self.angle_cursor = pg.InfiniteLine(pos=self.first, angle=90, movable=True,
                                            pen=pg.mkPen((255, 255, 255), width=2))
        self.angle_cursor.setZValue(20)
        self.angle_plot.addItem(self.angle_cursor)
        self.angle_cursor.sigPositionChanged.connect(lambda: self._on_cursor(self.angle_cursor))
        self.angle_plot.scene().sigMouseClicked.connect(lambda event: self._on_click(event, self.angle_plot))
        self.angle_plot.getPlotItem().vb.sigXRangeChanged.connect(lambda *args: self._draw_angles())
        self.base, self.angles = CAMERA_SYSTEM, None  # see set_base; (n, 3) for the frames of the result
        self._fridx, self._angles_from = self.first, None  # the transformation that the angles are from
        self.angle_boxes, self.angle_curves = {}, {}
        for name, _, color, tip in ANGLES:
            self.angle_curves[name] = self.angle_plot.plot(pen=pg.mkPen(color, width=1))
            box = self.angle_boxes[name] = QtWidgets.QCheckBox(name)
            box.setChecked(True)
            box.setToolTip(tip)
            box.setStyleSheet(f"color: rgb{color}; font-weight: bold;")
            box.toggled.connect(lambda on: self._show_angles())
        self.angle_info = QtWidgets.QLabel()
        self.angle_info.setWordWrap(True)

        self.measure = QtWidgets.QComboBox()
        names = [name for name, values in result.quality.items() if np.any(np.isfinite(values))]
        self.measure.addItems(names)
        self.measure.setToolTip("Quality measure that is plotted")
        self.measure.currentTextChanged.connect(self._plot_measure)
        # Coloured boxes, not a character for them: one that the font does not have made Qt crash on some desktops
        legend = QtWidgets.QHBoxLayout()
        legend.setSpacing(4)
        for status, name in results.STATUS_NAMES.items():
            box = QtGui.QPixmap(9, 9)
            box.fill(QtGui.QColor(*STATUS_COLORS[status]))
            label = QtWidgets.QLabel()
            label.setPixmap(box)
            legend.addWidget(label)
            legend.addWidget(QtWidgets.QLabel(name))
        legend.addStretch(1)
        side = QtWidgets.QVBoxLayout()
        for box in self.angle_boxes.values():
            side.addWidget(box)
        side.addWidget(self.angle_info)
        side.addStretch(1)
        side.addWidget(self.measure)
        side.addLayout(legend)
        plots = QtWidgets.QVBoxLayout()
        plots.setSpacing(2)
        plots.addWidget(self.angle_plot, 1)
        plots.addWidget(self.plot, 1)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.addLayout(plots, 1)
        layout.addLayout(side)
        self.update_angles()
        self._plot_measure(self.measure.currentText())
        # Start with what was tracked (zooming out shows the whole recording)
        tracked = (int(result.fridx.min()), int(result.fridx.max())) if len(result.fridx) else (self.first, self.last)
        self.plot.setXRange(*tracked, padding=0.03)

    def _plot_measure(self, name):
        result = self.session.result
        low, high = 0.0, 1.0
        if name:
            fridx, values = np.asarray(result.fridx), np.asarray(result.quality[name], dtype=float)
            step = max(1, int(np.ceil(len(values) / (4 * MAX_COLUMNS))))
            if step > 1:  # the worst value of each group of frames: the lowest, for the rms the highest
                n = len(values) // step * step
                grouped = values[:n].reshape(-1, step)
                # fmax and fmin: without NaN, unless the whole group has no value (a warning with nanmax and nanmin)
                values = (np.fmax if name in ('rms', 'n_unexplained') else np.fmin).reduce(grouped, axis=1)
                fridx = fridx[:n:step]
            self.curve.setData(fridx, values)
            finite = values[np.isfinite(values)]
            if len(finite):
                low, high = float(finite.min()), float(finite.max())
                high = high if high > low else low + 1.0
        else:
            self.curve.setData([], [])
        height = 0.08 * (high - low)
        self._strip_y = (low - 2.5 * height, 2 * height)
        self.plot.setYRange(low - 2.5 * height, high, padding=0.02)
        self.plot.setLabel('left', name or '')
        self._update_strip()

    def _update_strip(self):
        """The status strip for the frames that are visible, so that single frames show when zoomed in."""
        (x0, x1), _ = self.plot.getPlotItem().vb.viewRange()
        first, last = max(self.first, int(np.floor(x0))), min(self.last, int(np.ceil(x1)))
        if last < first:
            return
        fridx = np.asarray(self.session.result.fridx)
        a, b = np.searchsorted(fridx, [first, last + 1])
        colors, per_column = status_strip(fridx[a:b], self.session.result.status[a:b], first, last, 2000)
        self.strip.setImage(colors[None, :, :], autoLevels=False, levels=(0, 255))
        self.strip.setRect(QtCore.QRectF(first - 0.5, self._strip_y[0], len(colors) * per_column, self._strip_y[1]))

    def refresh(self):
        """Shows the poses of the result as they are now."""
        self._plot_measure(self.measure.currentText())
        self.update_angles()

    # -----------------------------------------------------------------------------------------------------------------
    def set_base(self, base):
        """The coordinate system that the angles of the head are shown in."""
        self.base = base
        self.update_angles()

    def update_angles(self):
        """Pitch, roll and yaw of anat, or of tracking_leds as long as anat is not defined, as they are now."""
        scene = self.session.scene
        source = ANAT if scene.transformation(ANAT, CAMERA_SYSTEM) is not None else TRACKING_LEDS
        tr = scene.transformation(source, self.base)
        if tr is not None and tr is self._angles_from:
            return  # nothing changed
        self._angles_from = tr
        moves = tr is not None and tr.dynamic
        self.angles = yaw_pitch_roll(tr.R) if moves else None
        self.angle_info.setText(f"{source} in {self.base}" if moves else f"{source} does not move in {self.base}")
        self._show_angles()

    def _show_angles(self):
        shown = [k for name, k, _, _ in ANGLES if self.angle_boxes[name].isChecked()]
        values = np.zeros(0) if self.angles is None else self.angles[:, shown]
        values = values[np.isfinite(values)]
        if len(values):
            self.angle_plot.setYRange(float(values.min()), float(values.max()), padding=0.05)
        self._draw_angles()
        self._write_angles()

    def _draw_angles(self):
        """The curves for the frames that are visible: when zoomed in, every frame."""
        (x0, x1), _ = self.angle_plot.getPlotItem().vb.viewRange()
        fridx = np.asarray(self.session.result.fridx)
        a, b = np.searchsorted(fridx, [x0, x1])
        a, b = max(a - 1, 0), min(b + 1, len(fridx))
        step = max(1, int(np.ceil((b - a) / (2 * MAX_COLUMNS))))
        for name, k, _, _ in ANGLES:
            if self.angles is None or not self.angle_boxes[name].isChecked() or b <= a:
                self.angle_curves[name].setData([], [])
                continue
            values = self.angles[a:b:step, k]
            with np.errstate(invalid='ignore'):  # no line through gaps, and none from 180 to -180 degrees
                connect = np.append(np.abs(np.diff(values)) < 180, False)
            self.angle_curves[name].setData(fridx[a:b:step], np.nan_to_num(values), connect=connect.astype(np.int32))

    def _write_angles(self):
        """The angles at the current frame."""
        index = self.session.index(self._fridx)
        for name, k, _, _ in ANGLES:
            value = np.nan if self.angles is None or index is None else self.angles[index, k]
            self.angle_boxes[name].setText(f"{name} {value:.1f}°" if np.isfinite(value) else name)

    def set_frame(self, fridx):
        self._fridx = fridx
        for cursor in (self.cursor, self.angle_cursor):
            cursor.blockSignals(True)
            cursor.setValue(fridx)
            cursor.blockSignals(False)
        self._write_angles()

    def _on_cursor(self, cursor):
        self.frameChosen.emit(int(np.clip(round(cursor.value()), self.first, self.last)))

    def _on_click(self, event, plot):
        if event.button() == QtCore.Qt.LeftButton and plot.sceneBoundingRect().contains(event.scenePos()):
            x = plot.getPlotItem().vb.mapSceneToView(event.scenePos()).x()
            self.frameChosen.emit(int(np.clip(round(x), self.first, self.last)))
