"""Timeline: the status of every frame as a strip, and above it plots that can be chosen: the angles of the head, quality
measures. All have the same frames and show the current one."""
import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from multitrackpy import results
from multitrackpy.geometry import yaw_pitch_roll
from multitrackpy.naming import ANAT, CAMERA_SYSTEM, TRACKING_LEDS

MAX_COLUMNS = 4000  # of the strip
MAX_POINTS = 2000  # of a curve, at most what a screen can show: they are drawn again whenever the cursor moves
ANGLE_PLOT = 'angles'
# Name, column of yaw_pitch_roll, colour, tip
ANGLES = (('pitch', 1, (235, 70, 70), "Positive: nose up"), ('roll', 2, (60, 170, 60), "Positive: right side down"),
          ('yaw', 0, (80, 130, 250), "Positive: turned to the left, seen from above"))
_ANGLE = {name: (column, color) for name, column, color, _ in ANGLES}
HIGH_IS_BAD = ('rms', 'n_unexplained')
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


def _part(fridx, x0, x1, n_points):
    """(start, stop, step) of what a curve shows between the frames x0 and x1: one value for every step frames, at the
    same frames when the view is moved."""
    a, b = np.searchsorted(fridx, [x0, x1])
    a, b = max(int(a) - 1, 0), min(int(b) + 1, len(fridx))
    step = max(1, int(np.ceil((b - a) / n_points)))
    return a // step * step, b, step


class _Text(QtWidgets.QWidget):
    """A line of text (html) over a plot. QLabel would have the window painted a second time whenever it changes."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self._text = QtGui.QStaticText()
        self._text.setTextFormat(QtCore.Qt.RichText)
        one_line = QtGui.QTextOption()
        one_line.setWrapMode(QtGui.QTextOption.NoWrap)
        self._text.setTextOption(one_line)

    def text(self):
        return self._text.text()

    def setText(self, text):
        self._text.setText(text)
        self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        self._text.prepare(font=self.font())
        painter.fillRect(QtCore.QRectF(QtCore.QPointF(0, 0), self._text.size()), QtGui.QColor(0, 0, 0, 150))
        painter.setPen(QtGui.QColor(210, 210, 210))
        painter.drawStaticText(0, 0, self._text)
        painter.end()


class _Plot(pg.PlotWidget):
    """A plot over the frames, with the cursor. The frame axis of the strip below belongs to all of them."""

    def __init__(self, timeline):
        super().__init__()
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=True, y=False)
        self.hideButtons()
        self.disableAutoRange(axis='x')  # else, a new plot would change the frames that all linked plots show
        self.setLimits(xMin=timeline.first - 1, xMax=timeline.last + 1)
        axis = self.getAxis('left')
        axis.setWidth(50)  # the frames are at the same place in all plots
        for name in ('left', 'bottom'):
            self.getAxis(name).enableAutoSIPrefix(False)  # numbers as they are, not in thousands
        self.cursor_line = pg.InfiniteLine(pos=timeline.fridx, angle=90, movable=True,
                                           pen=pg.mkPen((255, 255, 255), width=2))
        self.cursor_line.setZValue(20)
        self.addItem(self.cursor_line)
        self.cursor_line.sigPositionChanged.connect(lambda: timeline.choose(self.cursor_line.value()))
        self.scene().sigMouseClicked.connect(lambda event: self._on_click(event, timeline))
        self.curves = {}
        self.label = _Text(self)  # what is shown, with the values at the current frame
        self.label.move(56, 2)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'label'):
            self.label.resize(max(self.width() - 60, 1), self.label.fontMetrics().height() + 2)

    def _on_click(self, event, timeline):
        if event.button() == QtCore.Qt.LeftButton and self.sceneBoundingRect().contains(event.scenePos()):
            timeline.choose(self.getPlotItem().vb.mapSceneToView(event.scenePos()).x())

    def set_frame(self, fridx):
        self.cursor_line.blockSignals(True)
        self.cursor_line.setValue(fridx)
        self.cursor_line.blockSignals(False)

    def write(self, text):
        self.label.setText(text)

    def scale(self, values):
        """Sets the range of values to what there is."""
        values = values[np.isfinite(values)]
        if len(values):
            low, high = float(values.min()), float(values.max())
            self.setYRange(low, high if high > low else low + 1.0, padding=0.05)


class Timeline(QtWidgets.QWidget):
    frameChosen = QtCore.Signal(int)

    def __init__(self, session, shown=None, parent=None):
        """shown: names of what is plotted (angles, quality measures); default: the first measure."""
        super().__init__(parent)
        self.session = session
        self.first, self.last = session.frame_range()
        self.fridx = self.first
        result = session.result
        self.base, self.angles = CAMERA_SYSTEM, None  # see set_base; (n, 3) for the frames of the result
        self._angles_from, self._angles_text = None, ''  # the transformation that the angles are from; what they are of
        self.measures = [name for name, values in result.quality.items() if np.any(np.isfinite(values))]

        # The strip with the status, always there
        self.strip_plot = _Plot(self)
        self.strip_plot.setFixedHeight(46)
        self.strip_plot.getAxis('left').setStyle(showValues=False)
        self.strip_plot.setYRange(0, 1, padding=0)
        self.strip_plot.label.hide()
        self.strip = pg.ImageItem(axisOrder='row-major')
        self.strip.setZValue(-10)
        self.strip_plot.addItem(self.strip)
        self.strip_plot.getPlotItem().vb.sigXRangeChanged.connect(lambda *args: self._on_range())

        self.plots = {}  # ANGLE_PLOT or name of a measure -> _Plot, for what is shown
        rows = QtWidgets.QWidget()
        self._rows = QtWidgets.QVBoxLayout(rows)
        self._rows.setContentsMargins(0, 0, 0, 0)
        self._rows.setSpacing(2)
        self._scroll = QtWidgets.QScrollArea()  # if there are more than fit
        self._scroll.setWidget(rows)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)

        choose = QtWidgets.QToolButton(text="Show", popupMode=QtWidgets.QToolButton.InstantPopup)
        choose.setToolTip("Choose what is plotted. There is more space if the timeline is taken out of the window")
        panel = QtWidgets.QWidget()
        boxes = QtWidgets.QVBoxLayout(panel)
        self.boxes = {}
        for title, entries in (("Head", [(name, tip) for name, _, _, tip in ANGLES]),
                               ("Quality", [(name, '') for name in self.measures])):
            boxes.addWidget(QtWidgets.QLabel(title))
            for name, tip in entries:
                box = self.boxes[name] = QtWidgets.QCheckBox(name)
                box.setToolTip(tip)
                if name in _ANGLE:
                    box.setStyleSheet(f"color: rgb{_ANGLE[name][1]}; font-weight: bold;")
                boxes.addWidget(box)
        menu, action = QtWidgets.QMenu(choose), QtWidgets.QWidgetAction(choose)  # stays open while boxes are switched
        action.setDefaultWidget(panel)
        menu.addAction(action)
        choose.setMenu(menu)
        for name in self.measures[:1] if shown is None else shown:
            if name in self.boxes:
                self.boxes[name].setChecked(True)
        for box in self.boxes.values():
            box.toggled.connect(lambda on: self._make_plots())

        # Coloured boxes, not a character for them: one that the font does not have made Qt crash on some desktops
        legend = QtWidgets.QGridLayout()
        for i, (status, name) in enumerate(results.STATUS_NAMES.items()):
            pixmap = QtGui.QPixmap(9, 9)
            pixmap.fill(QtGui.QColor(*STATUS_COLORS[status]))
            label = QtWidgets.QLabel()
            label.setPixmap(pixmap)
            legend.addWidget(label, i // 2, i % 2 * 2)
            legend.addWidget(QtWidgets.QLabel(name), i // 2, i % 2 * 2 + 1)
        side = QtWidgets.QVBoxLayout()
        side.addWidget(choose)
        side.addStretch(1)
        side.addLayout(legend)
        plots = QtWidgets.QVBoxLayout()
        plots.setSpacing(2)
        plots.addWidget(self._scroll, 1)
        plots.addWidget(self.strip_plot)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.addLayout(plots, 1)
        layout.addLayout(side)
        self.update_angles()
        self._make_plots()
        # Start with what was tracked (zooming out shows the whole recording)
        tracked = (int(result.fridx.min()), int(result.fridx.max())) if len(result.fridx) else (self.first, self.last)
        self.strip_plot.setXRange(*tracked, padding=0.03)

    def shown(self):
        """Names of what is plotted."""
        return [name for name, box in self.boxes.items() if box.isChecked()]

    # -----------------------------------------------------------------------------------------------------------------
    def _make_plots(self):
        """One plot per measure, and one for all angles."""
        shown = self.shown()
        wanted = [ANGLE_PLOT] * any(name in _ANGLE for name in shown) + [n for n in shown if n not in _ANGLE]
        for name in [n for n in self.plots if n not in wanted]:
            plot = self.plots.pop(name)
            plot.setXLink(None)
            self._rows.removeWidget(plot)
            plot.hide()
            plot.deleteLater()
        for i, name in enumerate(wanted):
            if name not in self.plots:
                plot = self.plots[name] = _Plot(self)
                plot.hideAxis('bottom')
                plot.setMinimumHeight(54)
                plot.setXLink(self.strip_plot)
                if name == ANGLE_PLOT:
                    plot.addLine(y=0, pen=pg.mkPen((90, 90, 90), width=1))
                for curve in _ANGLE if name == ANGLE_PLOT else [name]:
                    color = _ANGLE[curve][1] if name == ANGLE_PLOT else (200, 200, 200)
                    plot.curves[curve] = plot.plot(pen=pg.mkPen(color, width=1))
                self._rows.insertWidget(i, plot)
        self.plots = {name: self.plots[name] for name in wanted}  # from top to bottom
        self._scroll.setVisible(bool(wanted))
        self._scale()
        self._draw()
        self.set_frame(self.fridx)

    def _scale(self):
        shown = self.shown()
        for name, plot in self.plots.items():
            if name != ANGLE_PLOT:
                plot.scale(np.asarray(self.session.result.quality[name], dtype=float))
            elif self.angles is not None:
                plot.scale(self.angles[:, [column for n, (column, _) in _ANGLE.items() if n in shown]])

    def _on_range(self):
        self._update_strip()
        self._draw()

    def _draw(self):
        """The curves for the frames that are visible: when zoomed in, every frame."""
        (x0, x1), _ = self.strip_plot.getPlotItem().vb.viewRange()
        fridx, shown = np.asarray(self.session.result.fridx), self.shown()
        if len(fridx) == 0:
            return
        a, b, step = _part(fridx, x0, x1, MAX_POINTS)
        for plot_name, plot in self.plots.items():
            for name, curve in plot.curves.items():
                if plot_name != ANGLE_PLOT:
                    values = np.asarray(self.session.result.quality[name][a:b], dtype=float)
                    if step > 1:  # the worst value of each group of frames: the lowest, or for some the highest
                        n = len(values) // step * step
                        # fmax and fmin: without NaN, unless the whole group has no value
                        values = (np.fmax if name in HIGH_IS_BAD else np.fmin).reduce(values[:n].reshape(-1, step), axis=1)
                    curve.setData(fridx[a:b:step][:len(values)], values, connect='finite')
                elif name in shown and self.angles is not None:
                    values = self.angles[a:b:step, _ANGLE[name][0]]
                    with np.errstate(invalid='ignore'):  # no line through gaps, and none from 180 to -180 degrees
                        connect = np.append(np.abs(np.diff(values)) < 180, False)
                    curve.setData(fridx[a:b:step], np.nan_to_num(values), connect=connect.astype(np.int32))
                else:
                    curve.setData([], [])

    def _update_strip(self):
        """The status strip for the frames that are visible, so that single frames show when zoomed in."""
        (x0, x1), _ = self.strip_plot.getPlotItem().vb.viewRange()
        first, last = max(self.first, int(np.floor(x0))), min(self.last, int(np.ceil(x1)))
        if last < first:
            return
        fridx = np.asarray(self.session.result.fridx)
        a, b = np.searchsorted(fridx, [first, last + 1])
        colors, per_column = status_strip(fridx[a:b], self.session.result.status[a:b], first, last, 2000)
        self.strip.setImage(colors[None, :, :], autoLevels=False, levels=(0, 255))
        self.strip.setRect(QtCore.QRectF(first - 0.5, 0, len(colors) * per_column, 1))

    def refresh(self):
        """Shows the poses of the result as they are now."""
        self.update_angles()
        self._update_strip()
        self._scale()
        self._draw()
        self._write()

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
        self._angles_text = f"{source} in {self.base}" if moves else f"{source} does not move in {self.base}"
        if ANGLE_PLOT in self.plots:
            self._scale()
            self._draw()
            self._write()

    def _write(self):
        """The values at the current frame."""
        index = self.session.index(self.fridx)
        for plot_name, plot in self.plots.items():
            if plot_name != ANGLE_PLOT:
                value = np.nan if index is None else float(self.session.result.quality[plot_name][index])
                plot.write(f"{plot_name} {value:.4g}" if np.isfinite(value) else plot_name)
                continue
            parts = []
            for name in self.shown():
                if name in _ANGLE:
                    column, color = _ANGLE[name]
                    value = np.nan if self.angles is None or index is None else self.angles[index, column]
                    text = f"{name} {value:.1f}°" if np.isfinite(value) else name
                    parts.append(f'<span style="color: rgb{color}">{text}</span>')
            plot.write(f"{' '.join(parts)} ({self._angles_text})")

    def set_frame(self, fridx):
        self.fridx = fridx
        for plot in (self.strip_plot, *self.plots.values()):
            plot.set_frame(fridx)
        self._write()

    def choose(self, x):
        self.frameChosen.emit(int(np.clip(round(x), self.first, self.last)))
