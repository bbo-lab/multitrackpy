"""Timeline: the status of every frame as a strip, and above it plots that can be chosen (gui/curves). All have the same
frames and show the current one."""
import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from multitrackpy import results
from multitrackpy.gui import curves
from multitrackpy.gui.panels import Panel
from multitrackpy.gui.widgets import set_popup

ORDER = 50
MAX_COLUMNS = 4000  # of the strip
MAX_POINTS = 2000  # of a curve, at most what a screen can show: they are drawn again whenever the cursor moves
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


class _TimeAxis(pg.AxisItem):
    """The plots are over frame indices; the axis shows their times."""

    def __init__(self, session):
        super().__init__('bottom')
        self.session, self.last = session, session.frame_range()[1]

    def tickStrings(self, values, scale, spacing):
        return [self.session.time_text(round(v)) if abs(v - round(v)) < 1e-6 and 0 <= round(v) <= self.last else ''
                for v in values]


class _Plot(pg.PlotWidget):
    """A plot over the frames, with the cursor. The time axis of the strip below belongs to all of them."""

    def __init__(self, timeline):
        super().__init__(axisItems={'bottom': _TimeAxis(timeline.session)})
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=True, y=False)
        self.hideButtons()
        self.disableAutoRange(axis='x')  # else, a new plot would change the frames that all linked plots show
        self.setLimits(xMin=timeline.first - 1, xMax=timeline.last + 1)
        self.getAxis('left').setWidth(50)  # the frames are at the same place in all plots
        for name in ('left', 'bottom'):
            self.getAxis(name).enableAutoSIPrefix(False)  # numbers as they are, not in thousands
        self.cursor_line = pg.InfiniteLine(pos=timeline.fridx, angle=90, movable=True,
                                           pen=pg.mkPen((255, 255, 255), width=2))
        self.cursor_line.setZValue(20)
        self.addItem(self.cursor_line)
        self.cursor_line.sigPositionChanged.connect(lambda: timeline.choose(self.cursor_line.value()))
        self.scene().sigMouseClicked.connect(lambda event: self._on_click(event, timeline))

    def _on_click(self, event, timeline):
        if event.button() == QtCore.Qt.LeftButton and self.sceneBoundingRect().contains(event.scenePos()):
            timeline.choose(self.getPlotItem().vb.mapSceneToView(event.scenePos()).x())

    def move_cursor(self, fridx):
        with QtCore.QSignalBlocker(self.cursor_line):
            self.cursor_line.setValue(fridx)


class _CurvePlot(_Plot):
    """One or several curves with a common scale, and their values at the current frame."""

    def __init__(self, timeline):
        super().__init__(timeline)
        self.hideAxis('bottom')
        self.setMinimumHeight(54)
        self.setXLink(timeline.strip_plot)
        self.zero_line = self.addLine(y=0, pen=pg.mkPen((90, 90, 90), width=1))
        self.shown, self.curves = [], {}  # list of Curve; name -> what is drawn
        self.fridx, self.values, self.note = np.zeros(0, dtype=int), {}, ''
        self.label = _Text(self)
        self.label.move(56, 2)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'label'):
            self.label.resize(max(self.width() - 60, 1), self.label.fontMetrics().height() + 2)

    def set_curves(self, shown):
        self.shown, self.values = shown, {}
        for name in self.curves.keys() - {curve.name for curve in shown}:
            self.removeItem(self.curves.pop(name))
        for curve in shown:
            if curve.name not in self.curves:
                self.curves[curve.name] = self.plot(pen=pg.mkPen(curve.color or (200, 200, 200), width=1))
        self.zero_line.setVisible(any(curve.zero_line for curve in shown))

    def update_values(self, session, base):
        """Calculates the curves. Returns whether they have to be drawn again."""
        old, self.fridx = (self.fridx, self.values), np.array(session.result.fridx)
        self.values = {curve.name: curve.calculate(session, base) for curve in self.shown}
        self.note = ', '.join(filter(None, dict.fromkeys(curve.describe(session, base) for curve in self.shown)))
        if np.array_equal(old[0], self.fridx) and old[1].keys() == self.values.keys() and all(
                np.array_equal(old[1][name], values, equal_nan=True) for name, values in self.values.items()):
            return False
        values = np.concatenate([np.zeros(0), *self.values.values()])
        values = values[np.isfinite(values)]
        if len(values):
            low, high = float(values.min()), float(values.max())
            self.setYRange(low, high if high > low else low + 1.0, padding=0.05)
        return True

    def draw(self, x0, x1):
        """The curves for the frames that are visible: when zoomed in, every frame."""
        a, b, step = _part(self.fridx, x0, x1, MAX_POINTS)
        for curve in self.shown if self.values else []:  # none right after another choice, until they are calculated
            values, connect = self.values[curve.name][a:b], 'finite'
            if step > 1 and curve.worst:  # fmax and fmin: without NaN, unless the whole group has no value
                groups = values[:len(values) // step * step].reshape(-1, step)
                values = (np.fmax if curve.worst == 'high' else np.fmin).reduce(groups, axis=1)
            else:
                values = values[::step]
            if curve.period:  # no line through gaps, and none from one end to the other
                with np.errstate(invalid='ignore'):
                    connect = np.append(np.abs(np.diff(values)) < curve.period / 2, False).astype(np.int32)
                values = np.nan_to_num(values)
            self.curves[curve.name].setData(self.fridx[a:b:step][:len(values)], values, connect=connect)

    def write(self, index):
        """The values at a position of the result (None: the frame is not in there)."""
        parts = []
        for curve in self.shown:
            value = np.nan if index is None else self.values[curve.name][index]
            text = f"{curve.name} {curve.text.format(value)}" if np.isfinite(value) else curve.name
            parts.append(text if curve.color is None else f'<span style="color: rgb{curve.color}">{text}</span>')
        self.label.setText(' '.join(parts) + (f" ({self.note})" if self.note else ''))


class TimelinePanel(Panel):
    TITLE, AREA, SIZE = "Timeline", 'bottom', 190

    def __init__(self, work):
        super().__init__(work)
        self.first, self.last = self.session.frame_range()
        self.fridx = self.first
        self.curves = curves.available(self.session)
        work.baseChanged.connect(lambda base: self.update_values())

        # The strip with the status, always there
        self.strip_plot = _Plot(self)
        self.strip_plot.setFixedHeight(46)
        self.strip_plot.getAxis('left').setStyle(showValues=False)
        self.strip_plot.setYRange(0, 1, padding=0)
        self.strip = pg.ImageItem(axisOrder='row-major')
        self.strip.setZValue(-10)
        self.strip_plot.addItem(self.strip)
        self.strip_plot.getPlotItem().vb.sigXRangeChanged.connect(lambda *args: self._on_range())

        self.curve_plots = {}  # name of the plot -> _CurvePlot, for what is shown
        rows = QtWidgets.QWidget()
        self._rows = QtWidgets.QVBoxLayout(rows)
        self._rows.setContentsMargins(0, 0, 0, 0)
        self._rows.setSpacing(2)
        self._scroll = QtWidgets.QScrollArea()  # if there are more than fit
        self._scroll.setWidget(rows)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)

        choose = QtWidgets.QToolButton(text="Show")
        choose.setToolTip("Choose what is plotted. There is more space if the timeline is taken out of the window")
        panel = QtWidgets.QWidget()
        boxes = QtWidgets.QVBoxLayout(panel)
        self.boxes = {}
        for group in dict.fromkeys(curve.group for curve in self.curves.values()):
            boxes.addWidget(QtWidgets.QLabel(group))
            for curve in self.curves.values():
                if curve.group == group:
                    box = self.boxes[curve.name] = QtWidgets.QCheckBox(curve.name)
                    box.setChecked(curve.start)
                    box.setToolTip(curve.tip)
                    if curve.color is not None:
                        box.setStyleSheet(f"color: rgb{curve.color}; font-weight: bold;")
                    box.toggled.connect(lambda on: self._make_plots())
                    boxes.addWidget(box)
        set_popup(choose, panel)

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
        self._make_plots()
        # Start with what was tracked (zooming out shows the whole recording)
        fridx = self.session.result.fridx
        tracked = (int(fridx.min()), int(fridx.max())) if len(fridx) else (self.first, self.last)
        self.strip_plot.setXRange(*tracked, padding=0.03)

    def state(self):
        """Names of the curves that are plotted."""
        return [name for name, box in self.boxes.items() if box.isChecked()]

    def set_state(self, shown):
        for name, box in self.boxes.items():
            with QtCore.QSignalBlocker(box):
                box.setChecked(name in shown)
        self._make_plots()

    def plots(self):
        return [self.strip_plot, *self.curve_plots.values()]

    # -----------------------------------------------------------------------------------------------------------------
    def _make_plots(self):
        wanted = {}  # name of the plot -> its curves
        for name in self.state():
            curve = self.curves[name]
            wanted.setdefault(curve.plot or name, []).append(curve)
        for name in self.curve_plots.keys() - wanted.keys():
            plot = self.curve_plots.pop(name)
            plot.setXLink(None)
            self._rows.removeWidget(plot)
            plot.hide()
            plot.deleteLater()
        for i, (name, shown) in enumerate(wanted.items()):
            if name not in self.curve_plots:
                self.curve_plots[name] = _CurvePlot(self)
                self._rows.insertWidget(i, self.curve_plots[name])
            self.curve_plots[name].set_curves(shown)
        self.curve_plots = {name: self.curve_plots[name] for name in wanted}  # from top to bottom
        self._scroll.setVisible(bool(wanted))
        self.update_values()
        self.set_frame(self.fridx)

    def _visible(self):
        return self.strip_plot.getPlotItem().vb.viewRange()[0]

    def _on_range(self):
        self._update_strip()
        for plot in self.curve_plots.values():
            plot.draw(*self._visible())

    def _update_strip(self):
        """The status strip for the frames that are visible, so that single frames show when zoomed in."""
        x0, x1 = self._visible()
        first, last = max(self.first, int(np.floor(x0))), min(self.last, int(np.ceil(x1)))
        if last < first:
            return
        fridx = np.asarray(self.session.result.fridx)
        a, b = np.searchsorted(fridx, [first, last + 1])
        colors, per_column = status_strip(fridx[a:b], self.session.result.status[a:b], first, last, 2000)
        self.strip.setImage(colors[None, :, :], autoLevels=False, levels=(0, 255))
        self.strip.setRect(QtCore.QRectF(first - 0.5, 0, len(colors) * per_column, 1))

    # -----------------------------------------------------------------------------------------------------------------
    def update_values(self):
        """Calculates the curves from the result and the objects as they are now, and draws those that changed."""
        for plot in self.curve_plots.values():
            if plot.update_values(self.session, self.work.base):
                plot.draw(*self._visible())
        self._write()

    def refresh(self):
        self._update_strip()
        self.update_values()

    def _write(self):
        index = self.session.index(self.fridx)
        for plot in self.curve_plots.values():
            plot.write(index)

    def set_frame(self, fridx):
        self.fridx = fridx
        for plot in self.plots():
            plot.move_cursor(fridx)
        self._write()

    def choose(self, x):
        self.work.set_frame(round(x))
