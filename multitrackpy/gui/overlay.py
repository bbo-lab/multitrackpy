"""What is drawn over a video. Graphics items are kept and moved from frame to frame: making new ones takes most of the
time of drawing, which counts when playing."""
from contextlib import contextmanager

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets


class Overlay:
    """Items in layers. A layer is drawn anew with

        with overlay.layer(name):
            overlay.points(...)

    which takes the items that it had, as far as they look the same, and removes those that are not needed any more."""

    def __init__(self, box):
        self.box = box
        self._layers = {}  # name -> {style: [items]}
        self._stamps = {}  # name -> what it shows
        self._old, self._new = {}, {}  # of the layer that is drawn now

    def items(self):
        return [item for layer in self._layers.values() for items in layer.values() for item in items]

    def is_drawn(self, name, stamp):
        return name in self._layers and self._stamps[name] == stamp

    @contextmanager
    def layer(self, name, stamp=None):
        self._old, self._new = self._layers.get(name, {}), {}
        try:
            yield
        finally:
            self._remove(self._old)
            self._layers[name], self._stamps[name] = self._new, stamp
            self._old, self._new = {}, {}

    def keep(self, names):
        """Removes all layers but these."""
        for name in [n for n in self._layers if n not in names]:
            self._remove(self._layers.pop(name))
            del self._stamps[name]

    def _remove(self, layer):
        for items in layer.values():
            for item in items:
                self.box.removeItem(item)

    def _item(self, style, z, make):
        """An item of the layer that looks like `style`: one that is there, or a new one."""
        if self._old.get(style):
            item = self._old[style].pop()
        else:
            item = make()
            item.setZValue(z)
            self.box.addItem(item, ignoreBounds=True)
        self._new.setdefault(style, []).append(item)
        return item

    # -----------------------------------------------------------------------------------------------------------------
    def points(self, xy, color, symbol, size, width, z):
        item = self._item(('points', color, symbol, size, width, z), z, lambda: pg.ScatterPlotItem(
            symbol=symbol, size=size, pen=pg.mkPen(color, width=width), brush=None, pxMode=True))
        item.setData(pos=xy)

    def text(self, xy, text, color, anchor, z):
        item = self._item(('text', text, color, anchor, z), z, lambda: pg.TextItem(text, color=color, anchor=anchor))
        item.setPos(float(xy[0]), float(xy[1]))

    def curve(self, xy, color, width, z, connect='finite', style=QtCore.Qt.SolidLine):
        item = self._item(('curve', color, width, z, connect, style), z, lambda: pg.PlotCurveItem(
            pen=pg.mkPen(color, width=width, style=style), connect=connect))
        item.setData(x=np.asarray(xy)[:, 0], y=np.asarray(xy)[:, 1])

    def polygon(self, xy, color, fill, z):
        def make():
            item = QtWidgets.QGraphicsPolygonItem()
            item.setPen(pg.mkPen(color, width=1))
            item.setBrush(pg.mkBrush(fill))
            return item

        self._item(('polygon', color, fill, z), z, make).setPolygon(
            QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in xy]))
