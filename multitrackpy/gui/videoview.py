"""The video of one camera, with what is detected and what is projected into it."""
import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from multitrackpy import scene as sc
from multitrackpy.gui.average import AverageControl
from multitrackpy.gui.display import AXIS_COLORS, VIEW_VIDEO
from multitrackpy.gui.docks import tool_bar
from multitrackpy.gui.tone import Tone, ToneControl
from multitrackpy.naming import CAMERA_SYSTEM, LEDS

MAX_LABELS = 60
MARK_COLOR, PREVIEW_COLOR = (200, 140, 255), (255, 120, 60)  # LEDs marked by hand; a candidate pose


class _Box(pg.ViewBox):
    """Dragging with the left button first asks the view whether it starts on something that can be moved; if not, it
    moves the image as usual."""
    view = None

    def mouseDragEvent(self, event, axis=None):
        if event.button() == QtCore.Qt.LeftButton and self.view.drag(
                self.view._pixel(event.buttonDownScenePos()), self.view._pixel(event.scenePos()), event.isStart(),
                event.isFinish()):
            event.accept()
        else:
            super().mouseDragEvent(event, axis)


class Lens(QtWidgets.QLabel):
    """The image around the cursor, enlarged, in a corner of the view."""
    RADIUS, SIZE = 10, 168  # pixels of the video to each side; size on the screen

    def __init__(self, parent):
        super().__init__(parent)
        self.setFixedSize(self.SIZE + 2, self.SIZE + 2)
        self.setStyleSheet("border: 1px solid #9aa0a6; background: black;")
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.hide()

    def show_at(self, image, tone, full, x, y):
        """Shows image (h, w[, channels]) around pixel (x, y), with the cross exactly there. tone, full: see
        tone.Tone.apply."""
        n = 2 * self.RADIUS + 1
        col, row = int(round(x)), int(round(y))
        rows, cols = np.arange(row - self.RADIUS, row + self.RADIUS + 1), np.arange(col - self.RADIUS, col + self.RADIUS + 1)
        inside = ((rows >= 0) & (rows < image.shape[0]))[:, None] & (cols >= 0) & (cols < image.shape[1])
        part = image[np.clip(rows, 0, image.shape[0] - 1)][:, np.clip(cols, 0, image.shape[1] - 1)]
        part = tone.apply(part, full)
        part = part if part.ndim == 2 else part[..., :3].mean(axis=2)
        grey = np.where(inside, part, 0).astype(np.uint8).copy()
        picture = QtGui.QImage(grey.data, n, n, n, QtGui.QImage.Format_Grayscale8)
        pixmap = QtGui.QPixmap.fromImage(picture).scaled(self.SIZE, self.SIZE)
        scale = self.SIZE / n
        cx, cy = (x - cols[0] + 0.5) * scale, (y - rows[0] + 0.5) * scale  # pixel centres are at whole numbers
        painter = QtGui.QPainter(pixmap)
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 90, 90), 1))
        for a, b in ((-self.SIZE, -6), (6, self.SIZE)):  # open in the middle, to see what is there
            painter.drawLine(QtCore.QPointF(cx + a, cy), QtCore.QPointF(cx + b, cy))
            painter.drawLine(QtCore.QPointF(cx, cy + a), QtCore.QPointF(cx, cy + b))
        painter.end()
        self.setPixmap(pixmap)
        self.show()
        self.raise_()


class VideoView(QtWidgets.QWidget):
    hovered = QtCore.Signal(str)  # text for the status bar
    clicked = QtCore.Signal(int, float, float, object)  # camera, x, y (pixels of the video), mouse event
    closed = QtCore.Signal(object)  # this view
    appeared = QtCore.Signal(object)  # this view: it can be seen (again) and needs its image

    def __init__(self, session, display, i_cam, parent=None):
        super().__init__(parent)
        self.session, self.display, self.i_cam = session, display, i_cam
        self.fridx, self.frame = 0, -1
        self._image = None
        self._fitted = False
        self._overlay = []
        self.marking, self.correcting = None, None

        self.graphics = pg.GraphicsLayoutWidget()
        self.box = _Box(lockAspect=True, invertY=True, enableMenu=False)
        self.box.view = self
        self.graphics.addItem(self.box)
        self._dragged = None  # (panel, what it grabbed, marker that is shown, frame)
        self.lens = Lens(self.graphics)
        self.lens_on = False
        self.image_item = pg.ImageItem(axisOrder='row-major')
        self.image_item.setPos(-0.5, -0.5)  # pixel (0, 0) has its centre at (0, 0)
        self.box.addItem(self.image_item)
        self.blob_item = pg.ScatterPlotItem(symbol='o', size=14, pen=pg.mkPen((255, 255, 255, 170), width=1),
                                            brush=None, pxMode=True)
        self.blob_item.setZValue(5)
        self.box.addItem(self.blob_item)
        self.message = pg.TextItem('', color=(255, 255, 255), anchor=(0, 0))
        self.message.setParentItem(self.box)
        self.message.setPos(8, 4)

        fit = QtWidgets.QToolButton(text='Fit')
        fit.setToolTip("Show the whole image")
        fit.clicked.connect(self.fit)
        self.follow = QtWidgets.QToolButton(text='Follow', checkable=True)
        self.follow.setToolTip("Keep the tracked LEDs in the centre of the view")
        self.follow.toggled.connect(lambda on: self.update_overlays())
        self.blobs_button = QtWidgets.QToolButton(text='Blobs', checkable=True, checked=True)
        self.blobs_button.setToolTip("Show the detected blobs")
        self.blobs_button.toggled.connect(lambda on: self.update_overlays())
        self.names_button = QtWidgets.QToolButton(text='Names', checkable=True, checked=True)
        self.names_button.setToolTip("Show the names of projected points")
        self.names_button.toggled.connect(lambda on: self.update_overlays())
        self.tone = ToneControl()
        self.tone.set_tone(display.tone(i_cam))
        self.tone.changed.connect(lambda tone: display.set_tone(i_cam, tone))
        self.tone.autoWanted.connect(self._auto_tone)
        self.tone.forAll.connect(lambda: [display.set_tone(i, self.tone.tone) for i in range(session.n_cams)])
        display.toneChanged.connect(self._on_tone)
        self._full = 1.0  # videos that are not 8 bit: the brightest value so far counts as their full range
        self.average = AverageControl()
        self._average = None  # what is written into the image while an average is shown instead of single frames
        self.frame_label = QtWidgets.QLabel('')
        self.frame_label.setContentsMargins(6, 0, 6, 0)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(tool_bar(self.frame_label, self.tone, self.average, fit, self.follow, self.blobs_button,
                                  self.names_button))
        layout.addWidget(self.graphics, 1)

        self.graphics.scene().sigMouseMoved.connect(self._on_hover)
        self.graphics.scene().sigMouseClicked.connect(self._on_click)
        display.changed.connect(self.update_overlays)

    def closeEvent(self, event):
        """Also called when the dock is closed."""
        self.closed.emit(self)
        super().closeEvent(event)

    def can_be_seen(self):
        """Whether the view is on the screen: others need no images."""
        return self.isVisible() and not self.window().isMinimized()

    def showEvent(self, event):
        super().showEvent(event)
        QtCore.QTimer.singleShot(0, self, lambda: self.appeared.emit(self))

    # -----------------------------------------------------------------------------------------------------------------
    def set_frame(self, fridx):
        """Shows the overlays of a frame index at once; its image follows through set_image()."""
        self.fridx = fridx
        self.frame = self.session.camera_frame(fridx, self.i_cam)
        self.frame_label.setText(str(self.frame) if self.frame >= 0 else "no frame")
        self.frame_label.setToolTip("Frame of this video that belongs to the current frame index")
        self.update_overlays()

    def set_image(self, frame, image):
        """The image of a frame of the video (None: not readable, or there is no video)."""
        if frame != self.frame or self._average is not None:
            return  # an answer to an older request
        self._image = None if image is None else np.asarray(image).squeeze()
        self._new_image(self._image is not None and self._image.dtype == np.uint8)

    def set_average(self, text, image=None, eight_bit=True):
        """Shows an average (None: there is none yet, what is shown stays) instead of single frames, and text with
        it. text None: single frames again, beginning with the next image."""
        self._average = text
        self.message.setText(text or '')
        if image is not None:
            self._image = image
            self._new_image(eight_bit)

    def _new_image(self, eight_bit):
        if self._image is not None:
            self.session.set_image_size(self.i_cam, self._image.shape[1], self._image.shape[0])
            full = 255.0 if eight_bit else max(self._full, float(self._image.max()))
            if full != self._full:
                self._full = full
                self.tone.set_tone(self.tone.tone, full)
        self._show_image()

    def _show_image(self):
        if self._image is None:
            self.image_item.clear()
            found = self.i_cam < len(self.session.video_found) and self.session.video_found[self.i_cam]
            self.message.setText("no video" if not found else "no frame" if self.frame < 0 else "frame not readable")
            if not self._fitted:
                self.fit()
                self._fitted = True
            return
        self.message.setText(self._average or '')
        self.image_item.setImage(self.tone.tone.apply(self._image, self._full), autoLevels=False, levels=(0, 255))
        if not self._fitted:
            self.fit()

    def _on_tone(self, i_cam):
        """Range or gamma of a video changed, here or in another view of the same camera."""
        if i_cam == self.i_cam:
            self.tone.set_tone(self.display.tone(i_cam))
            self._show_image()

    def _auto_tone(self):
        if self._image is not None:
            self.display.set_tone(self.i_cam, Tone.auto(self._image, self._full, self.tone.tone.gamma))

    def fit(self):
        if self._image is not None:
            h, w = self._image.shape[:2]
            self.box.setRange(xRange=(-0.5, w - 0.5), yRange=(-0.5, h - 0.5), padding=0)
            self._fitted = True
        else:  # no image: about the size of the sensor, which the calibration has its principal point in the middle of
            A = self.session.rig.camerasystem.cameras[self.i_cam]['camera'].A
            self.box.setRange(xRange=(-0.5, 2 * float(A[0, 2])), yRange=(-0.5, 2 * float(A[1, 2])), padding=0)

    # -----------------------------------------------------------------------------------------------------------------
    def update_overlays(self):
        for item in self._overlay:
            self.box.removeItem(item)
        self._overlay = []
        blobs = self.session.blobs(self.fridx, self.i_cam) if self.blobs_button.isChecked() else None
        self.blob_item.setData(pos=np.zeros((0, 2)) if blobs is None else blobs)
        rig, center = self.session.rig, None
        for item in self.session.scene.items():
            if not item.in_videos or not self.display.is_shown(item.key, VIEW_VIDEO):
                continue
            color = self.display.color(item.key)
            primitives, _ = self.display.geometry(item.key, CAMERA_SYSTEM, self.fridx)
            for prim in primitives:
                xy = sc.project(rig, self.i_cam, prim['xyz'])
                self._draw(prim, xy, color)
                if item.key == (sc.OBJECT, LEDS) and prim['kind'] == 'points' and np.any(np.isfinite(xy[:, 0])):
                    center = np.nanmean(xy, axis=0)
        if self.marking is not None and self.marking.current_object() is not None:
            self._draw_marking()
        if self.correcting is not None:
            self._draw_correction()
        if self.follow.isChecked() and center is not None:
            (x0, x1), (y0, y1) = self.box.viewRange()
            w, h = x1 - x0, y1 - y0
            self.box.setRange(xRange=(center[0] - w / 2, center[0] + w / 2),
                              yRange=(center[1] - h / 2, center[1] + h / 2), padding=0)

    def set_marking(self, marking, correcting=None):
        """The panels of the tools: the marking panel whose object is drawn with its clicks, and the correction panel
        for the marked LEDs (None: without)."""
        self.marking, self.correcting = marking, correcting
        self.update_marking()

    def _draw_correction(self):
        """The LEDs that are marked in this frame, and the candidate pose that is selected."""
        marks = self.session.led_marks(self.fridx, self.i_cam)
        if marks:
            xy = np.array([p for _, p in marks])
            self._add(pg.ScatterPlotItem(pos=xy, symbol='s', size=16, pen=pg.mkPen(MARK_COLOR, width=2), brush=None,
                                         pxMode=True), 14)
            for led, p in marks:
                text = pg.TextItem(led, color=MARK_COLOR, anchor=(1.15, 0.0))
                text.setPos(*p)
                self._add(text, 15)
        pose = self.correcting.preview() if self.correcting.fridx == self.fridx else None
        if pose is not None:
            xy = sc.project(self.session.rig, self.i_cam, self.session.result.model.space_coords @ pose[0].T + pose[1])
            xy = xy[np.isfinite(xy[:, 0])]
            self._add(pg.ScatterPlotItem(pos=xy, symbol='d', size=13, pen=pg.mkPen(PREVIEW_COLOR, width=1.5), brush=None,
                                         pxMode=True), 13)

    def update_marking(self):
        active = any(panel is not None and panel.active() for panel in (self.marking, self.correcting))
        self.graphics.setCursor(QtCore.Qt.CrossCursor if active else QtCore.Qt.ArrowCursor)
        self.update_overlays()

    def pixel_size(self):
        """Size of a screen pixel in pixels of the video (for tolerances of clicks)."""
        return float(self.box.viewPixelSize()[0])

    def _draw_marking(self):
        """The clicks of the object that is marked, and for the selected point the rays of its other clicks."""
        session, name, point = self.session, self.marking.current_object(), self.marking.current_point()
        obj = session.objects[name]
        color = self.display.color((sc.OBJECT, name))
        index, xy, _ = session.clicks_in_view(name, self.fridx, self.i_cam)
        if len(xy):
            self._add(pg.ScatterPlotItem(pos=xy, symbol='x', size=12, pen=pg.mkPen(color, width=2), brush=None,
                                         pxMode=True), 14)
            selected = index == (obj.point_names.index(point) if point in obj.point_names else -1)
            if np.any(selected):
                self._add(pg.ScatterPlotItem(pos=xy[selected], symbol='o', size=20,
                                             pen=pg.mkPen((255, 255, 255), width=1.5), brush=None, pxMode=True), 15)
        if not self.marking.active() or point is None:
            return
        for _, ray in session.epipolar_lines(name, point, self.fridx):
            line = sc.project(session.rig, self.i_cam, ray)
            ok = np.isfinite(line[:, 0])
            if np.count_nonzero(ok) > 1 and np.linalg.norm(np.ptp(line[ok], axis=0)) > 3:  # not the click's own view
                self._add(pg.PlotCurveItem(x=line[:, 0], y=line[:, 1], connect='finite',
                                           pen=pg.mkPen(color + (200,), width=1, style=QtCore.Qt.DashLine)), 9)

    def _add(self, item, z=10):
        item.setZValue(z)
        self.box.addItem(item, ignoreBounds=True)
        self._overlay.append(item)

    def _draw(self, prim, xy, color):
        kind = prim['kind']
        if kind == 'points':
            ok = np.isfinite(xy[:, 0])
            self._add(pg.ScatterPlotItem(pos=xy[ok], symbol='+', size=11, pen=pg.mkPen(color, width=1.5),
                                         brush=None, pxMode=True), 12)
            if self.names_button.isChecked() and np.count_nonzero(ok) <= MAX_LABELS:
                for p, label in zip(xy[ok], np.asarray(prim['labels'], dtype=object)[ok]):
                    text = pg.TextItem(str(label), color=color, anchor=(-0.15, 1.0))
                    text.setPos(p[0], p[1])
                    self._add(text, 13)
        elif kind == 'segments':
            groups = {None: np.ones(len(xy), dtype=bool)} if prim['colors'] is None else {
                c: np.array([k == c for k in prim['colors']]) for c in dict.fromkeys(prim['colors'])}
            for name, sel in groups.items():
                pairs = xy[sel]
                pairs = pairs[np.all(np.isfinite(pairs), axis=(1, 2))].reshape(-1, 2)
                if len(pairs):
                    pen = pg.mkPen(AXIS_COLORS.get(name, color), width=2 if name else 1)
                    self._add(pg.PlotCurveItem(x=pairs[:, 0], y=pairs[:, 1], connect='pairs', pen=pen))
        elif kind == 'polyline':
            if np.any(np.isfinite(xy[:, 0])):
                self._add(pg.PlotCurveItem(x=xy[:, 0], y=xy[:, 1], connect='finite',
                                           pen=pg.mkPen(color + (150,), width=1)), 8)
        elif kind == 'polygon' and np.all(np.isfinite(xy)):
            polygon = QtWidgets.QGraphicsPolygonItem(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in xy]))
            polygon.setPen(pg.mkPen(color, width=1))
            polygon.setBrush(pg.mkBrush(color + (45,)))
            self._add(polygon, 7)

    # -----------------------------------------------------------------------------------------------------------------
    def _pixel(self, scene_pos):
        p = self.box.mapSceneToView(scene_pos)
        return p.x(), p.y()

    def set_lens(self, on):
        self.lens_on = on
        if not on:
            self.lens.hide()

    def leaveEvent(self, event):
        self.lens.hide()
        super().leaveEvent(event)

    def _update_lens(self, scene_pos, x, y):
        """Shows the lens while it is switched on or something is dragged, in the upper corner away from the
        cursor."""
        if self._image is None or not (self.lens_on or self._dragged):
            self.lens.hide()
            return
        self.lens.show_at(self._image, self.tone.tone, self._full, x, y)
        at, width = self.graphics.mapFromScene(scene_pos), self.graphics.width()
        self.lens.move(6 if at.x() > width / 2 else width - self.lens.width() - 6, 6)

    def drag(self, start, now, is_start, is_finish):
        """Dragging from pixel start to pixel now: moves the click or mark of the active tool that is there. Returns
        False if there is none."""
        tolerance = 12 * self.pixel_size()
        if is_start:
            self._dragged = None
            for panel in (self.marking, self.correcting):
                grabbed = panel.grab(self.fridx, self.i_cam, *start, tolerance=tolerance) if panel is not None else None
                if grabbed is not None:
                    marker = pg.ScatterPlotItem(symbol='+', size=22, pen=pg.mkPen((255, 255, 255), width=1.5), pxMode=True)
                    marker.setZValue(30)
                    self.box.addItem(marker, ignoreBounds=True)
                    self._dragged = panel, grabbed, marker, self.fridx
                    break
        if self._dragged is None:
            return False
        panel, grabbed, marker, fridx = self._dragged
        marker.setData(pos=np.array([now]))
        if is_finish:
            self.box.removeItem(marker)
            self._dragged = None
            self.lens.setVisible(self.lens.isVisible() and self.lens_on)
            if fridx == self.fridx:  # not if the frame was changed meanwhile
                panel.drop(grabbed, fridx, self.i_cam, *now, tolerance=tolerance)
        return True

    def _on_hover(self, scene_pos):
        if not self.box.sceneBoundingRect().contains(scene_pos):
            self.lens.hide()
            return
        x, y = self._pixel(scene_pos)
        self._update_lens(scene_pos, x, y)
        text = f"cam {self.i_cam + 1}:  x {x:.1f}  y {y:.1f}"
        if self._image is not None:
            col, row = int(round(x)), int(round(y))
            if 0 <= row < self._image.shape[0] and 0 <= col < self._image.shape[1]:
                text += "  value " + ", ".join(f"{v:.5g}" for v in np.ravel(self._image[row, col]))
        self.hovered.emit(text)

    def _on_click(self, event):
        if self.box.sceneBoundingRect().contains(event.scenePos()):
            x, y = self._pixel(event.scenePos())
            self.clicked.emit(self.i_cam, x, y, event)
