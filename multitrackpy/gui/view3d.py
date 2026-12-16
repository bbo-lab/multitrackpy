"""3d view of the scene in a base coordinate system that can be chosen (PyVista / VTK)."""
import numpy as np
from PySide6 import QtCore, QtWidgets

from multitrackpy.gui.display import AXIS_COLORS, VIEW_3D
from multitrackpy.gui.docks import tool_bar
from multitrackpy.naming import CAMERA_SYSTEM, WORLD
from multitrackpy.scene import CAMERAS, OBJECT


switched_off = False  # see app.py: --no-3d


def available():
    """None if the 3d view can be used, else the reason why not."""
    if switched_off:
        return "The 3d view is switched off (--no-3d)"
    try:
        import pyvista  # noqa: F401
        import pyvistaqt  # noqa: F401
    except ImportError as e:
        return f"The 3d view needs PyVista: pip install pyvista pyvistaqt ({e})"
    return None


def surface_format():
    """The OpenGL settings for the program, to be set before its QApplication is made: those that VTK needs, and
    without waiting for the refresh of the screen. With a 3d view in it, the whole window is drawn through OpenGL, so
    that each update would wait, up to 17 ms in which nothing else is done."""
    from PySide6.QtGui import QSurfaceFormat
    fmt = QSurfaceFormat()
    fmt.setRenderableType(QSurfaceFormat.OpenGL)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setVersion(3, 2)
    fmt.setSwapBehavior(QSurfaceFormat.DoubleBuffer)
    for set_size in (fmt.setRedBufferSize, fmt.setGreenBufferSize, fmt.setBlueBufferSize, fmt.setAlphaBufferSize,
                     fmt.setDepthBufferSize):
        set_size(8)
    fmt.setStencilBufferSize(0)
    fmt.setSamples(0)
    fmt.setSwapInterval(0)
    return fmt


def _segments_mesh(pairs):
    """PolyData of line segments (m, 2, 3)."""
    import pyvista as pv
    return pv.line_segments_from_points(np.asarray(pairs, dtype=float).reshape(-1, 3))


def _polyline_segments(xyz):
    """Segments (m, 2, 3) between consecutive positions of a path that both exist (NaN rows are gaps)."""
    ok = np.all(np.isfinite(xyz), axis=1)
    both = ok[:-1] & ok[1:]
    return np.stack((xyz[:-1][both], xyz[1:][both]), axis=1)


class View3D(QtWidgets.QWidget):
    closed = QtCore.Signal(object)  # this view
    appeared = QtCore.Signal(object)  # this view: it is shown (again)
    framePicked = QtCore.Signal(int)  # a trajectory was clicked: the frame there
    pointPicked = QtCore.Signal(str, str)  # a point of an object was clicked: object, point
    baseChanged = QtCore.Signal(str)  # the coordinate system that the scene is drawn in

    def __init__(self, session, display, parent=None):
        super().__init__(parent)
        self._closed = False
        self._shown, self._pressed = [], None  # what can be picked; where the mouse was pressed
        from pyvistaqt import QtInteractor
        self.session, self.display = session, display
        self.fridx = 0
        self._drawn = {}  # actor name -> stamp of what it shows
        self._meshes = {}  # name -> (what it looks like, [(actor name, mesh, its part of the primitive)]), see _draw
        self._first = True

        self.base = QtWidgets.QComboBox()
        self.base.setToolTip("Coordinate system that the scene is drawn in")
        self._fill_base()
        self.base.currentTextChanged.connect(self._on_base)
        reset = QtWidgets.QToolButton(text='Fit')
        reset.setToolTip("Show everything")
        reset.clicked.connect(self.fit)
        self.eye = QtWidgets.QComboBox()
        self.eye.addItem('free')
        self.eye.addItems([f'camera {i + 1}' for i in range(session.n_cams)])
        self.eye.setToolTip("Look at the scene from a camera, as in its video (without lens distortion). Turning or "
                            "zooming the view makes it free again")
        self.eye.currentIndexChanged.connect(self._on_eye)
        self.grid = QtWidgets.QToolButton(text='Grid', checkable=True)
        self.grid.setToolTip("Axes with ticks, in the units of the calibration")
        self.grid.toggled.connect(self._on_grid)
        bar = tool_bar(QtWidgets.QLabel(' Base '), self.base, QtWidgets.QLabel(' View '), self.eye, reset, self.grid)

        self.plotter = QtInteractor(self, auto_update=False)  # else, it is drawn again five times a second
        self.plotter.set_background('#202124')
        self.plotter.add_axes(color='white')
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(bar)
        layout.addWidget(self.plotter.interactor, 1)
        display.changed.connect(self._on_display)
        self.plotter.interactor.installEventFilter(self)

    # -----------------------------------------------------------------------------------------------------------------
    def eventFilter(self, watched, event):
        """A left click without dragging picks; everything goes on to VTK, which turns the view."""
        kind = event.type()
        if self.eye.currentIndex() > 0 and not self._closed:
            if kind == QtCore.QEvent.Resize:  # the image has to fit again, once VTK knows the new size
                QtCore.QTimer.singleShot(0, self, self._look_again)
            elif kind == QtCore.QEvent.Wheel or (
                    kind == QtCore.QEvent.MouseMove and event.buttons() != QtCore.Qt.NoButton and (
                        self._pressed is None or (event.position() - self._pressed).manhattanLength() >= 4)):
                self.set_free()
        if kind == QtCore.QEvent.MouseButtonPress:
            self._pressed = event.position() if event.button() == QtCore.Qt.LeftButton else None
        elif kind == QtCore.QEvent.MouseButtonRelease and self._pressed is not None and not self._closed:
            pos, moved = event.position(), event.position() - self._pressed
            self._pressed = None
            if event.button() == QtCore.Qt.LeftButton and abs(moved.x()) + abs(moved.y()) < 4:
                found = self.pick(pos.x() / max(watched.width(), 1), pos.y() / max(watched.height(), 1),
                                  12 / max(watched.height(), 1))
                if found is not None:
                    # Not from within the event: what follows draws this view again
                    signal = self.framePicked if found[0] == 'frame' else self.pointPicked
                    QtCore.QTimer.singleShot(0, self, lambda: signal.emit(*found[1:]))
        return super().eventFilter(watched, event)

    # -----------------------------------------------------------------------------------------------------------------
    # Where the scene is seen from
    def set_free(self):
        """The view no longer follows a camera, but stays where it is."""
        self.eye.blockSignals(True)
        self.eye.setCurrentIndex(0)
        self.eye.blockSignals(False)

    def _usual_lens(self):
        """Takes back what _look_from_camera() set apart from the position."""
        self.plotter.camera.SetWindowCenter(0, 0)
        self.plotter.camera.SetViewAngle(30)

    def fit(self):
        """Shows everything."""
        self.set_free()
        self._usual_lens()
        self.plotter.reset_camera()

    def _on_eye(self, index):
        if index == 0:  # back to the usual view of the scene
            self._usual_lens()
            self._first = True
        self.update_scene()

    def _look_again(self):
        if not self._closed and self._look_from_camera():
            self.plotter.render()

    def _look_from_camera(self):
        """Puts the eye where the chosen camera is. Returns whether one is chosen. If the cameras have no place at
        this frame (base: tracking_leds or anat, and no pose), the view stays as it is."""
        i_cam = self.eye.currentIndex() - 1
        if i_cam < 0:
            return False
        renderer, camera = self.plotter.renderer, self.plotter.camera
        view = self.session.camera_view(i_cam, self.base.currentText() or CAMERA_SYSTEM, self.fridx,
                                        renderer.GetTiledAspectRatio())
        if view is not None:
            camera.SetPosition(*view['position'])
            camera.SetFocalPoint(*view['focal_point'])
            camera.SetViewUp(*view['up'])
            camera.SetViewAngle(view['view_angle'])
            camera.SetWindowCenter(*view['window_center'])
            camera.is_set = True
        renderer.ResetCameraClippingRange()
        return True

    def _on_screen(self, xyz):
        """Points (n, 3) of the scene -> position in the view (n, 2): (0, 0) is its upper left corner, (1, 1) the
        lower right one. NaN for points behind the camera."""
        renderer = self.plotter.renderer
        vtk_matrix = self.plotter.camera.GetCompositeProjectionTransformMatrix(renderer.GetTiledAspectRatio(), -1, 1)
        matrix = np.array([[vtk_matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
        p = np.concatenate((xyz, np.ones((len(xyz), 1))), axis=1) @ matrix.T
        with np.errstate(divide='ignore', invalid='ignore'):
            ndc = np.where(p[:, 3:] > 0, p[:, :2] / p[:, 3:], np.nan)
        return np.stack(((ndc[:, 0] + 1) / 2, (1 - ndc[:, 1]) / 2), axis=1)

    def pick(self, x, y, tolerance=0.02):
        """What is shown at a position of the view (parts of its width and height, from the upper left): ('point',
        object, point), else ('frame', frame) of a trajectory, else None. tolerance: part of the height."""
        width, height = self.plotter.window_size
        best = {'point': (tolerance, None), 'frame': (tolerance, None)}
        for (what, name), prim in self._shown:
            if what == OBJECT and prim['kind'] == 'points':
                kind, values = 'point', [(name, str(label)) for label in prim['labels']]
            elif prim['kind'] == 'polyline':
                kind, values = 'frame', [(int(fridx),) for fridx in prim['fridx']]
            else:
                continue
            at = self._on_screen(np.asarray(prim['xyz'], dtype=float))
            distance = np.hypot((at[:, 0] - x) * width / height, at[:, 1] - y)
            if np.any(np.isfinite(distance)) and np.nanmin(distance) < best[kind][0]:
                k = int(np.nanargmin(distance))
                best[kind] = float(distance[k]), (kind, *values[k])
        return best['point'][1] or best['frame'][1]

    def _fill_base(self):
        systems = self.session.scene.systems()
        current = self.base.currentText() or (WORLD if WORLD in systems else CAMERA_SYSTEM)
        self.base.blockSignals(True)
        self.base.clear()
        self.base.addItems(systems)
        self.base.setCurrentText(current if current in systems else CAMERA_SYSTEM)
        self.base.blockSignals(False)
        if self.base.currentText() != current:  # it is not defined any more
            self.baseChanged.emit(self.base.currentText())

    def _on_base(self, name):
        self.baseChanged.emit(name)
        self._first = True
        self.update_scene()

    def _on_display(self):
        self._fill_base()
        self.update_scene()

    def _on_grid(self, on):
        if on:
            self.plotter.show_grid(color='#9aa0a6', font_size=9, n_xlabels=4, n_ylabels=4, n_zlabels=3,
                                   xtitle='x', ytitle='y', ztitle='z')
        else:
            self.plotter.remove_bounds_axes()
        self.plotter.render()

    def set_frame(self, fridx):
        self.fridx = fridx
        self.update_scene()

    # -----------------------------------------------------------------------------------------------------------------
    def update_scene(self):
        base = self.base.currentText() or CAMERA_SYSTEM
        wanted, self._shown = {}, []
        for item in self.session.scene.items():
            if not self.display.is_shown(item.key, VIEW_3D):
                continue
            primitives, stamp = self.display.geometry(item.key, base, self.fridx)
            color = self.display.color(item.key)
            for i, prim in enumerate(primitives):
                wanted[f"{item.key[0]}/{item.key[1]}/{i}"] = (prim, color, (stamp, base))
                self._shown.append((item.key, prim))
        for name in [n for n in self._drawn if n.split('#')[0] not in wanted]:
            self.plotter.remove_actor(name, render=False)
            del self._drawn[name]
        for name, (prim, color, stamp) in wanted.items():
            if self._drawn.get(name) != stamp:
                self._draw(name, prim, color, stamp)
        if self._look_from_camera():
            self._first = False
        elif self._first and self._drawn:
            self._usual_lens()
            self.plotter.view_isometric(render=False)
            self.plotter.camera.is_set = True  # else PyVista shows everything again with the next rendering
            self.plotter.reset_camera(bounds=self._content_bounds(wanted), render=False)
            self._first = False
        self.plotter.render()

    @staticmethod
    def _content_bounds(wanted):
        """Bounds of what is drawn apart from the cameras, which are far away and would make the rest tiny. None
        (everything) if there is nothing else."""
        xyz = [np.asarray(prim['xyz'], dtype=float).reshape(-1, 3) for name, (prim, _, _) in wanted.items()
               if not name.startswith(CAMERAS + '/')]
        xyz = np.concatenate(xyz) if xyz else np.zeros((0, 3))
        xyz = xyz[np.all(np.isfinite(xyz), axis=1)]
        if len(xyz) == 0 or not np.any(np.ptp(xyz, axis=0) > 0):
            return None
        return np.stack((xyz.min(axis=0), xyz.max(axis=0)), axis=1).ravel().tolist()

    def _mesh(self, name, mesh, stamp, **kwargs):
        self.plotter.add_mesh(mesh, name=name, reset_camera=False, render=False, **kwargs)
        self._drawn[name] = stamp

    def _draw(self, name, prim, color, stamp):
        import pyvista as pv
        kind, xyz = prim['kind'], np.asarray(prim['xyz'], dtype=float)
        rgb = [c / 255 for c in color]
        # The same thing at another place: its points are moved, which is much faster than drawing it anew
        looks = (kind, color, xyz.shape, tuple(prim.get('labels') or ()), tuple(prim.get('colors') or ()))
        looked, meshes = self._meshes.get(name, (None, []))
        if name in self._drawn and looks == looked:
            for part, mesh, sel in meshes:
                mesh.points = xyz[sel].reshape(-1, 3)
                self._drawn[part] = stamp
            self._drawn[name] = stamp
            return
        self._meshes.pop(name, None)
        if kind == 'points':
            mesh = pv.PolyData(xyz)
            mesh.point_data['labels'] = [str(v) for v in prim['labels']]
            self._mesh(name, mesh, stamp, color=rgb, point_size=9, render_points_as_spheres=True)
            self.plotter.add_point_labels(mesh, 'labels', name=name + '#labels',
                                          font_size=11, text_color=rgb, shape=None, show_points=False,
                                          always_visible=True, reset_camera=False, render=False)
            self._drawn[name + '#labels'] = stamp
            self._meshes[name] = looks, [(name + '#labels', mesh, slice(None))]
        elif kind == 'segments':
            if prim['colors'] is None:
                parts = [(name, _segments_mesh(xyz), slice(None))]
                self._mesh(name, parts[0][1], stamp, color=rgb, line_width=1.5)
            else:
                parts = []
                for axis in dict.fromkeys(prim['colors']):
                    sel = np.array([c == axis for c in prim['colors']])
                    parts.append((f"{name}#{axis}", _segments_mesh(xyz[sel]), sel))
                    self._mesh(*parts[-1][:2], stamp, color=[c / 255 for c in AXIS_COLORS[axis]], line_width=3)
                self._drawn[name] = stamp
            self._meshes[name] = looks, parts
        elif kind == 'polyline':
            pairs = _polyline_segments(xyz)
            if len(pairs):
                self._mesh(name, _segments_mesh(pairs), stamp, color=rgb, line_width=1, opacity=0.7)
            else:
                self.plotter.remove_actor(name, render=False)
                self._drawn[name] = stamp
        elif kind == 'polygon':
            faces = np.concatenate(([len(xyz)], np.arange(len(xyz))))
            self._mesh(name, pv.PolyData(xyz, faces=faces), stamp, color=rgb, opacity=0.25, show_edges=True)

    def showEvent(self, event):
        super().showEvent(event)
        QtCore.QTimer.singleShot(0, self, lambda: self._closed or self.appeared.emit(self))

    def closeEvent(self, event):
        """When the result is closed (closing the dock only hides it). VTK has to be shut down before Qt deletes the widget."""
        if not self._closed:
            self._closed = True
            self.display.changed.disconnect(self._on_display)
            self.plotter.close()
            self.closed.emit(self)
        super().closeEvent(event)
