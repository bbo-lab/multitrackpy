"""3d view of the scene in a base coordinate system that can be chosen (PyVista / VTK)."""
import numpy as np
from PySide6 import QtCore, QtWidgets

from multitrackpy.gui.display import AXIS_COLORS, VIEW_3D
from multitrackpy.naming import CAMERA_SYSTEM, WORLD
from multitrackpy.scene import CAMERAS


def available():
    """None if the 3d view can be used, else the reason why not."""
    try:
        import pyvista  # noqa: F401
        import pyvistaqt  # noqa: F401
    except ImportError as e:
        return f"The 3d view needs PyVista: pip install pyvista pyvistaqt ({e})"
    return None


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

    def __init__(self, session, display, parent=None):
        super().__init__(parent)
        self._closed = False
        from pyvistaqt import QtInteractor
        self.session, self.display = session, display
        self.fridx = 0
        self._drawn = {}  # actor name -> stamp of what it shows
        self._first = True

        self.base = QtWidgets.QComboBox()
        self.base.setToolTip("Coordinate system that the scene is drawn in")
        self._fill_base()
        self.base.currentTextChanged.connect(self._on_base)
        reset = QtWidgets.QToolButton(text='Fit')
        reset.setToolTip("Show everything")
        reset.clicked.connect(lambda: self.plotter.reset_camera())
        self.grid = QtWidgets.QToolButton(text='Grid', checkable=True)
        self.grid.setToolTip("Axes with ticks, in the units of the calibration")
        self.grid.toggled.connect(self._on_grid)
        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(4, 2, 4, 2)
        for widget in (QtWidgets.QLabel('Base'), self.base, reset, self.grid):
            bar.addWidget(widget)
        bar.addStretch(1)

        self.plotter = QtInteractor(self)
        self.plotter.set_background('#202124')
        self.plotter.add_axes(color='white')
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(bar)
        layout.addWidget(self.plotter.interactor, 1)
        display.changed.connect(self._on_display)

    def _fill_base(self):
        systems = self.session.scene.systems()
        current = self.base.currentText() or (WORLD if WORLD in systems else CAMERA_SYSTEM)
        self.base.blockSignals(True)
        self.base.clear()
        self.base.addItems(systems)
        self.base.setCurrentText(current if current in systems else CAMERA_SYSTEM)
        self.base.blockSignals(False)

    def _on_base(self, name):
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
        wanted = {}
        for item in self.session.scene.items():
            if not self.display.is_shown(item.key, VIEW_3D):
                continue
            primitives, stamp = self.display.geometry(item.key, base, self.fridx)
            color = self.display.color(item.key)
            for i, prim in enumerate(primitives):
                wanted[f"{item.key[0]}/{item.key[1]}/{i}"] = (prim, color, (stamp, base))
        for name in [n for n in self._drawn if n.split('#')[0] not in wanted]:
            self.plotter.remove_actor(name, render=False)
            del self._drawn[name]
        for name, (prim, color, stamp) in wanted.items():
            if self._drawn.get(name) != stamp:
                self._draw(name, prim, color, stamp)
        if self._first and self._drawn:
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
        if kind == 'points':
            self._mesh(name, pv.PolyData(xyz), stamp, color=rgb, point_size=9, render_points_as_spheres=True)
            self.plotter.add_point_labels(xyz, [str(v) for v in prim['labels']], name=name + '#labels',
                                          font_size=11, text_color=rgb, shape=None, show_points=False,
                                          always_visible=True, reset_camera=False, render=False)
            self._drawn[name + '#labels'] = stamp
        elif kind == 'segments':
            if prim['colors'] is None:
                self._mesh(name, _segments_mesh(xyz), stamp, color=rgb, line_width=1.5)
            else:
                for axis in dict.fromkeys(prim['colors']):
                    sel = np.array([c == axis for c in prim['colors']])
                    self._mesh(f"{name}#{axis}", _segments_mesh(xyz[sel]), stamp,
                               color=[c / 255 for c in AXIS_COLORS[axis]], line_width=3)
                self._drawn[name] = stamp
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

    def closeEvent(self, event):
        """Also called when the subwindow is closed. VTK has to be shut down before Qt deletes the widget."""
        if not self._closed:
            self._closed = True
            self.display.changed.disconnect(self._on_display)
            self.plotter.close()
            self.closed.emit(self)
        super().closeEvent(event)
