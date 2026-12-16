"""Marking objects in the videos: the dock with the objects and their points, and what a click in a video does.
The work is done by session/marking.py; this only collects the input and draws the clicks."""
import numpy as np
from PySide6 import QtCore, QtWidgets

from multitrackpy import markedobjects as mo, scene as sc
from multitrackpy.gui.display import VIEW_3D, VIEW_VIDEO
from multitrackpy.gui.panels import Action, Panel
from multitrackpy.gui.retracking import RETRACK, ImportQuestion, track_again
from multitrackpy.naming import ANAT, CAMERA_SYSTEM, TRACKING_LEDS, WORLD, object_name
from multitrackpy.paths import decode_path
from multitrackpy.transformations import PITCH_CUSTOM, PITCH_OFFSETS

ORDER = 20
KINDS = {  # kind -> (text, default name, coordinate system and time if the kind fixes them)
    mo.KIND_POINTS: ("points", "", None),
    mo.KIND_XYPLANE: ("xy plane (defines world)", "xyplane", (CAMERA_SYSTEM, False)),
    mo.KIND_ANATOMY: ("anatomy: eyes and nose (defines anat)", "anatomy", (TRACKING_LEDS, False)),
    mo.KIND_RECTANGLE: ("rectangle, e.g. a screen", "rectangle", None),
}
SYSTEM_OF_KIND = {mo.KIND_XYPLANE: WORLD, mo.KIND_ANATOMY: ANAT}
SYSTEM_TEXT = {CAMERA_SYSTEM: "camera_system: fixed in the room", TRACKING_LEDS: "tracking_leds: moves with the LEDs"}


class PitchChoice(QtWidgets.QWidget):
    """Pitch offset of anat: none, rat, mouse, or custom with an angle."""
    changed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.choice = QtWidgets.QComboBox()
        for name, degrees in PITCH_OFFSETS.items():
            self.choice.addItem(f"{name}: {degrees:g}°", name)
        self.choice.addItem(PITCH_CUSTOM, PITCH_CUSTOM)
        self.degrees = QtWidgets.QDoubleSpinBox()
        self.degrees.setRange(-90, 90)
        self.degrees.setDecimals(1)
        self.degrees.setSuffix("°")
        self.degrees.setKeyboardTracking(False)
        tip = ("Pitch offset of anat: a positive angle pitches the anatomical axes up, such that forward points "
               "above the line from the eyes to the nose")
        self.choice.setToolTip(tip)
        self.degrees.setToolTip(tip)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.choice, 1)
        layout.addWidget(self.degrees)
        self.choice.currentIndexChanged.connect(self._on_choice)
        self.degrees.valueChanged.connect(lambda value: self.changed.emit())
        self._on_choice()

    def _on_choice(self):
        name = self.choice.currentData()
        self.degrees.setEnabled(name == PITCH_CUSTOM)
        if name != PITCH_CUSTOM:
            with QtCore.QSignalBlocker(self.degrees):
                self.degrees.setValue(PITCH_OFFSETS[name])
        self.changed.emit()

    def value(self):
        """(pitch_offset, degrees) as transformations.pitch_rule takes them."""
        name = self.choice.currentData()
        return name, (float(self.degrees.value()) if name == PITCH_CUSTOM else None)

    def set_value(self, name, degrees):
        with QtCore.QSignalBlocker(self):
            self.choice.setCurrentIndex(max(0, self.choice.findData(name)))
            if name == PITCH_CUSTOM:
                self.degrees.setValue(degrees)


class NewObjectDialog(QtWidgets.QDialog):
    """Name, kind, coordinate system and time of a new object; for an anatomy also the pitch offset of anat."""

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.setWindowTitle("New object")
        self.session, self.marking = session, session.marking
        self.kind = QtWidgets.QComboBox()
        for kind, (text, _, _) in KINDS.items():
            self.kind.addItem(text, kind)
        self.name = QtWidgets.QLineEdit()
        self.name.setPlaceholderText("used in file names: no spaces")
        self.system = QtWidgets.QComboBox()
        for system, text in SYSTEM_TEXT.items():
            self.system.addItem(text, system)
        self.time = QtWidgets.QComboBox()
        self.time.addItem("fixed: one position per point", False)
        self.time.addItem("dynamic: a position per frame", True)
        self.pitch = PitchChoice()
        self.pitch_label = QtWidgets.QLabel("Pitch offset")
        self.message = QtWidgets.QLabel("")
        self.message.setStyleSheet("color: #d9534f;")
        self.message.setWordWrap(True)
        form = QtWidgets.QFormLayout()
        form.addRow("Kind", self.kind)
        form.addRow("Name", self.name)
        form.addRow("Lives in", self.system)
        form.addRow("Time", self.time)
        form.addRow(self.pitch_label, self.pitch)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.message)
        layout.addWidget(buttons)
        self.kind.currentIndexChanged.connect(self._on_kind)
        self._on_kind()

    def _on_kind(self):
        kind = self.kind.currentData()
        _, name, fixed = KINDS[kind]
        if self.name.text() in [k[1] for k in KINDS.values()]:
            self.name.setText(name if name not in self.session.scene.objects else '')
        if fixed is not None:
            self.system.setCurrentIndex(self.system.findData(fixed[0]))
            self.time.setCurrentIndex(self.time.findData(fixed[1]))
        self.system.setEnabled(fixed is None)
        self.time.setEnabled(fixed is None)
        anatomy = kind == mo.KIND_ANATOMY
        self.pitch.setVisible(anatomy)
        self.pitch_label.setVisible(anatomy)
        if anatomy:
            self.pitch.set_value(*self.marking.pitch)

    def values(self):
        return {'name': self.name.text().strip(), 'kind': self.kind.currentData(),
                'coordinate_system': self.system.currentData(), 'dynamic': self.time.currentData()}

    def accept(self):
        """Creates the object; stays open with the reason if that is not possible."""
        try:
            self.created = self.marking.add_object(**self.values())
            if self.created.kind == mo.KIND_ANATOMY:
                self.marking.set_pitch(*self.pitch.value(), undoable=False)  # undo takes back the object
        except ValueError as e:
            self.message.setText(str(e))
            return
        super().accept()


class MarkingPanel(Panel):
    TITLE, IS_TOOL = "Marking", True
    ACTIONS = [Action("&Mark", "&New object...", lambda panel: panel.new_object()),
               Action("&Mark", "&Import object...", lambda panel: panel.import_dialog()),
               Action("&Mark", "&Remove object", lambda panel: panel.remove_object()),
               Action("&Mark", "&Marking tool on / off", lambda panel: panel.mark.toggle(), "M")]

    def __init__(self, work):
        super().__init__(work)
        self.marking = self.session.marking
        self.objects = QtWidgets.QComboBox()
        self.objects.setToolTip("The object that is marked")
        new = QtWidgets.QToolButton(text="New...")
        new.setToolTip("Create an object: points, an xy plane, an anatomy, or a rectangle")
        new.clicked.connect(self.new_object)
        more = QtWidgets.QToolButton(text="...")
        more.setToolTip("Import an object from another recording, remove the selected one")
        more.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        menu = QtWidgets.QMenu(more)
        menu.addAction("Import object...", self.import_dialog)
        self.remove_action = menu.addAction("Remove object", self.remove_object)
        more.setMenu(menu)
        self.mark = self.tool_button("Mark", "Tool: a left click in a video sets the selected point there, dragging moves "
                                             "a click, a right click removes the click under the cursor (M)")
        self.points = QtWidgets.QTreeWidget()
        self.points.setColumnCount(4)
        self.points.setHeaderLabels(["Point", "Clicks", "Used", "Error (px)"])
        self.points.setRootIsDecorated(False)
        self.points.setUniformRowHeights(True)
        self.points.header().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        for column in (1, 2, 3):
            self.points.header().setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeToContents)
        add = QtWidgets.QToolButton(text="Add point")
        add.clicked.connect(self.add_point)
        clear = QtWidgets.QToolButton(text="Remove clicks")
        clear.setToolTip("Remove all clicks of the selected point")
        clear.clicked.connect(self.remove_clicks)
        remove = QtWidgets.QToolButton(text="Remove point")
        remove.setToolTip("Remove the selected point with its clicks")
        remove.clicked.connect(self.remove_point)
        self.pitch = PitchChoice()
        self.pitch_label = QtWidgets.QLabel("Pitch offset")
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.objects, 1)
        top.addWidget(new)
        top.addWidget(more)
        top.addWidget(self.mark)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(add)
        buttons.addWidget(clear)
        buttons.addWidget(remove)
        buttons.addStretch(1)
        pitch = QtWidgets.QHBoxLayout()
        pitch.addWidget(self.pitch_label)
        pitch.addWidget(self.pitch, 1)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(top)
        layout.addWidget(self.points, 1)
        layout.addLayout(buttons)
        layout.addLayout(pitch)
        layout.addWidget(self.info)

        self.objects.currentIndexChanged.connect(lambda i: self._fill_points())
        self.points.currentItemChanged.connect(lambda *args: work.toolChanged.emit())
        self.pitch.changed.connect(self._on_pitch)
        self.refresh()

    # -----------------------------------------------------------------------------------------------------------------
    def current_object(self):
        name = self.objects.currentText()
        return name if name in self.marking.objects else None

    def current_point(self):
        item = self.points.currentItem()
        return None if item is None else item.text(0)

    def active(self):
        return super().active() and self.current_object() is not None

    def set_frame(self, fridx):
        pass  # the same in all frames

    def refresh(self, select_object=None, select_point=None):
        name = select_object or self.current_object()
        point = select_point or self.current_point()
        with QtCore.QSignalBlocker(self.objects):
            self.objects.clear()
            self.objects.addItems(list(self.marking.objects))
            if name in self.marking.objects:
                self.objects.setCurrentText(name)
        self._fill_points(point)

    def _changed(self, **select):
        """Something was marked here: shows it here and everywhere else."""
        self.refresh(**select)
        self.work.session_changed(by=self)

    def _fill_points(self, select=None):
        name = self.current_object()
        self.points.blockSignals(True)
        self.points.clear()
        rows = [] if name is None else self.marking.point_table(name)
        for point, n_clicks, used, rms, solved in rows:
            item = QtWidgets.QTreeWidgetItem(self.points, [point, str(n_clicks), str(used),
                                                           '' if not np.isfinite(rms) else f"{rms:.2f}"])
            item.setToolTip(0, "not solved yet: needs clicks in two views that differ" if not solved else
                            "solved" if used else "position imported from another recording")
            if not solved:
                item.setForeground(0, self.palette().color(self.palette().ColorRole.PlaceholderText))
            if point == select:
                self.points.setCurrentItem(item)
        if self.points.currentItem() is None and self.points.topLevelItemCount():
            self.points.setCurrentItem(self.points.topLevelItem(0))
        self.points.blockSignals(False)
        obj = self.marking.objects.get(name)
        system = SYSTEM_OF_KIND.get(obj.kind) if obj is not None else None
        anatomy = system == ANAT and self.marking.made_from.get(ANAT) == name
        self.pitch.setVisible(anatomy)
        self.pitch_label.setVisible(anatomy)
        if anatomy:
            self.pitch.set_value(*self.marking.pitch)
        text = "No object yet: create one with New..." if obj is None else (
            f"{obj.kind}, {'dynamic' if obj.dynamic else 'fixed'} in {obj.coordinate_system}"
            + ("" if obj.given is None else ", imported"))
        self.remove_action.setEnabled(obj is not None)
        if system is not None and self.marking.made_from.get(system) == name:
            problem = self.marking.system_problem(system)
            text += f"\n{system} is defined" if problem is None else f"\n{system} is not defined: {problem}"
        if obj is not None and obj.kind == mo.KIND_RECTANGLE:
            text += "\n" + self._rectangle_text(obj)
        self.info.setText(text)
        self.work.toolChanged.emit()

    def _rectangle_text(self, obj):
        text = "Corners one after the other around it; for a screen from its upper left corner clockwise."
        if obj.dynamic:
            return text
        try:
            r = obj.rectangle()
        except ValueError as e:
            return f"{text}\n{e}"
        unit = self.session.result.model.unit or ''
        return (f"{r.width:.2f} × {r.height:.2f} {unit}, corners off by up to {np.nanmax(r.distance):.2f} {unit}"
                + ("" if np.all(np.isfinite(r.distance)) else "; the missing corner follows from the others"))

    def _on_pitch(self):
        if self.pitch.isVisible() and self.pitch.value() != (
                self.marking.pitch[0], self.marking.pitch[1] if self.marking.pitch[0] == PITCH_CUSTOM else None):
            self.marking.set_pitch(*self.pitch.value())
            self.work.session_changed(by=self)

    # -----------------------------------------------------------------------------------------------------------------
    def new_object(self):
        dialog = NewObjectDialog(self.session, self)
        if dialog.exec() == QtWidgets.QDialog.Accepted:
            self.object_created(dialog.created)

    def import_dialog(self):
        file, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import an object of another recording",
                                                        str(self.session.prefix.parent), "Objects (*_object_*.yml)")
        if not file:
            return
        name, ok = QtWidgets.QInputDialog.getText(self, "Import object", "Name of the object here",
                                                  text=object_name(file) if '_object_' in file else '')
        if ok:
            self.import_object(file, name.strip() or None)

    def import_object(self, file, name=None):
        """Imports an object. If it belongs to other LEDs, the user is asked whether to align it or to track again with
        these LEDs. Returns whether it was imported; the panel says why not."""
        try:
            obj, leds = self.marking.check_import(file, name)
            if leds is not None and not leds.identical:
                how = self._ask_import(obj.name, leds)
                if how is None:
                    return False
                if how == RETRACK:
                    problem = self._retracking_problem()  # again: "Track around" may have ended meanwhile
                    if problem is not None:
                        raise ValueError(problem)
                    if not track_again(self.session, mo.leds_next_to(decode_path(file)), self):
                        self.info.setText("Not imported: tracking was cancelled, nothing has changed")
                        return False
                    self.work.session_changed()
            obj = self.marking.import_object(file, name)
        except (ValueError, OSError, KeyError) as e:
            self.info.setText(f"Not imported: {e}")
            return False
        self.object_created(obj, mark=False)
        return True

    def _ask_import(self, name, leds):
        return ImportQuestion(name, leds, self._retracking_problem(), self).ask()

    def _retracking_problem(self):
        return self.work.busy or self.session.retracking.problem()

    def remove_object(self, ask=True):
        name = self.current_object()
        if name is None:
            return
        if ask and self.marking.has_files(name):
            answer = QtWidgets.QMessageBox.question(
                self, "Remove object", f"Remove '{name}' with all of its clicks?\n\nIts files are deleted when you save "
                                       f"the next time. Until then, undo brings it back.")
            if answer != QtWidgets.QMessageBox.Yes:
                return
        self.marking.remove_object(name)
        self._changed()

    def remove_point(self):
        name, point = self.current_object(), self.current_point()
        if name is None or point is None:
            return
        try:
            self.marking.remove_point(name, point)
        except ValueError as e:
            self.info.setText(str(e))
            return
        self._changed()

    def select(self, name, point=None):
        if name not in self.marking.objects:
            return False
        self.refresh(select_object=name, select_point=point)
        return True

    def object_created(self, obj, mark=True):
        """Shows a new object everywhere and selects it. mark: switches the tool on."""
        for where in (VIEW_3D, VIEW_VIDEO):
            self.display.shown[where].add((sc.OBJECT, obj.name))
            if obj.kind in SYSTEM_OF_KIND:
                self.display.shown[where].add((sc.SYSTEM, SYSTEM_OF_KIND[obj.kind]))
        self._changed(select_object=obj.name)
        if mark:
            self.mark.setChecked(True)

    def add_point(self):
        name = self.current_object()
        if name is None:
            return
        obj = self.marking.objects[name]
        default = f"p{len(obj.point_names)}"
        point, ok = QtWidgets.QInputDialog.getText(self, "Add point", "Name of the point", text=default)
        if ok:
            self.add_named_point(point.strip())

    def add_named_point(self, point):
        try:
            self.marking.add_point(self.current_object(), point)
        except ValueError as e:
            self.info.setText(str(e))
            return
        self._changed(select_point=point)

    def remove_clicks(self):
        name, point = self.current_object(), self.current_point()
        if name is not None and point is not None:
            self.marking.remove_click(name, point)
            self._changed()

    # -----------------------------------------------------------------------------------------------------------------
    def select_next(self, step=1):
        n = self.points.topLevelItemCount()
        if n:
            i = self.points.indexOfTopLevelItem(self.points.currentItem())
            self.points.setCurrentItem(self.points.topLevelItem((i + step) % n))

    def grab(self, fridx, i_cam, x, y, tolerance=10.0):
        """The click there: (point, its frame)."""
        return self.marking.click_at(self.current_object(), fridx, i_cam, (x, y), tolerance) if self.active() else None

    def drop(self, grabbed, fridx, i_cam, x, y, tolerance=10.0):
        point, frame = grabbed
        self.marking.set_click(self.current_object(), point, frame, i_cam, (x, y))
        self._changed(select_point=point)

    def click(self, fridx, i_cam, x, y, remove=False, tolerance=10.0):
        name = self.current_object()
        if not self.active():
            return False
        obj = self.marking.objects[name]
        if remove:
            hit = self.marking.click_at(name, fridx, i_cam, (x, y), tolerance)
            if hit is None:
                return False
            self.marking.remove_click(name, hit[0], hit[1], i_cam)
            point = hit[0]
        else:
            point = self.current_point()
            if point is None:  # an object without points yet (plain points, xy plane): the first one
                point = f"p{len(obj.point_names)}"
            self.marking.set_click(name, point, fridx, i_cam, (x, y),
                                   replace_camera=self.marking.one_click_per_camera(obj))
        self._changed(select_point=point)
        return True

    def draw(self, view):
        """The clicks of the object that is marked, and for the selected point the rays of its other clicks."""
        name, point = self.current_object(), self.current_point()
        if name is None:
            return
        obj, color = self.marking.objects[name], self.display.color((sc.OBJECT, name))
        index, xy, _ = self.marking.clicks_in_view(name, view.fridx, view.i_cam)
        if len(xy):
            view.overlay.points(xy, color, 'x', size=12, width=2, z=14)
            selected = index == (obj.point_names.index(point) if point in obj.point_names else -1)
            if np.any(selected):
                view.overlay.points(xy[selected], (255, 255, 255), 'o', size=20, width=1.5, z=15)
        if not self.active() or point is None:
            return
        for _, ray in self.marking.epipolar_lines(name, point, view.fridx):
            line = sc.project(self.session.rig, view.i_cam, ray)
            ok = np.isfinite(line[:, 0])
            if np.count_nonzero(ok) > 1 and np.linalg.norm(np.ptp(line[ok], axis=0)) > 3:  # not the click's own view
                view.overlay.curve(line, color + (200,), width=1, z=9, style=QtCore.Qt.DashLine)
