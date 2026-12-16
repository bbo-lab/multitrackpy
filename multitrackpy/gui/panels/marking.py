"""Marking objects in the videos: the dock with the objects and their points, and what a click in a video does.
The work is done by session/marking.py; this only collects the input and draws the clicks."""
import numpy as np
from PySide6 import QtCore, QtWidgets

from multitrackpy import kinds, markedobjects as mo, plugins, scene as sc
from multitrackpy.gui.display import VIEW_3D, VIEW_VIDEO
from multitrackpy.gui.panels import Action, Panel
from multitrackpy.gui.retracking import RETRACK, ImportQuestion, track_again
from multitrackpy.naming import CAMERA_SYSTEM, TRACKING_LEDS, object_name
from multitrackpy.paths import decode_path

ORDER = 20
SYSTEM_TEXT = {CAMERA_SYSTEM: "camera_system: fixed in the room", TRACKING_LEDS: "tracking_leds: moves with the LEDs"}


class OptionChoice(QtWidgets.QWidget):
    """The option of a kind of objects (kinds.Option), e.g. the pitch offset of anat: one of its choices, or custom with a
    number. Hidden for kinds that have none."""
    changed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.option = None
        self.label = QtWidgets.QLabel()
        self.choice = QtWidgets.QComboBox()
        self.number = QtWidgets.QDoubleSpinBox()
        self.number.setDecimals(1)
        self.number.setKeyboardTracking(False)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.label)
        layout.addWidget(self.choice, 1)
        layout.addWidget(self.number)
        self.choice.currentIndexChanged.connect(self._on_choice)
        self.number.valueChanged.connect(lambda value: self.changed.emit())

    def show_option(self, option, value):
        """option: None for none. value: (name, number)."""
        self.setVisible(option is not None)
        if option is None:
            return
        with QtCore.QSignalBlocker(self):
            if option is not self.option:
                self.option = option
                self.label.setText(option.label)
                self.number.setRange(*option.limits)
                self.number.setSuffix(option.unit)
                for widget in (self.choice, self.number):
                    widget.setToolTip(option.tip)
                with QtCore.QSignalBlocker(self.choice):
                    self.choice.clear()
                    for name, number in option.choices.items():
                        self.choice.addItem(f"{name}: {number:g}{option.unit}", name)
                    self.choice.addItem(kinds.CUSTOM, kinds.CUSTOM)
            self.choice.setCurrentIndex(max(0, self.choice.findData(value[0])))
            self._on_choice()
            if value[0] == kinds.CUSTOM:
                self.number.setValue(value[1])

    def _on_choice(self):
        name = self.choice.currentData()
        self.number.setEnabled(name == kinds.CUSTOM)
        if name != kinds.CUSTOM:
            with QtCore.QSignalBlocker(self.number):
                self.number.setValue(self.option.choices[name])
        self.changed.emit()

    def value(self):
        """(name, number)"""
        name = self.choice.currentData()
        return self.option.value(name, float(self.number.value()) if name == kinds.CUSTOM else None)


class NewObjectDialog(QtWidgets.QDialog):
    """Name, kind, coordinate system and time of a new object, and the option of its kind."""

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.setWindowTitle("New object")
        self.session, self.marking = session, session.marking
        self.kind = QtWidgets.QComboBox()
        for name, kind in kinds.available().items():
            self.kind.addItem(kind.TEXT or name, name)
        self.name = QtWidgets.QLineEdit()
        self.name.setPlaceholderText("used in file names: no spaces")
        self.system = QtWidgets.QComboBox()
        for system, text in SYSTEM_TEXT.items():
            self.system.addItem(text, system)
        self.time = QtWidgets.QComboBox()
        self.time.addItem("fixed: one position per point", False)
        self.time.addItem("dynamic: a position per frame", True)
        self.option = OptionChoice()
        self.message = QtWidgets.QLabel("")
        self.message.setStyleSheet("color: #d9534f;")
        self.message.setWordWrap(True)
        form = QtWidgets.QFormLayout()
        form.addRow("Kind", self.kind)
        form.addRow("Name", self.name)
        form.addRow("Lives in", self.system)
        form.addRow("Time", self.time)
        form.addRow(self.option)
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
        if self.kind.currentData() is None:
            return  # there are no kinds
        kind = kinds.of(self.kind.currentData())
        proposed = {k.name: k.name if k.PROPOSED is None else k.PROPOSED for k in kinds.available().values()}
        if self.name.text() in ('', *proposed.values()):  # not if the user has chosen one
            name = proposed[kind.name]
            self.name.setText(name if name not in self.session.scene.objects else '')
        if kind.LIVES_IN is not None:
            self.system.setCurrentIndex(self.system.findData(kind.LIVES_IN))
            self.time.setCurrentIndex(self.time.findData(False))
        self.system.setEnabled(kind.LIVES_IN is None)
        self.time.setEnabled(kind.LIVES_IN is None)
        self.option.show_option(kind.OPTION, self.marking.options.get(kind.name))

    def values(self):
        return {'name': self.name.text().strip(), 'kind': self.kind.currentData(),
                'coordinate_system': self.system.currentData(), 'dynamic': self.time.currentData()}

    def accept(self):
        """Creates the object; stays open with the reason if that is not possible."""
        try:
            self.created = self.marking.add_object(**self.values())
            if kinds.of(self.created.kind).OPTION is not None:  # undo takes it back with the object
                self.marking.set_option(self.created.kind, *self.option.value(), undoable=False)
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
        new.setToolTip("Create an object: " + ", ".join(k.TEXT or name for name, k in kinds.available().items()))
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
        self.option = OptionChoice()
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
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(top)
        layout.addWidget(self.points, 1)
        layout.addLayout(buttons)
        layout.addWidget(self.option)
        layout.addWidget(self.info)

        self.objects.currentIndexChanged.connect(lambda i: self._fill_points())
        self.points.currentItemChanged.connect(lambda *args: work.toolChanged.emit())
        self.option.changed.connect(self._on_option)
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
                            "solved" if used else "not from clicks: imported, or as it is in the file")
            if not solved:
                item.setForeground(0, self.palette().color(self.palette().ColorRole.PlaceholderText))
            if point == select:
                self.points.setCurrentItem(item)
        if self.points.currentItem() is None and self.points.topLevelItemCount():
            self.points.setCurrentItem(self.points.topLevelItem(0))
        self.points.blockSignals(False)
        obj = self.marking.objects.get(name)
        self.remove_action.setEnabled(obj is not None)
        self.info.setText("No object yet: create one with New..." if obj is None else self._describe(obj))
        option = None if obj is None or not self._defines(obj) else kinds.of(obj.kind).OPTION
        self.option.show_option(option, None if option is None else self.marking.options[obj.kind])
        self.work.toolChanged.emit()

    def _defines(self, obj):
        """Whether a coordinate system is made from this object: there can be others of its kind."""
        return self.marking.made_from.get(kinds.of(obj.kind).DEFINES) == obj.name

    def _describe(self, obj):
        kind = kinds.of(obj.kind)
        lines = [f"{obj.kind}, {'dynamic' if obj.dynamic else 'fixed'} in {obj.coordinate_system}"
                 + ("" if obj.given is None else ", imported" if obj.given['from'] else ", positions from its file")]
        if self._defines(obj):
            problem = self.marking.system_problem(kind.DEFINES)
            lines.append(f"{kind.DEFINES} is " + ("defined" if problem is None else f"not defined: {problem}"))
            lines.append(plugins.call(f"Kind {obj.kind}", kind.warning, obj.solution['points'], self.session.rig))
        lines.append(plugins.call(f"Kind {obj.kind}", kind.describe, None if obj.dynamic else obj.solution['points'],
                                  self.session.result.model.unit or ''))
        return "\n".join(line for line in lines if line)

    def _on_option(self):
        obj = self.marking.objects.get(self.current_object())
        if obj is not None and self.option.value() != self.marking.options.get(obj.kind):
            self.marking.set_option(obj.kind, *self.option.value())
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
        system = kinds.of(obj.kind).DEFINES
        for where in (VIEW_3D, VIEW_VIDEO):
            self.display.shown[where].add((sc.OBJECT, obj.name))
            if system is not None:
                self.display.shown[where].add((sc.SYSTEM, system))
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
