"""Main window: arranges the views in the middle and the panels around them, and does what concerns the whole program:
opening, saving, undoing, navigating and playing. What an open result is made of is in workspace.py."""
import logging
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from multitrackpy import locations, plugins
from multitrackpy.gui import panels, view3d
from multitrackpy.gui.docks import Dock, ViewRegion, paint_at_once
from multitrackpy.gui.memory import ARRANGEMENT, RANGES, Memory
from multitrackpy.gui.player import Player
from multitrackpy.gui.reading import Reading
from multitrackpy.gui.videoview import VideoView
from multitrackpy.gui.widgets import TimeBox, fix_size
from multitrackpy.gui.workspace import Workspace
from multitrackpy.session import Session

logger = logging.getLogger(__name__)
FILE_FILTER = "multitrackpy results (*_transformation_*.yml *_object_*.yml);;All files (*)"
PLAY_RATES = (1, 5, 10, 25, 50, 100, 200, 500, 1000, None)  # frames per second, None: every frame
AREAS = {'left': QtCore.Qt.LeftDockWidgetArea, 'right': QtCore.Qt.RightDockWidgetArea,
         'top': QtCore.Qt.TopDockWidgetArea, 'bottom': QtCore.Qt.BottomDockWidgetArea}


class MainWindow(QtWidgets.QMainWindow):
    """Attributes:

    work       workspace.Workspace of the open result, None: there is none
    reading    reading.Reading: the images for its video views
    views      docks.ViewRegion with the views
    docks      name of a panel -> its dock
    memory     memory.Memory: what is remembered on this computer
    """

    def __init__(self, settings=None):
        """settings: QtCore.QSettings that remembers the last results and (if chosen in the menu "Views") the arrangement
        of the window, and range and gamma, on this computer. None: nothing is remembered."""
        super().__init__()
        self.memory = Memory(settings)
        self.setWindowTitle("multitrackpy")
        self.resize(1500, 950)
        self.work, self.reading, self.views_3d = None, None, []
        self.views = ViewRegion()
        self.setCentralWidget(self.views)
        self.player = Player(self)
        self.player.show.connect(self._show_playing)
        self.player.playingChanged.connect(self._on_playing)
        self._make_controls()
        self._make_actions()
        self.docks, self._panel_classes = {}, {}
        for name, panel_class in panels.available().items():
            if plugins.call(f"Panel {panel_class.__name__}", self._add_panel, name, panel_class, default=False):
                self._panel_classes[name] = panel_class
        for name, dock in self.docks.items():
            front = self.docks.get(self._panel_classes[name].BEHIND) if name in self._panel_classes else None
            if front is not None:
                self.tabifyDockWidget(front, dock)
                front.raise_()
        self.statusBar().showMessage("Open a result: File > Open")
        self._arranged = False  # whether the docks have their place: that of the last time, or the standard one
        if settings is not None:
            self._restore(settings)

    @property
    def session(self):
        return None if self.work is None else self.work.session

    @property
    def video_views(self):
        return [] if self.reading is None else self.reading.views

    # -----------------------------------------------------------------------------------------------------------------
    # Controls and menus
    def _make_controls(self):
        self.frame_box = TimeBox()
        self.frame_box.setMinimumWidth(110)
        self.frame_box.setToolTip("Time, as in the files with frame times. Without such files, it is the frame number of "
                                  "camera 1 (0-based, negative before its first frame). Each video shows its frame that is "
                                  "closest to this time")
        self.frame_box.valueChanged.connect(self.set_frame)
        self.window_box = QtWidgets.QSpinBox()
        self.window_box.setRange(0, 10 ** 7)
        self.window_box.setSpecialValueText("all")
        self.window_box.setSingleStep(100)
        self.window_box.setKeyboardTracking(False)
        self.window_box.setToolTip("Trajectories: frames shown before and after the current frame (all: the whole "
                                   "recording)")
        self.window_box.valueChanged.connect(lambda n: self.work and self.work.display.set_window(n or None))
        self.rate_box = QtWidgets.QComboBox()
        for rate in PLAY_RATES:
            self.rate_box.addItem("every frame" if rate is None else f"{rate} frames/s", rate)
        self.rate_box.setCurrentIndex(PLAY_RATES.index(25))
        self.rate_box.setToolTip("Speed of playing. Frames are left out if the videos cannot be read that fast; 'every "
                                 "frame' shows all of them, as fast as they can be read")
        self.rate_box.currentIndexChanged.connect(lambda i: self.player.set_rate(PLAY_RATES[i]))
        self.rate_label = QtWidgets.QLabel('')
        fix_size(self.rate_label, " 0000 images/s ")
        self.rate_label.setToolTip("Frames that are really shown per second")

    def _action(self, text, slot, shortcut=None, tip=None):
        action = QtGui.QAction(text, self)
        action.triggered.connect(lambda checked=False: slot())
        if shortcut:
            action.setShortcuts(shortcut if isinstance(shortcut, list) else [shortcut])
            action.setShortcutContext(QtCore.Qt.WindowShortcut)
        if tip:
            action.setToolTip(tip)
            action.setStatusTip(tip)
        return action

    def _switch(self, text, tip, slot, shortcut=None):
        action = QtGui.QAction(text, self, checkable=True)
        action.setStatusTip(tip)
        action.toggled.connect(slot)
        if shortcut:
            action.setShortcut(shortcut)
        return action

    def _make_actions(self):
        """The menus and the tool bar, without what belongs to the panels (see _add_panel)."""
        self._menus = {title: self.menuBar().addMenu(title) for title in ("&File", "&Edit", "&Views", "&Go")}
        file, edit, views, go = self._menus.values()
        self.recent_menu = QtWidgets.QMenu("Open &recent", self)
        self.recent_menu.setEnabled(False)
        self.locate_action = self._action("&Locate missing files...", self.locate_dialog)
        self.locate_action.setEnabled(False)
        file.addAction(self._action("&Open result...", self.open_dialog, QtGui.QKeySequence.Open))
        file.addMenu(self.recent_menu)
        file.addAction(self.locate_action)
        file.addAction(self._action("&Save", self.save, QtGui.QKeySequence.Save, "Write what was changed: marked objects "
                                    "and the transformations made from them, corrections and corrected poses"))
        file.addSeparator()
        file.addAction(self._action("&Quit", self.close, QtGui.QKeySequence.Quit))

        edit.addAction(self._action("&Undo", self.undo, QtGui.QKeySequence.Undo))
        edit.addAction(self._action("&Redo", lambda: self.undo(redo=True), ["Ctrl+Shift+Z", "Ctrl+Y"]))
        edit.addSeparator()
        edit.addAction(self._action("&Next point or LED", lambda: self.work and self.work.select_next(1), "."))
        edit.addAction(self._action("&Previous point or LED", lambda: self.work and self.work.select_next(-1), ","))

        self._after_views = views.addSeparator()  # before it: an entry per view, see _add_view
        views.addAction(self._action("&Tile docked views", lambda: self.views.tile(), tip="The views inside the window in "
                                     "a grid; those that were taken out stay where they are"))
        views.addAction(self._action("&Redock and tile all views", lambda: self.views.tile(redock=True),
                                     tip="All views in a grid, also those that were taken out of the window"))
        self.lens_action = self._switch("&Lens in the videos", "Show the image around the cursor enlarged (always shown "
                                        "while a click is dragged)",
                                        lambda on: [view.set_lens(on) for view in self.video_views], "Z")
        views.addAction(self.lens_action)
        views.addSeparator()
        self._after_docks = views.addSeparator()  # before it: an entry per panel
        self.remember_action = self._switch(
            "Re&member window arrangement", "Start the next time with the window, docks, views and timeline plots as they "
            "are when the program is closed, instead of the standard arrangement",
            lambda on: self.memory.set_remembers(ARRANGEMENT, on))
        self.remember_ranges_action = self._switch(
            "Remember range and &gamma", "Start the next time with the range and gamma that each camera has when the program "
            "is closed, instead of the full range", lambda on: self.memory.set_remembers(RANGES, on))
        views.addActions([self.remember_action, self.remember_ranges_action])

        self.play_action = self._action("&Play", self.toggle_playing, "Space")
        self._show_play_action(False)
        go.addAction(self.play_action)
        go.addSeparator()
        for text, step, key in (("Next frame", 1, "Right"), ("Previous frame", -1, "Left"),
                                ("10 frames forward", 10, "Shift+Right"), ("10 frames back", -10, "Shift+Left"),
                                ("100 frames forward", 100, "Ctrl+Right"), ("100 frames back", -100, "Ctrl+Left")):
            go.addAction(self._action(text, lambda step=step: self.step(step), key))
        go.addSeparator()
        problems = [self._action(f"{text} frame to check", lambda step=step: self.go_to_problem(step), key,
                                 f"{text} frame that is failed, undecided, or flagged as jump")
                    for text, step, key in (("Previous", -1, "P"), ("Next", 1, "N"))]
        go.addActions(problems[::-1])

        bar = self.addToolBar("Frame")
        bar.setObjectName("Frame")
        bar.setMovable(False)
        bar.addWidget(QtWidgets.QLabel(" Time "))
        bar.addWidget(self.frame_box)
        bar.addAction(self.play_action)
        bar.addWidget(self.rate_box)
        bar.addWidget(self.rate_label)
        bar.addSeparator()
        bar.addActions(problems)
        bar.addSeparator()
        bar.addWidget(QtWidgets.QLabel(" Trajectories ± "))
        bar.addWidget(self.window_box)

    def _menu(self, path):
        """The menu with this title ('A/B': B within A); a new one comes before "Views"."""
        if path not in self._menus:
            above, _, title = path.rpartition('/')
            if above:
                self._menus[path] = self._menu(above).addMenu(title)
            else:
                self._menus[path] = QtWidgets.QMenu(title, self)
                self.menuBar().insertMenu(self._menus["&Views"].menuAction(), self._menus[path])
        return self._menus[path]

    def _add_panel(self, name, panel_class):
        """The dock and the menu entries of a panel. The panel itself is made when a result is opened."""
        taken = {key.toString() for action in self.findChildren(QtGui.QAction) for key in action.shortcuts()}
        for action in panel_class.ACTIONS:
            menu, key = self._menu(action.menu), action.shortcut
            if action.text is None:
                menu.addSeparator()
                continue
            if key is not None and QtGui.QKeySequence(key).toString() in taken:  # Qt would ignore it for both
                plugins.report(f"Key {key} of panel {panel_class.__name__}", ValueError("it is used already"))
                key = None
            menu.addAction(self._action(action.text, lambda run=action.run: self._run(name, run), key, action.tip))
        if panel_class.TITLE is not None:
            dock = Dock(panel_class.TITLE, self)
            dock.setObjectName(panel_class.TITLE)
            dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable | QtWidgets.QDockWidget.DockWidgetFloatable)
            self.addDockWidget(AREAS[panel_class.AREA], dock)
            self._menus["&Views"].insertAction(self._after_docks, dock.toggleViewAction())
            self.docks[name] = dock
        return True

    def _run(self, name, run):
        if self.work is not None and name in self.work.panels:
            run(self.work.panels[name])

    def _raise(self, panel):
        for name, dock in self.docks.items():
            if self.work.panels.get(name) is panel:
                dock.raise_()

    # -----------------------------------------------------------------------------------------------------------------
    # What is remembered
    def _restore(self, settings):
        self.remember_ranges_action.setChecked(self.memory.remembers(RANGES))
        if self.memory.remembers(ARRANGEMENT):
            self.remember_action.setChecked(True)
            if isinstance(settings.value('geometry'), QtCore.QByteArray):
                self.restoreGeometry(settings.value('geometry'))
            if isinstance(settings.value('state'), QtCore.QByteArray):
                self._arranged = self.restoreState(settings.value('state'))
        self.lens_action.setChecked(settings.value('lens', False, type=bool))
        self.rate_box.setCurrentIndex(max(0, self.rate_box.findText(
            str(settings.value('play_rate', self.rate_box.currentText())))))
        self._fill_recent()

    def _store(self):
        """When the program ends."""
        settings = self.memory.settings
        if settings is not None:
            settings.setValue('lens', self.lens_action.isChecked())
            settings.setValue('play_rate', self.rate_box.currentText())
            self._keep_arrangement()
            self.memory.store({'geometry': self.saveGeometry(), 'state': self.saveState()})

    def _fill_recent(self):
        files = self.memory.recent()
        self.recent_menu.clear()
        self.recent_menu.addActions([self._action(f, lambda f=f: self.open(f)) for f in files])
        self.recent_menu.setEnabled(bool(files))

    def _keep_arrangement(self):
        """Which views are open and where, and range and gamma, for results with this number of cameras, and the state of the
        panels: the next result that is opened looks the same."""
        if self.work is None:
            return
        self.memory.keep_tones([self.work.display.tone(i) for i in range(self.session.n_cams)])
        for name, state in self.work.panel_states().items():
            self.memory.keep(f'panel_{name}', state)
        views = [[dock.widget().i_cam if isinstance(dock.widget(), VideoView) else '3d', dock.objectName()]
                 for dock in self.views.docks]
        state = bytes(self.views.saveState().toBase64().data()).decode()
        self.memory.keep(f'docks_{self.session.n_cams}', {'views': views, 'state': state})

    def _open_views(self):
        """One view per camera and a 3d view, arranged as they were the last time, or in a grid."""
        n_cams = self.session.n_cams
        names, state = self.memory.kept(f'docks_{n_cams}', lambda kept: (
            {what: str(name) for what, name in kept['views']}, str(kept['state'])), ({}, ''))
        for i_cam in range(n_cams):
            self.add_video_view(i_cam, names.get(i_cam, f'view_{i_cam}'))
        self._add_3d_view(names.get('3d', 'view_3d'))
        if not self._arranged:  # the first time only: after that, they are as the user wants them
            self._arranged = True
            for areas, direction in ((('left', 'right'), QtCore.Qt.Horizontal), (('top', 'bottom'), QtCore.Qt.Vertical)):
                sizes = {self.docks[name]: panel.SIZE for name, panel in self._panel_classes.items()
                         if name in self.docks and panel.SIZE is not None and panel.AREA in areas}
                self.resizeDocks(list(sizes), list(sizes.values()), direction)
        QtWidgets.QApplication.processEvents()  # the area gets its size before the views are arranged in it
        if not names or not self.views.restoreState(QtCore.QByteArray.fromBase64(state.encode())):
            self.views.tile()
        elif len(names) < n_cams + 1:  # stored by a version that did not keep closed views
            for dock in self.views.docks:
                if dock.objectName() not in names.values():
                    dock.hide()

    def _add_view(self, widget, title, name):
        """A dock for a view, with an entry in the menu that shows and hides it (and goes when the dock is deleted)."""
        dock = self.views.add_view(widget, title, name)
        self._menus["&Views"].insertAction(self._after_views, dock.toggleViewAction())

    def add_video_view(self, i_cam, name=None):
        view = VideoView(self.work, i_cam)
        view.set_lens(self.lens_action.isChecked())
        self.reading.add(view)
        videos = self.session.videos
        self._add_view(view, f"Camera {i_cam + 1}  {videos[i_cam].name if i_cam < len(videos) else ''}", name)

    def _add_3d_view(self, name):
        problem = view3d.available()
        if problem is None:
            self.views_3d.append(view3d.View3D(self.work))
            self._add_view(self.views_3d[-1], "3d", name)
            return
        label = QtWidgets.QLabel(problem)
        label.setWordWrap(True)
        label.setAlignment(QtCore.Qt.AlignCenter)
        label.setMargin(20)
        self._add_view(label, "3d", name)

    # -----------------------------------------------------------------------------------------------------------------
    # Opening and closing
    def open_dialog(self):
        recent = self.memory.recent()
        folder = str(Path(recent[0]).parent) if recent else ""
        name, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open a tracking result", folder, FILE_FILTER)
        if name:
            self.open(name)

    def _load(self, file):
        """The session of a result. Asks for the folder of the calibration if it is not found, since nothing can be
        shown without it. None if the user gives up."""
        tried, moves = "", []
        while True:
            try:
                session = Session(file, moves + self.memory.moves)
                if moves:  # only what helped is remembered
                    self.memory.add_moves(moves)
                return session
            except locations.FilesMissing as e:
                folder = self._ask_folder(f"{tried}The calibration of this result is not found:\n\n{e.files[0]}\n\n"
                                          f"Do you want to choose the folder where it is on this computer, or one "
                                          f"further up?", e.files[0].name)
                if not folder:
                    return None
                moves = locations.search(e.files, folder)
                tried = f"Not found in {folder}, or it is not the same file as when the tracking ran.\n\n"

    def _ask_folder(self, text, title):
        """Asks whether to choose a folder, and for the folder. '' if the user does not want to."""
        if text:
            box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Question, "multitrackpy", text,
                                        QtWidgets.QMessageBox.Cancel, self)
            choose = box.addButton("Choose folder...", QtWidgets.QMessageBox.AcceptRole)
            box.setDefaultButton(choose)
            box.exec()
            if box.clickedButton() is not choose:
                return ''
        return QtWidgets.QFileDialog.getExistingDirectory(self, f"Folder of {title}, or one further up")

    def locate_dialog(self):
        if self.work is not None and self.session.missing:
            folder = self._ask_folder('', self.session.missing[0].name)
            if folder:
                self.locate(folder)

    def locate(self, folder):
        """Looks for the missing files in a folder and below, as far as their own folders are known, and opens the
        result again with those that were found. Returns whether there were any."""
        session = self.session
        moves = locations.search(session.missing, folder)
        try:
            n_found = len(session.missing) - len(Session(session.tracking_file, moves + self.memory.moves).missing)
        except Exception:
            logger.exception(f"Looking for files in {folder}")
            n_found = 0
        if n_found <= 0:
            self.work.show_notes(f"None of the missing files is in {folder}, or they are not the same files as when the "
                                 f"tracking ran (other size or content).")
            return False
        self.memory.add_moves(moves)
        fridx = self.work.fridx
        if self.open(session.tracking_file):
            self.work.set_frame(fridx)
            self.statusBar().showMessage(f"Found {n_found} files", 5000)
        else:
            self.work.show_notes("The files that were found are shown when the result is opened again.")
        return True

    def open(self, file):
        """Opens the result that `file` belongs to. Returns whether that worked."""
        if not self.may_close():
            return False
        try:
            session = self._load(file)
            if session is None:
                return False
        except Exception as e:
            if isinstance(e, OSError):  # not found or not readable: no error of the program
                logger.error(f"{file} could not be opened: {e}")
            else:
                logger.exception(f"Opening {file}")
            box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Critical, "multitrackpy",
                                        f"{file} could not be opened:\n\n{e}", QtWidgets.QMessageBox.Ok, self)
            box.setAttribute(QtCore.Qt.WA_DeleteOnClose)
            box.setModal(False)  # the window can be used and closed meanwhile
            box.show()
            return False
        self.close_session()
        self.work = work = Workspace(session, self)
        work.display.tones = self.memory.tones(session.n_cams)
        work.display.window = self.window_box.value() or None
        work.frameChanged.connect(self._on_frame)
        work.changed.connect(self._update_title)
        work.raiseWanted.connect(self._raise)
        work.locateWanted.connect(self.locate_dialog)
        work.message.connect(self.statusBar().showMessage)
        self.reading = Reading(work, self.player, self)
        work.make_panels(self._panel_classes, {
            name: self.memory.kept(f'panel_{name}', lambda state: state) for name in self._panel_classes})
        for name, dock in self.docks.items():
            dock.setWidget(work.panels.get(name))
        self._open_views()
        self.memory.add_recent(session.tracking_file)
        self._fill_recent()

        self.frame_box.set_session(session)
        tracked = np.asarray(session.result.fridx)[np.isfinite(session.result.t[:, 0])]
        work.set_frame(int(tracked[0]) if len(tracked) else session.frame_range()[0])
        self.statusBar().showMessage(session.result.summary())
        self.locate_action.setEnabled(bool(session.missing))
        work.show_notes()
        self._update_title()
        return True

    def close_session(self):
        if self.work is None:
            return
        self.player.stop()
        self._keep_arrangement()
        self.views.close_all()
        self.reading.close()
        self.work.close()
        self.work, self.reading, self.views_3d = None, None, []

    def may_close(self):
        """Asks what to do with changes that are not saved. Returns False if the user wants to stay."""
        if self.work is None or not self.session.modified:
            return True
        buttons = QtWidgets.QMessageBox.Save | QtWidgets.QMessageBox.Discard | QtWidgets.QMessageBox.Cancel
        answer = QtWidgets.QMessageBox.question(
            self, "multitrackpy", "There are changes that are not saved:\n" +
            ", ".join(sorted(self.session.modified)), buttons, QtWidgets.QMessageBox.Save)
        if answer == QtWidgets.QMessageBox.Save:
            return self.save()
        return answer == QtWidgets.QMessageBox.Discard

    def closeEvent(self, event):
        if not self.may_close():
            event.ignore()
            return
        self._store()
        self.close_session()
        super().closeEvent(event)

    # -----------------------------------------------------------------------------------------------------------------
    # Changes
    def save(self):
        """Writes what was marked and corrected. Returns whether that worked."""
        if self.work is None:
            return True
        if self.work.busy:
            self.statusBar().showMessage(f"Not saved: {self.work.busy}", 5000)
            return False
        try:
            written = self.session.save()
        except Exception as e:
            logger.exception("Saving")
            QtWidgets.QMessageBox.critical(self, "multitrackpy", f"Saving failed:\n\n{e}")
            return False
        done = [f"{what} {', '.join(f.name for f in files)}" for what, files in (
            ("Saved", written), ("Deleted", self.session.deleted)) if files]
        self.statusBar().showMessage(". ".join(done) or "Nothing to save", 8000)
        self.work.show_notes()
        self._update_title()
        return True

    def undo(self, redo=False):
        if self.work is None or self.work.busy:
            return
        name = self.session.redo() if redo else self.session.undo()
        if name is None:
            self.statusBar().showMessage(f"Nothing to {'redo' if redo else 'undo'}", 3000)
            return
        self.work.session_changed()
        self.work.select(name)

    def _update_title(self):
        self.setWindowTitle(f"{self.session.prefix.name}{' *' if self.session.modified else ''} - multitrackpy")

    # -----------------------------------------------------------------------------------------------------------------
    # Navigating and playing: the player says when to show which frame (player.py)
    def set_frame(self, fridx):
        if self.work is not None:
            self.work.set_frame(fridx)

    def _on_frame(self, fridx):
        with QtCore.QSignalBlocker(self.frame_box):
            self.frame_box.setValue(fridx)

    def step(self, step):
        self.player.stop()
        if self.work is not None:
            self.work.set_frame(self.work.fridx + step)

    def go_to_problem(self, direction):
        if self.work is None:
            return
        self.player.stop()
        frames, fridx = self.session.problem_frames(), self.work.fridx
        frames = frames[frames > fridx] if direction > 0 else frames[frames < fridx]
        if len(frames):
            self.work.set_frame(int(frames[0] if direction > 0 else frames[-1]))
        else:
            self.statusBar().showMessage("No further frame to check in this direction", 4000)

    def toggle_playing(self):
        if self.player.playing:
            self.player.stop()
        elif self.work is not None:
            self.player.start(self.work.fridx, self.session.frame_range()[1])

    def _show_playing(self, fridx):
        self.work.playing = True
        try:
            self.work.set_frame(fridx)
        finally:
            self.work.playing = False
        speed = self.player.images_per_second()
        self.rate_label.setText('' if speed is None else f" {speed:.0f} images/s")
        paint_at_once([view.graphics for view in self.video_views] + self.work.plots(), self)

    def _show_play_action(self, playing):
        """The button shows what a click does, by its symbol."""
        symbol = QtWidgets.QStyle.SP_MediaStop if playing else QtWidgets.QStyle.SP_MediaPlay
        self.play_action.setIcon(self.style().standardIcon(symbol))
        self.play_action.setText("&Stop" if playing else "&Play")
        self.play_action.setToolTip("Stop (space bar)" if playing else "Play from the current frame (space bar)")

    def _on_playing(self, on):
        self._show_play_action(on)
        if not on:
            self.rate_label.setText('')
            self.work.catch_up()
