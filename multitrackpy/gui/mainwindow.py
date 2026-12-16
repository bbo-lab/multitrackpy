"""Main window: one dock per video and 3d view in the middle, scene list, frame information, timeline around them."""
import json
import logging
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from multitrackpy.gui import locations, view3d
from multitrackpy.gui.average import frames_to_average
from multitrackpy.gui.correcting import CorrectionPanel
from multitrackpy.gui.display import Display
from multitrackpy.gui.docks import Dock, OneUpdate, ViewRegion, fix_size
from multitrackpy.gui.marking import MarkingPanel
from multitrackpy.gui.player import Player
from multitrackpy.gui.scenelist import SceneList
from multitrackpy.gui.session import CORRECTED, RETRACKED, Session
from multitrackpy.gui.timeline import Timeline
from multitrackpy.gui.tone import Tone
from multitrackpy.gui.video import FrameSource
from multitrackpy.gui.videoview import VideoView
from multitrackpy.naming import CAMERA_SYSTEM, WORLD

logger = logging.getLogger(__name__)
FILE_FILTER = "multitrackpy results (*_transformation_*.yml *_object_*.yml);;All files (*)"


MAX_RECENT = 8
MAX_MOVES = 30
PLAY_RATES = (1, 5, 10, 25, 50, 100, 200, 500, 1000, None)  # frames per second, None: every frame


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, settings=None):
        """settings: QtCore.QSettings that remembers the last results, range and gamma, and (if chosen in the menu
        "Views") the arrangement of the window on this computer. None: nothing is remembered."""
        super().__init__()
        self.settings = settings
        self.setWindowTitle("multitrackpy")
        self.resize(1500, 950)
        self.session, self.display, self.source = None, None, None
        self.fridx = 0
        self.video_views, self.views_3d = [], []

        self.averages = {}  # camera -> {'n': frames, 'what': text, 'shown': arguments of VideoView.set_average}
        self.views = ViewRegion()
        self.setCentralWidget(self.views)
        self.scene_dock = self._dock("Scene", QtCore.Qt.LeftDockWidgetArea)
        self.marking_dock = self._dock("Marking", QtCore.Qt.LeftDockWidgetArea)
        self.correction_dock = self._dock("Correction", QtCore.Qt.LeftDockWidgetArea)
        self.tabifyDockWidget(self.marking_dock, self.correction_dock)
        self.marking_dock.raise_()
        self.marking, self.correcting = None, None
        self.frame_dock = self._dock("Frame", QtCore.Qt.RightDockWidgetArea)
        self.timeline_dock = self._dock("Timeline", QtCore.Qt.BottomDockWidgetArea)
        self.frame_text = QtWidgets.QLabel("No result is open")
        self.frame_text.setAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft)
        self.frame_text.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.frame_text.setMargin(8)
        self.frame_text.setWordWrap(True)  # else a long line makes the dock wide, for good
        self.notes = QtWidgets.QLabel('')
        self.notes.setWordWrap(True)
        self.notes.setMargin(8)
        self.notes.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.notes.setStyleSheet("background: #5c4a1a; color: #ffe9a8;")
        self.notes.hide()
        panel = QtWidgets.QWidget()
        panel_layout = QtWidgets.QVBoxLayout(panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QtWidgets.QScrollArea()  # its text changes with every frame: that must not arrange the window anew
        scroll.setWidget(self.frame_text)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        panel_layout.addWidget(scroll, 1)
        panel_layout.addWidget(self.notes)
        self.locate_button = QtWidgets.QPushButton("Locate missing files...")
        self.locate_button.setToolTip("Choose the folder where they are on this computer, or one further up. It is "
                                      "remembered, also for other recordings that were moved in the same way")
        self.locate_button.clicked.connect(lambda: self.locate_dialog())
        self.locate_button.hide()
        panel_layout.addWidget(self.locate_button)
        self.frame_dock.setWidget(panel)

        self.frame_box = QtWidgets.QSpinBox()
        self.frame_box.setKeyboardTracking(False)
        self.frame_box.setMinimumWidth(110)
        self.frame_box.setToolTip("Frame index (0-based)")
        self.frame_box.valueChanged.connect(self.set_frame)
        self.window_box = QtWidgets.QSpinBox()
        self.window_box.setRange(0, 10 ** 7)
        self.window_box.setSpecialValueText("all")
        self.window_box.setSingleStep(100)
        self.window_box.setKeyboardTracking(False)
        self.window_box.setToolTip("Trajectories: frames shown before and after the current frame (all: the whole "
                                   "recording)")
        self.window_box.valueChanged.connect(lambda v: self.display and self.display.set_window(v or None))
        self.player = Player(self)
        self.player.load.connect(self._load_frame)
        self.player.show.connect(self._show_playing)
        self.player.playingChanged.connect(self._on_playing)
        self._awaited = {}  # frame index -> {camera: frame of its video}, what is being read for the player
        self._showing = False  # whether the player changes the frame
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
        self._make_actions()
        self.statusBar().showMessage("Open a result: File > Open")
        self._docks_arranged = False
        self._arrangement = {}  # of the views and the timeline, for the next result that is opened: key -> JSON
        self.moves = self._stored_moves()  # where files are that are not at their recorded place (gui/locations.py)
        if settings is not None:
            if settings.value('remember_arrangement', False, type=bool):
                self.remember_action.setChecked(True)
                if isinstance(settings.value('geometry'), QtCore.QByteArray):
                    self.restoreGeometry(settings.value('geometry'))
                if isinstance(settings.value('state'), QtCore.QByteArray):
                    self._docks_arranged = self.restoreState(settings.value('state'))
                self._arrangement = {key: settings.value(key) for key in self._arrangement_keys()}
            self.remember_action.toggled.connect(lambda on: self.settings is not None and
                                                 self.settings.setValue('remember_arrangement', on))
            self.lens_action.setChecked(settings.value('lens', False, type=bool))
            self.rate_box.setCurrentIndex(max(0, self.rate_box.findText(
                str(settings.value('play_rate', self.rate_box.currentText())))))
            self._fill_recent()

    # -----------------------------------------------------------------------------------------------------------------
    # What is remembered on this computer (never in the files of a result)
    def _recent(self):
        try:
            return [str(f) for f in json.loads(self.settings.value('recent', '[]'))]
        except (TypeError, ValueError):
            return []

    def _stored_moves(self):
        if self.settings is None:
            return []
        try:
            return [(str(old), str(new)) for old, new in json.loads(self.settings.value('moves', '[]'))]
        except (TypeError, ValueError):
            return []

    def _add_moves(self, moves):
        self.moves = (moves + [m for m in self.moves if m not in moves])[:MAX_MOVES]
        if self.settings is not None:
            self.settings.setValue('moves', json.dumps(self.moves))

    def _fill_recent(self, file=None):
        """The menu with the last results. file: one that was opened now."""
        files = self._recent()
        if file is not None:
            files = ([str(file)] + [f for f in files if f != str(file)])[:MAX_RECENT]
            self.settings.setValue('recent', json.dumps(files))
        self.recent_menu.clear()
        for f in files:
            self.recent_menu.addAction(self._action(f, lambda f=f: self.open(f)))
        self.recent_menu.setEnabled(bool(files))

    def _stored_tones(self, n_cams):
        """Range and gamma per camera, as they were the last time with this number of cameras."""
        if self.settings is None:
            return {}
        try:
            return {i: Tone(low, high, gamma) for i, (low, high, gamma) in
                    enumerate(json.loads(self.settings.value(f'ranges_{n_cams}', '[]'))[:n_cams])}
        except (TypeError, ValueError):
            return {}

    def _save_tones(self):
        if self.settings is not None and self.session is not None:
            tones = [self.display.tone(i) for i in range(self.session.n_cams)]
            self.settings.setValue(f'ranges_{self.session.n_cams}', json.dumps([[t.low, t.high, t.gamma] for t in tones]))

    def _stored_timeline(self):
        """What the timeline plots, None: the default."""
        try:
            return [str(name) for name in json.loads(self._arrangement['timeline'])]
        except (KeyError, TypeError, ValueError):
            return None

    def _arrangement_keys(self):
        """The settings with the arrangement of the views (per number of cameras) and the timeline."""
        return [key for key in self.settings.allKeys() if key == 'timeline' or key.startswith('docks_')]

    def _keep_arrangement(self):
        """Which views are open and where, for results with this number of cameras, and what the timeline plots: the
        next result that is opened looks the same."""
        if self.session is None:
            return
        self._arrangement['timeline'] = json.dumps(self.timeline.shown())
        views = [[dock.widget().i_cam if isinstance(dock.widget(), VideoView) else '3d', dock.objectName()]
                 for dock in self.views.docks]
        state = bytes(self.views.saveState().toBase64().data()).decode()
        self._arrangement[f'docks_{self.session.n_cams}'] = json.dumps({'views': views, 'state': state})

    def _save_arrangement(self):
        """When the program ends: remembers the arrangement for the next time, or forgets it, as chosen."""
        for key in ['geometry', 'state'] + self._arrangement_keys():
            self.settings.remove(key)
        if self.remember_action.isChecked():
            self.settings.setValue('geometry', self.saveGeometry())
            self.settings.setValue('state', self.saveState())
            self._keep_arrangement()
            for key, value in self._arrangement.items():
                self.settings.setValue(key, value)

    def _open_views(self):
        """One view per camera and a 3d view, as they are arranged in self._arrangement, or in a grid."""
        n_cams, names, state = self.session.n_cams, {}, ''
        try:
            stored = json.loads(self._arrangement.get(f'docks_{n_cams}', '{}'))
            names, state = {what: str(name) for what, name in stored['views']}, str(stored['state'])
        except (TypeError, ValueError, KeyError):
            names = {}  # nothing stored, or by another version
        for what in (*range(n_cams), '3d'):
            name = names.get(what, f'view_{what}')
            self.add_3d_view(name) if what == '3d' else self.add_video_view(what, name)
        if not self._docks_arranged:  # the first time only: after that, they are as the user wants them
            self._docks_arranged = True
            self.resizeDocks([self.timeline_dock], [190], QtCore.Qt.Vertical)
            self.resizeDocks([self.scene_dock, self.frame_dock], [260, 220], QtCore.Qt.Horizontal)
        QtWidgets.QApplication.processEvents()  # the area gets its size before the views are arranged in it
        if not names or not self.views.restoreState(QtCore.QByteArray.fromBase64(state.encode())):
            self.views.tile()
        elif len(names) < n_cams + 1:  # stored by a version that did not keep closed views
            for dock in self.views.docks:
                if dock.objectName() not in names.values():
                    dock.hide()

    def _dock(self, title, area):
        dock = Dock(title, self)
        dock.setObjectName(title)
        dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable | QtWidgets.QDockWidget.DockWidgetFloatable)
        self.addDockWidget(area, dock)
        return dock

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

    def _make_actions(self):
        file_menu = self.menuBar().addMenu("&File")
        file_menu.addAction(self._action("&Open result...", self.open_dialog, QtGui.QKeySequence.Open))
        self.recent_menu = file_menu.addMenu("Open &recent")
        self.recent_menu.setEnabled(False)
        self.locate_action = self._action("&Locate missing files...", self.locate_dialog)
        self.locate_action.setEnabled(False)
        file_menu.addAction(self.locate_action)
        self.save_action = self._action("&Save", self.save, QtGui.QKeySequence.Save,
                                        "Write what was changed: marked objects and the transformations made from "
                                        "them, corrections and corrected poses")
        file_menu.addAction(self.save_action)
        file_menu.addSeparator()
        file_menu.addAction(self._action("&Quit", self.close, QtGui.QKeySequence.Quit))

        mark = self.menuBar().addMenu("&Mark")
        mark.addAction(self._action("&New object...", lambda: self.marking and self.marking.new_object()))
        mark.addAction(self._action("&Import object...", lambda: self.marking and self.marking.import_dialog()))
        mark.addAction(self._action("&Remove object", lambda: self.marking and self.marking.remove_object()))
        mark.addAction(self._action("&Marking tool on / off", lambda: self.marking and self.marking.mark.toggle(), "M"))
        mark.addAction(self._action("Next point or LED", lambda: self.select_next(1), "."))
        mark.addAction(self._action("Previous point or LED", lambda: self.select_next(-1), ","))
        mark.addSeparator()
        self.undo_action = self._action("&Undo", self.undo, QtGui.QKeySequence.Undo)
        mark.addAction(self.undo_action)
        mark.addAction(self._action("Re&do", lambda: self.undo(redo=True), ["Ctrl+Shift+Z", "Ctrl+Y"]))

        correct = self.menuBar().addMenu("&Correct")
        correct.addAction(self._action("Mark &LEDs on / off", lambda: self.correcting and self.correcting.mark.toggle(),
                                       "L"))
        leds = correct.addMenu("Select LED")
        for k in range(9):
            leds.addAction(self._action(f"LED in row {k + 1}",
                                        lambda k=k: self.correcting and self.correcting.select_led(k), str(k + 1)))
        correct.addSeparator()
        for text, name, tip in (("&Use selected candidate", 'use', "The selected candidate is the pose of this frame"),
                                ("&No pose", 'reject', "Reject the pose of this frame"),
                                ("&Remove correction", 'remove', "Take the correction of this frame back"),
                                ("&Track around", 'around', "Follow the pose of this frame into those around it")):
            correct.addAction(self._action(
                text, lambda name=name: self.correcting and getattr(self.correcting, name).click(), tip=tip))

        self.views_menu = self.menuBar().addMenu("&Views")
        self._after_views = self.views_menu.addSeparator()  # before it: an entry per view, see _add_view
        self.views_menu.addAction(self._action("&Tile docked views", lambda: self.views.tile(), tip="The views inside the window in "
                                               "a grid; those that were taken out stay where they are"))
        self.views_menu.addAction(self._action("&Redock and tile all views", lambda: self.views.tile(redock=True),
                                               tip="All views in a grid, also those that were taken out of the window"))
        self.lens_action = QtGui.QAction("&Lens in the videos", self, checkable=True, shortcut="Z")
        self.lens_action.setStatusTip("Show the image around the cursor enlarged (always shown while a click is dragged)")
        self.lens_action.toggled.connect(lambda on: [view.set_lens(on) for view in self.video_views])
        self.views_menu.addAction(self.lens_action)
        self.views_menu.addSeparator()
        for dock in (self.scene_dock, self.marking_dock, self.correction_dock, self.frame_dock, self.timeline_dock):
            self.views_menu.addAction(dock.toggleViewAction())
        self.views_menu.addSeparator()
        self.remember_action = QtGui.QAction("Re&member window arrangement", self, checkable=True)
        self.remember_action.setStatusTip("Start the next time with the window, docks, views and timeline plots as they "
                                          "are when the program is closed, instead of the standard arrangement")
        self.views_menu.addAction(self.remember_action)

        go = self.menuBar().addMenu("&Go")
        steps = [("Next frame", 1, "Right"), ("Previous frame", -1, "Left"), ("10 frames forward", 10, "Shift+Right"),
                 ("10 frames back", -10, "Shift+Left"), ("100 frames forward", 100, "Ctrl+Right"),
                 ("100 frames back", -100, "Ctrl+Left")]
        self.play_action = self._action("&Play", self.toggle_playing, "Space")
        self._show_play_action(False)
        go.addAction(self.play_action)
        go.addSeparator()
        for text, step, key in steps:
            go.addAction(self._action(text, lambda step=step: self.step(step), key))
        go.addSeparator()
        self.next_problem = self._action("Next frame to check", lambda: self.go_to_problem(1), "N",
                                         "Next frame that is failed, undecided, or flagged as jump")
        self.previous_problem = self._action("Previous frame to check", lambda: self.go_to_problem(-1), "P",
                                             "Previous frame that is failed, undecided, or flagged as jump")
        go.addAction(self.next_problem)
        go.addAction(self.previous_problem)

        bar = self.addToolBar("Frame")
        bar.setObjectName("Frame")
        bar.setMovable(False)
        bar.addWidget(QtWidgets.QLabel(" Frame "))
        bar.addWidget(self.frame_box)
        bar.addAction(self.play_action)
        bar.addWidget(self.rate_box)
        bar.addWidget(self.rate_label)
        bar.addSeparator()
        bar.addAction(self.previous_problem)
        bar.addAction(self.next_problem)
        bar.addSeparator()
        bar.addWidget(QtWidgets.QLabel(" Trajectories ± "))
        bar.addWidget(self.window_box)

    # -----------------------------------------------------------------------------------------------------------------
    def open_dialog(self):
        recent = self._recent() if self.settings is not None else []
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
                session = Session(file, moves + self.moves)
                if moves:  # only what helped is remembered
                    self._add_moves(moves)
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
        if self.session is None or not self.session.missing:
            return
        folder = self._ask_folder('', self.session.missing[0].name)
        if folder:
            self.locate(folder)

    def locate(self, folder):
        """Looks for the missing files in a folder and below, as far as their own folders are known, and opens the
        result again with those that were found. Returns whether there were any."""
        session = self.session
        moves = locations.search(session.missing, folder)
        try:
            n_found = len(session.missing) - len(Session(session.tracking_file, moves + self.moves).missing)
        except Exception:
            logger.exception(f"Looking for files in {folder}")
            n_found = 0
        if n_found <= 0:
            self._show_notes(f"None of the missing files is in {folder}, or they are not the same files as when the "
                             f"tracking ran (other size or content).")
            return False
        self._add_moves(moves)
        fridx = self.fridx
        if self.open(session.tracking_file):
            self.set_frame(fridx)
            self.statusBar().showMessage(f"Found {n_found} files", 5000)
        else:
            self._show_notes("The files that were found are shown when the result is opened again.")
        return True

    def _show_notes(self, *more):
        """What was not found: shown, but nothing to click away."""
        notes = self.session.notes + list(more)
        self.notes.setText("\n\n".join(notes))
        self.notes.setVisible(bool(notes))
        self.locate_button.setVisible(bool(self.session.missing))
        self.locate_action.setEnabled(bool(self.session.missing))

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
        self.session = session
        self.display = Display(session.scene, self)
        self.display.tones = self._stored_tones(session.n_cams)
        self.source = FrameSource([v if found else None for v, found in zip(session.videos, session.video_found)]
                                  + [None] * (session.n_cams - len(session.videos)), parent=self)
        self.source.frameReady.connect(self._on_frame)
        self.source.averageReady.connect(self._on_average)
        self.setWindowTitle(f"{session.prefix.name} - multitrackpy")

        self.scene_list = SceneList(session, self.display)
        self.scene_dock.setWidget(self.scene_list)
        self.timeline = Timeline(session, self._stored_timeline())
        self.timeline.frameChosen.connect(self.set_frame)
        self.timeline_dock.setWidget(self.timeline)
        self.marking = MarkingPanel(session, self.display)
        self.marking.changed.connect(self._on_marked)
        self.marking.retracked.connect(self._on_retracked)
        self.marking.selectionChanged.connect(self._on_marking_selection)
        self.marking_dock.setWidget(self.marking)
        self.correcting = CorrectionPanel(session)
        self.marking.poses_busy = self.correcting.busy
        self.correcting.changed.connect(self._on_corrected)
        self.correcting.selectionChanged.connect(self._on_marking_selection)
        self.correction_dock.setWidget(self.correcting)
        # One tool at a time
        self.marking.mark.toggled.connect(lambda on: on and self.correcting.mark.setChecked(False))
        self.correcting.mark.toggled.connect(lambda on: on and self.marking.mark.setChecked(False))
        self.correcting.mark.toggled.connect(lambda on: on and self.correction_dock.raise_())
        self._open_views()
        self.timeline.set_base(self.views_3d[0].base.currentText() if self.views_3d else
                               WORLD if WORLD in session.scene.systems() else CAMERA_SYSTEM)
        if self.settings is not None:
            self._fill_recent(session.tracking_file)

        first, last = session.frame_range()
        self.frame_box.blockSignals(True)
        self.frame_box.setRange(first, last)
        self.frame_box.blockSignals(False)
        tracked = np.asarray(session.result.fridx)[np.isfinite(session.result.t[:, 0])]
        self.fridx = -1
        self.set_frame(int(tracked[0]) if len(tracked) else first)
        self.statusBar().showMessage(session.result.summary())
        self._show_notes()
        return True

    def close_session(self):
        self.player.stop()
        if self.correcting is not None:
            self.correcting.stop()
        self._keep_arrangement()
        self._save_tones()
        self.views.close_all()
        self.video_views, self.views_3d, self.averages = [], [], {}
        if self.source is not None:
            self.source.close()
        self.session, self.display, self.source, self.marking, self.correcting = None, None, None, None, None

    def may_close(self):
        """Asks what to do with changes that are not saved. Returns False if the user wants to stay."""
        if self.session is None or not self.session.modified:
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
        if self.settings is not None:
            self._save_arrangement()
            self.settings.setValue('lens', self.lens_action.isChecked())
            self.settings.setValue('play_rate', self.rate_box.currentText())
        self.close_session()
        super().closeEvent(event)

    # -----------------------------------------------------------------------------------------------------------------
    def save(self):
        """Writes what was marked and corrected. Returns whether that worked."""
        if self.session is None:
            return True
        if self.correcting.busy():
            self.statusBar().showMessage("Not saved: tracking around a correction is still running", 5000)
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
        self._show_notes()
        self._update_title()
        return True

    def undo(self, redo=False):
        if self.session is None or self.correcting.busy():
            return
        name = self.session.redo() if redo else self.session.undo()
        if name is None:
            self.statusBar().showMessage(f"Nothing to {'redo' if redo else 'undo'}", 3000)
            return
        if name in (CORRECTED, RETRACKED):
            self._on_retracked()
            return
        self.marking.refresh(select_object=name if name in self.session.objects else None)
        self._on_marked()

    def _on_retracked(self):
        """Poses changed, and not through the correction panel."""
        self.correcting.refresh()
        self._on_corrected()

    def _on_corrected(self):
        """Poses changed."""
        self.timeline.refresh()
        self.frame_text.setText('\n'.join(self.session.frame_text(self.fridx)))
        self.marking.refresh()  # objects on the head are solved with the poses
        self._on_marked()

    def select_next(self, step):
        """The next point or LED, whichever is marked at the moment."""
        if self.session is None:
            return
        if self.correcting.active():
            self.correcting.select_next(step)
        else:
            self.marking.select_next_point(step)

    def _on_marked(self):
        """Objects, points or clicks changed."""
        if [key[1] for key in self.scene_list._rows if key[0] == 'object'] != list(self.session.scene.objects):
            self.scene_list.rebuild()
        self.display.scene_changed()  # all views draw again
        self.timeline.update_angles()
        self._update_title()

    def _on_marking_selection(self):
        for view in self.video_views:
            view.update_marking()

    def _on_video_click(self, i_cam, x, y, event):
        tool = next((panel for panel in (self.marking, self.correcting) if panel is not None and panel.active()), None)
        if tool is None:
            return
        if event.button() in (QtCore.Qt.LeftButton, QtCore.Qt.RightButton):
            tool.click(self.fridx, i_cam, x, y, remove=event.button() == QtCore.Qt.RightButton,
                       tolerance=12 * self.sender().pixel_size())
        event.accept()

    def _update_title(self):
        changed = " *" if self.session is not None and self.session.modified else ""
        self.setWindowTitle(f"{self.session.prefix.name}{changed} - multitrackpy")

    def _on_view_closed(self, view):
        for views in (self.video_views, self.views_3d):
            if view in views:
                views.remove(view)

    def _on_view_appeared(self, view):
        """A view can be seen (again): shows the current frame."""
        if self.session is None or self.fridx < 0:
            return
        if view in self.views_3d:
            view.set_frame(self.fridx)
        elif view in self.video_views:
            view.set_frame(self.fridx)
            if view.i_cam not in self.averages:
                self.source.request(view.i_cam, view.frame)
                self.player.moved(self.fridx)  # this request may have replaced the one that the player waits for

    def _cameras_to_read(self):
        """The cameras that frames are needed of: those with a view on the screen that shows single frames."""
        return sorted({view.i_cam for view in self.video_views if view.can_be_seen()} - set(self.averages))

    # Averages of many frames (gui/average.py): shown in all views of the camera in place of its frames
    def start_average(self, i_cam, n, around=False, every=False):
        for i in sorted({view.i_cam for view in self.video_views}) if every else [i_cam]:
            frames = frames_to_average(self.session, i, n, self.fridx if around else None)
            if not self.source.average(i, frames):
                self.statusBar().showMessage(f"Camera {i + 1}: no frames to average", 5000)
                continue
            what = f"around frame {self.fridx}" if around else "of the recording"
            self.averages[i] = {'n': len(frames), 'what': what, 'shown': None}
            self._show_average(i, f"averaging {len(frames)} frames {what} ...")
        if self.player.playing:
            self.player.moved(self.fridx)

    def end_average(self, i_cam, every=False):
        for i in list(self.averages) if every else [i_cam]:
            if self.averages.pop(i, None) is None:
                continue
            self.source.end_average(i)
            for view in self.video_views:
                if view.i_cam == i:
                    view.set_average(None)
                    self._on_view_appeared(view)

    def _on_average(self, i_cam, n, image, eight_bit):
        average = self.averages.get(i_cam)
        if average is None:
            return
        if image is None:
            text = "average: no frame could be read"
        elif n < average['n']:
            text = f"average of {n} of {average['n']} frames {average['what']} ..."
        else:
            text = f"average of {n} frames {average['what']}"
        self._show_average(i_cam, text, image, eight_bit)

    def _show_average(self, i_cam, *shown):
        self.averages[i_cam]['shown'] = shown
        for view in self.video_views:
            if view.i_cam == i_cam:
                view.set_average(*shown)

    def _add_view(self, widget, title, name):
        """A dock for a view, with an entry in the menu that shows and hides it (and goes when the dock is deleted)."""
        dock = self.views.add_view(widget, title, name)
        self.views_menu.insertAction(self._after_views, dock.toggleViewAction())

    def add_video_view(self, i_cam, name=None):
        if self.session is None:
            return
        view = VideoView(self.session, self.display, i_cam)
        view.hovered.connect(self.statusBar().showMessage)
        view.clicked.connect(self._on_video_click)
        view.set_marking(self.marking, self.correcting)
        view.set_lens(self.lens_action.isChecked())
        view.closed.connect(self._on_view_closed)
        view.appeared.connect(self._on_view_appeared)
        view.average.wanted.connect(lambda n, around, every: self.start_average(i_cam, n, around, every))
        view.average.ended.connect(lambda every: self.end_average(i_cam, every))
        self.video_views.append(view)
        video = self.session.videos[i_cam].name if i_cam < len(self.session.videos) else ''
        self._add_view(view, f"Camera {i_cam + 1}  {video}", name)
        if i_cam in self.averages:
            view.set_average(*self.averages[i_cam]['shown'])
        self._on_view_appeared(view)

    def add_3d_view(self, name=None):
        if self.session is None:
            return
        problem = view3d.available()
        if problem is not None:
            label = QtWidgets.QLabel(problem)
            label.setWordWrap(True)
            label.setAlignment(QtCore.Qt.AlignCenter)
            label.setMargin(20)
            self._add_view(label, "3d", name)
            return
        view = view3d.View3D(self.session, self.display)
        view.closed.connect(self._on_view_closed)
        view.appeared.connect(self._on_view_appeared)
        view.framePicked.connect(self.set_frame)
        view.pointPicked.connect(self._on_point_picked)
        view.baseChanged.connect(self.timeline.set_base)
        self.views_3d.append(view)
        self._add_view(view, "3d", name)
        if self.fridx >= 0:
            view.set_frame(self.fridx)

    def _on_point_picked(self, name, point):
        """Selects a point that was clicked in a 3d view in the dock it belongs to."""
        if name in self.session.objects:
            self.marking.select(name, point)
            self.marking_dock.raise_()
        elif point in self.session.result.model.led_names:
            self.correcting.select_led(list(self.session.result.model.led_names).index(point))
            self.correction_dock.raise_()
        self.statusBar().showMessage(f"{name}: {point}", 5000)

    # -----------------------------------------------------------------------------------------------------------------
    def set_frame(self, fridx):
        if self.session is None:
            return
        first, last = self.session.frame_range()
        fridx = int(np.clip(fridx, first, last))
        if fridx == self.fridx:
            return
        self.fridx = fridx
        self.frame_box.blockSignals(True)
        self.frame_box.setValue(fridx)
        self.frame_box.blockSignals(False)
        self.timeline.set_frame(fridx)
        self.frame_text.setText('\n'.join(self.session.frame_text(fridx)))
        # While playing only if it can be seen (behind another tab, it counts as visible), else when playing ends
        if not self._showing or not self.correcting.visibleRegion().isEmpty():
            self.correcting.set_frame(fridx)
        for view in self.video_views:
            if not self.views.is_hidden(view):  # else when it is shown again
                view.set_frame(fridx)
        for i_cam in self._cameras_to_read():
            self.source.request(i_cam, self.session.camera_frame(fridx, i_cam), ahead=self._showing)
        for view in self.views_3d:
            if not self.views.is_hidden(view):
                view.set_frame(fridx)
        if not self._showing:
            self.player.moved(fridx)

    def _on_frame(self, i_cam, frame, image):
        for view in self.video_views:
            if view.i_cam == i_cam:
                view.set_image(frame, image)
        for fridx, cameras in list(self._awaited.items()):
            if cameras.get(i_cam) == frame:
                del cameras[i_cam]
                if not cameras and self._awaited.pop(fridx, None) is not None:
                    self.player.loaded(fridx)

    # -----------------------------------------------------------------------------------------------------------------
    # Playing: the player says what to read and what to show (player.py)
    def toggle_playing(self):
        if self.player.playing:
            self.player.stop()
        elif self.session is not None:
            self.player.start(self.fridx, self.session.frame_range()[1])

    def step(self, step):
        self.player.stop()
        self.set_frame(self.fridx + step)

    def _load_frame(self, fridx):
        """Reads the images of a frame that is not shown yet; they wait in the cache of the source."""
        wanted = {i_cam: self.session.camera_frame(fridx, i_cam) for i_cam in self._cameras_to_read()}
        self._awaited = {f: cameras for f, cameras in self._awaited.items() if f in self.player.planned}
        if not wanted:
            self.player.loaded(fridx)
            return
        self._awaited[fridx] = dict(wanted)
        for i_cam, frame in wanted.items():
            self.source.request(i_cam, frame, ahead=len(self.player.planned) > 1)  # the first one: drops what is waiting

    def _show_playing(self, fridx):
        self._showing = True
        try:
            self.set_frame(fridx)
        finally:
            self._showing = False
        speed = self.player.images_per_second()
        self.rate_label.setText('' if speed is None else f" {speed:.0f} images/s")
        self._settle()

    def _settle(self):
        """Has everything that a new frame changes painted at once. On its own, Qt sends the whole window to the screen
        after each video and each plot, 9 times per frame, and on some desktops each time waits for the screen."""
        app = QtCore.QCoreApplication
        views = [view.graphics for view in self.video_views]
        views += [self.timeline.strip_plot, *self.timeline.plots.values()]
        with OneUpdate({view.window() for view in views} | {self}):
            for view in views:
                app.sendPostedEvents(view.scene(), QtCore.QEvent.MetaCall.value)
            app.sendPostedEvents(None, QtCore.QEvent.LayoutRequest.value)

    def _show_play_action(self, playing):
        """The button shows what a click does, by its symbol."""
        symbol = QtWidgets.QStyle.SP_MediaStop if playing else QtWidgets.QStyle.SP_MediaPlay
        self.play_action.setIcon(self.style().standardIcon(symbol))
        self.play_action.setText("&Stop" if playing else "&Play")
        self.play_action.setToolTip("Stop (space bar)" if playing else "Play from the current frame (space bar)")

    def _on_playing(self, on):
        self._show_play_action(on)
        self._awaited = {}
        if not on:
            self.rate_label.setText('')
            if self.correcting is not None and self.correcting.fridx != self.fridx:
                self.correcting.set_frame(self.fridx)

    def go_to_problem(self, direction):
        if self.session is None:
            return
        self.player.stop()
        frames = self.session.problem_frames()
        frames = frames[frames > self.fridx] if direction > 0 else frames[frames < self.fridx]
        if len(frames):
            self.set_frame(int(frames[0] if direction > 0 else frames[-1]))
        else:
            self.statusBar().showMessage("No further frame to check in this direction", 4000)
