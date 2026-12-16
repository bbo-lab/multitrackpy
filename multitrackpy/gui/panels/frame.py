"""The pose of the current frame in words, and notes about what was not found."""
from PySide6 import QtCore, QtWidgets

from multitrackpy.gui.panels import Panel

ORDER = 40


class FramePanel(Panel):
    TITLE, AREA, SIZE = "Frame", 'right', 220

    def __init__(self, work):
        super().__init__(work)
        self.text = QtWidgets.QLabel()
        self.text.setAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft)
        self.notes = QtWidgets.QLabel()
        self.notes.setStyleSheet("background: #5c4a1a; color: #ffe9a8;")
        for label in (self.text, self.notes):
            label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            label.setMargin(8)
            label.setWordWrap(True)  # else a long line makes the dock wide, for good
        scroll = QtWidgets.QScrollArea()  # its text changes with every frame: that must not arrange the window anew
        scroll.setWidget(self.text)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.locate = QtWidgets.QPushButton("Locate missing files...")
        self.locate.setToolTip("Choose the folder where they are on this computer, or one further up. It is remembered, "
                               "also for other recordings that were moved in the same way")
        self.locate.clicked.connect(lambda: work.locateWanted.emit())
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scroll, 1)
        layout.addWidget(self.notes)
        layout.addWidget(self.locate)
        self.set_notes([])

    def refresh(self):
        self.text.setText('\n'.join(self.session.frame_text(self.work.fridx)))

    def set_notes(self, texts):
        self.notes.setText("\n\n".join(texts))
        self.notes.setVisible(bool(texts))
        self.locate.setVisible(bool(self.session.missing))
