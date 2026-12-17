"""Small helpers for widgets that are used in several places."""
from PySide6 import QtGui, QtWidgets


class TimeBox(QtWidgets.QSpinBox):
    """Field for the current frame: its value is the frame index, but it shows and takes the time. A time that is typed
    becomes the closest one that there is."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.session = None  # session.Session that knows the times
        self.setKeyboardTracking(False)

    def set_session(self, session):
        """Emits nothing."""
        self.blockSignals(True)
        self.session = session
        self.setRange(*session.frame_range())
        self.blockSignals(False)

    def textFromValue(self, fridx):
        return str(fridx) if self.session is None else self.session.time_text(fridx)

    def valueFromText(self, text):
        try:
            time = float(text)
        except ValueError:
            return self.value()
        return int(time) if self.session is None else self.session.fridx_at(time)

    def validate(self, text, pos):
        try:
            float(text)
            state = QtGui.QValidator.Acceptable
        except ValueError:  # maybe not complete yet
            state = QtGui.QValidator.Intermediate if set(text) <= set('0123456789+-.e?') else QtGui.QValidator.Invalid
        return state, text, pos


def fix_size(label, longest):
    """Gives a label the size that the text `longest` needs. For labels that change with every frame: without it, all
    that surrounds them is arranged and painted again each time."""
    text = label.text()
    label.setText(longest)
    label.setFixedSize(label.sizeHint())
    label.setText(text)


def tool_bar(*widgets):
    """A row of controls for a view. What does not fit is behind an arrow at its end, so that views can be narrow."""
    bar = QtWidgets.QToolBar()
    bar.setMovable(False)
    for widget in widgets:
        bar.addWidget(widget)
    return bar


def set_popup(button, panel):
    """A click on the button (QToolButton) opens `panel` below it, which stays open while its controls are used."""
    menu, action = QtWidgets.QMenu(button), QtWidgets.QWidgetAction(button)
    action.setDefaultWidget(panel)
    menu.addAction(action)
    button.setMenu(menu)
    button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
