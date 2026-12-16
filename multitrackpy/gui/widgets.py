"""Small helpers for widgets that are used in several places."""
from PySide6 import QtWidgets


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
