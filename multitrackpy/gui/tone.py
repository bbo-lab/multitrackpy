"""Contrast and gamma of a video: how its values become grey on the screen, and the controls for it."""
from dataclasses import dataclass

import numpy as np
from PySide6 import QtCore, QtWidgets

CONTRAST_RANGE, GAMMA_RANGE = (1.0, 64.0), (0.25, 4.0)
AUTO_PERCENTILE = 99.0  # what is brighter (LEDs, reflections) becomes white


@dataclass(frozen=True)
class Tone:
    """shown = (value / full range * contrast) ** (1 / gamma), white from 1 on. Black stays black; contrast 4 shows
    the darkest quarter of the range over all greys, gamma > 1 brightens dark parts without losing bright ones."""
    contrast: float = 1.0
    gamma: float = 1.0

    def __post_init__(self):
        object.__setattr__(self, 'contrast', float(np.clip(self.contrast, *CONTRAST_RANGE)))
        object.__setattr__(self, 'gamma', float(np.clip(self.gamma, *GAMMA_RANGE)))

    def apply(self, image, full=255.0):
        """Image of any type, with values from 0 to `full` -> uint8."""
        image = np.asarray(image)
        if image.dtype == np.uint8:
            if self == Tone() and full == 255:
                return image
            return np.take(self._shown(np.arange(256), full), image)  # by table: fast enough for playing
        return self._shown(image, full)

    def _shown(self, values, full):
        x = np.clip(np.asarray(values, dtype=np.float32) * (self.contrast / full), 0, 1)
        return np.rint(255 * x ** (1 / self.gamma)).astype(np.uint8)

    @staticmethod
    def auto(image, full=255.0, gamma=1.0):
        """The contrast that uses all greys for an image, apart from its few brightest pixels."""
        bright = float(np.percentile(np.asarray(image)[::4, ::4], AUTO_PERCENTILE))
        return Tone(full / max(bright, full / CONTRAST_RANGE[1]), gamma)


class ToneControl(QtWidgets.QToolButton):
    """Button that shows the contrast and gamma of a video, with a popup to change them."""
    changed = QtCore.Signal(object)  # Tone
    autoWanted = QtCore.Signal()
    forAll = QtCore.Signal()  # use these settings for all videos

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tone = Tone()
        self.setToolTip("Contrast and gamma of this video")
        self.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        panel = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(panel)
        self.sliders, self.values = {}, {}
        for row, (name, (low, high), tip) in enumerate((
                ('contrast', CONTRAST_RANGE, "Higher: dark parts use more greys, bright ones become white"),
                ('gamma', GAMMA_RANGE, "Above 1: dark parts become brighter, bright ones stay distinct"))):
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            slider.setRange(int(round(100 * np.log2(low))), int(round(100 * np.log2(high))))  # equal steps: equal factors
            slider.setPageStep(50)
            slider.setMinimumWidth(220)
            slider.setToolTip(tip)
            slider.valueChanged.connect(self._on_slider)
            self.sliders[name], self.values[name] = slider, QtWidgets.QLabel()
            self.values[name].setMinimumWidth(40)
            for column, widget in enumerate((QtWidgets.QLabel(name.capitalize()), slider, self.values[name])):
                grid.addWidget(widget, row, column)
        buttons = QtWidgets.QHBoxLayout()
        for text, tip, slot in (
                ("Auto", "Contrast from the image that is shown now", self.autoWanted.emit),
                ("Reset", "The values as they are in the video", lambda: self.changed.emit(Tone())),
                ("Use for all videos", "Give all cameras these settings", self.forAll.emit)):
            button = QtWidgets.QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(lambda checked=False, slot=slot: slot())
            buttons.addWidget(button)
        grid.addLayout(buttons, 2, 0, 1, 3)
        menu, action = QtWidgets.QMenu(self), QtWidgets.QWidgetAction(self)
        action.setDefaultWidget(panel)
        menu.addAction(action)
        self.setMenu(menu)
        self.set_tone(self.tone)

    def set_tone(self, tone):
        """Shows these settings, without a signal."""
        self.tone = tone
        for name, slider in self.sliders.items():
            slider.blockSignals(True)
            slider.setValue(int(round(100 * np.log2(getattr(tone, name)))))
            slider.blockSignals(False)
            self.values[name].setText(f"{getattr(tone, name):.2f}")
        self.setText("Contrast" if tone == Tone() else f"Contrast {tone.contrast:.1f}, gamma {tone.gamma:.1f}")

    def _on_slider(self):
        self.changed.emit(Tone(*(2 ** (self.sliders[name].value() / 100) for name in ('contrast', 'gamma'))))
