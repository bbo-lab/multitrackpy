"""Range and gamma of a video: how its values become grey on the screen, and the controls for it."""
from dataclasses import dataclass

import numpy as np
from PySide6 import QtCore, QtWidgets

GAMMA_RANGE = (0.25, 4.0)
AUTO_PERCENTILES = (1.0, 99.0)  # what is brighter (LEDs, reflections) becomes white
MIN_PART = 1 / 2550  # smallest distance of the limits, as part of the full range: 0.1 for 8 bit (averages have decimals)
STEPS = 1000  # of the sliders


@dataclass(frozen=True)
class Tone:
    """shown = ((value - low) / (high - low)) ** (1 / gamma): black up to the value low, white from high on. high
    None: the full range of the video. gamma > 1 brightens dark parts without losing bright ones."""
    low: float = 0.0
    high: float = None
    gamma: float = 1.0

    def __post_init__(self):
        object.__setattr__(self, 'low', max(0.0, float(self.low)))
        object.__setattr__(self, 'high', None if self.high is None else float(self.high))
        object.__setattr__(self, 'gamma', float(np.clip(self.gamma, *GAMMA_RANGE)))

    def limits(self, full=255.0):
        """(low, high) for a video with values from 0 to `full`."""
        high = full if self.high is None else self.high
        return self.low, max(high, self.low + full * MIN_PART)

    def apply(self, image, full=255.0):
        """Image of any type, with values from 0 to `full` -> uint8."""
        image = np.asarray(image)
        if image.dtype == np.uint8:
            if self.limits(full) == (0, 255) and self.gamma == 1:
                return image
            return np.take(self._shown(np.arange(256), full), image)  # by table: fast enough for playing
        return self._shown(image, full)

    def _shown(self, values, full):
        low, high = self.limits(full)
        x = np.clip((np.asarray(values, dtype=np.float32) - low) / (high - low), 0, 1)
        return np.rint(255 * (x if self.gamma == 1 else x ** (1 / self.gamma))).astype(np.uint8)

    @staticmethod
    def auto(image, full=255.0, gamma=1.0):
        """The range that an image uses, apart from its few darkest and brightest pixels."""
        low, high = np.percentile(np.asarray(image)[::4, ::4], AUTO_PERCENTILES)
        return Tone(low, max(high, low + full * MIN_PART), gamma)


class ToneControl(QtWidgets.QToolButton):
    """Button that shows the range and gamma of a video, with a popup to change them."""
    changed = QtCore.Signal(object)  # Tone
    autoWanted = QtCore.Signal()
    forAll = QtCore.Signal()  # use these settings for all videos

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tone, self.full = Tone(), 255.0
        self.setToolTip("Range of values of this video that is stretched from black to white, and gamma")
        self.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        panel = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(panel)
        self.sliders, self.boxes = {}, {}
        for row, (name, label, tip) in enumerate((
                ('low', 'Lower limit', "Values up to this one are black"),
                ('high', 'Upper limit', "Values from this one on are white"),
                ('gamma', 'Gamma', "Above 1: dark parts become brighter, bright ones stay distinct"))):
            slider, box = QtWidgets.QSlider(QtCore.Qt.Horizontal), QtWidgets.QDoubleSpinBox()
            slider.setRange(0, STEPS)
            slider.setPageStep(STEPS // 20)
            slider.setMinimumWidth(260)
            box.setDecimals(2 if name == 'gamma' else 1)
            box.setSingleStep(0.1 if name == 'gamma' else 1.0)
            box.setKeyboardTracking(False)
            slider.valueChanged.connect(lambda step, name=name: self._change(name, self._value(name, step)))
            box.valueChanged.connect(lambda value, name=name: self._change(name, value))
            self.sliders[name], self.boxes[name] = slider, box
            for column, widget in enumerate((QtWidgets.QLabel(label), slider, box)):
                widget.setToolTip(tip)
                grid.addWidget(widget, row, column)
        self.boxes['gamma'].setRange(*GAMMA_RANGE)
        buttons = QtWidgets.QHBoxLayout()
        for text, tip, slot in (
                ("Auto", "The range that the image uses that is shown now", self.autoWanted.emit),
                ("Reset", "The values as they are in the video", lambda: self.changed.emit(Tone())),
                ("Use for all videos", "Give all cameras these settings", self.forAll.emit)):
            button = QtWidgets.QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(lambda checked=False, slot=slot: slot())
            buttons.addWidget(button)
        grid.addLayout(buttons, 3, 0, 1, 3)
        menu, action = QtWidgets.QMenu(self), QtWidgets.QWidgetAction(self)
        action.setDefaultWidget(panel)
        menu.addAction(action)
        self.setMenu(menu)
        self.set_tone(self.tone)

    # Sliders: finer steps for dark values (by the square), equal factors for gamma
    def _value(self, name, step):
        if name == 'gamma':
            low, high = GAMMA_RANGE
            return low * (high / low) ** (step / STEPS)
        return self.full * (step / STEPS) ** 2

    def _step(self, name, value):
        if name == 'gamma':
            low, high = GAMMA_RANGE
            return int(round(STEPS * np.log(value / low) / np.log(high / low)))
        return int(round(STEPS * np.sqrt(min(value / self.full, 1))))

    def set_tone(self, tone, full=None):
        """Shows these settings, without a signal. full: the largest value of the video."""
        self.tone, self.full = tone, self.full if full is None else float(full)
        low, high = tone.limits(self.full)
        for name, value in (('low', low), ('high', high), ('gamma', tone.gamma)):
            slider, box = self.sliders[name], self.boxes[name]
            for widget in (slider, box):
                widget.blockSignals(True)
            if name != 'gamma':
                box.setRange(0, max(self.full, high))
            slider.setValue(self._step(name, value))
            box.setValue(value)
            for widget in (slider, box):
                widget.blockSignals(False)
        text = "Range" if tone.low == 0 and tone.high is None else f"Range {low:.4g} - {high:.4g}"
        self.setText(text if tone.gamma == 1 else f"{text}, gamma {tone.gamma:.1f}")

    def _change(self, name, value):
        low, high = self.tone.limits(self.full)
        gap = self.full * MIN_PART
        if name == 'gamma':
            self.changed.emit(Tone(self.tone.low, self.tone.high, value))
        elif name == 'low':  # a limit takes the other one along
            low = min(value, self.full - gap)
            self.changed.emit(Tone(low, self.tone.high if high >= low + gap else low + gap, self.tone.gamma))
        else:
            high = max(value, gap)
            self.changed.emit(Tone(min(low, high - gap), high, self.tone.gamma))
