"""What the program remembers on this computer (never in the files of a result)."""
import json

from multitrackpy.gui.tone import Tone

MAX_RECENT = 8
MAX_MOVES = 30
# What outlives the program only if the user chooses it: name of this choice in the settings -> what its keys start with
ARRANGEMENT, RANGES = 'remember_arrangement', 'remember_ranges'
OPTIONAL = {ARRANGEMENT: ('docks_', 'panel_'), RANGES: ('ranges_',)}


def _parse(text, convert, default):
    """convert(value) for a value in JSON, default if there is none or it is of another version."""
    try:
        return convert(json.loads(text))
    except (TypeError, ValueError, KeyError):
        return default


class Memory:
    """Attributes:

    settings    QtCore.QSettings, None: nothing outlives the program
    moves       where files are that are not at their recorded place, see locations.py
    """

    def __init__(self, settings=None):
        self.settings = settings
        self.moves = self._read('moves', lambda moves: [(str(old), str(new)) for old, new in moves], [])
        # How views, panels and videos look, for the next result that is opened: key -> JSON
        self._kept = {key: settings.value(key) for option in OPTIONAL if self.remembers(option)
                      for key in self._stored(option)}

    def _read(self, key, convert, default):
        return default if self.settings is None else _parse(self.settings.value(key), convert, default)

    def _write(self, key, value):
        if self.settings is not None:
            self.settings.setValue(key, json.dumps(value))

    def recent(self):
        """The last results, the latest first."""
        return self._read('recent', lambda files: [str(f) for f in files], [])

    def add_recent(self, file):
        self._write('recent', ([str(file)] + [f for f in self.recent() if f != str(file)])[:MAX_RECENT])

    def add_moves(self, moves):
        self.moves = (moves + [m for m in self.moves if m not in moves])[:MAX_MOVES]
        self._write('moves', self.moves)

    # -----------------------------------------------------------------------------------------------------------------
    # OPTIONAL: kept for the next result in any case, for the next start of the program only if that is chosen
    def remembers(self, option):
        return self.settings is not None and self.settings.value(option, False, type=bool)

    def set_remembers(self, option, on):
        if self.settings is not None:
            self.settings.setValue(option, on)

    def _stored(self, option):
        return [key for key in self.settings.allKeys() if key.startswith(OPTIONAL[option])]

    def keep(self, key, value):
        """key: starts as in OPTIONAL."""
        self._kept[key] = json.dumps(value)

    def kept(self, key, convert, default=None):
        return _parse(self._kept.get(key), convert, default)

    def keep_tones(self, tones):
        self.keep(f'ranges_{len(tones)}', [[t.low, t.high, t.gamma] for t in tones])

    def tones(self, n_cams):
        """Range and gamma per camera, as they were the last time with this number of cameras."""
        return self.kept(f'ranges_{n_cams}', lambda tones: {
            i: Tone(low, high, gamma) for i, (low, high, gamma) in enumerate(tones[:n_cams])}, {})

    def store(self, window):
        """When the program ends: stores what is chosen, and removes the rest. window: name -> QByteArray, the arrangement
        of the window itself."""
        for key in [*window, 'timeline']:  # timeline: of an earlier version
            self.settings.remove(key)
        for option, start in OPTIONAL.items():
            for key in self._stored(option):
                self.settings.remove(key)
            if self.remembers(option):
                for key, value in self._kept.items():
                    if key.startswith(start):
                        self.settings.setValue(key, value)
        if self.remembers(ARRANGEMENT):
            for key, value in window.items():
                self.settings.setValue(key, value)
