"""What the program remembers on this computer (never in the files of a result)."""
import json

from multitrackpy.gui.tone import Tone

MAX_RECENT = 8
MAX_MOVES = 30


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
        # Of the views and panels, for the next result that is opened: key -> JSON
        self._arrangement = {key: settings.value(key) for key in self._arrangement_keys()} if self.remembers() else {}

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

    def tones(self, n_cams):
        """Range and gamma per camera, as they were the last time with this number of cameras."""
        return self._read(f'ranges_{n_cams}', lambda tones: {
            i: Tone(low, high, gamma) for i, (low, high, gamma) in enumerate(tones[:n_cams])}, {})

    def keep_tones(self, tones):
        self._write(f'ranges_{len(tones)}', [[t.low, t.high, t.gamma] for t in tones])

    # -----------------------------------------------------------------------------------------------------------------
    # The arrangement: kept for the next result in any case, for the next start of the program only if that is chosen
    def remembers(self):
        return self.settings is not None and self.settings.value('remember_arrangement', False, type=bool)

    def _arrangement_keys(self):
        return [key for key in self.settings.allKeys() if key.startswith(('docks_', 'panel_'))]

    def keep(self, key, value):
        """key: 'docks_...' or 'panel_...'."""
        self._arrangement[key] = json.dumps(value)

    def kept(self, key, convert, default=None):
        return _parse(self._arrangement.get(key), convert, default)

    def store_arrangement(self, window):
        """When the program ends: stores the arrangement, if that is chosen. window: name -> QByteArray, that of the
        window itself."""
        for key in [*window, 'timeline', *self._arrangement_keys()]:  # timeline: of an earlier version
            self.settings.remove(key)
        if self.remembers():
            for key, value in {**window, **self._arrangement}.items():
                self.settings.setValue(key, value)
