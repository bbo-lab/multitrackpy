"""Undo and redo."""

MAX_CHANGES = 200
# What a change was about, if it was not an object (no object can have these names: they have spaces)
CORRECTED = 'corrected poses'
RETRACKED = 'poses tracked with other LEDs'


class History:
    """Changes that can be taken back. Every part of the session says how to come back to its own state: get() returns
    it as a tuple, put(*state) restores it. Neither has to know about the other parts."""

    def __init__(self):
        self._undo, self._redo = [], []  # (name, state, get, put)

    def add(self, name, state, get, put):
        """Something was changed. name: what. state: as get() returned it before the change."""
        self._undo.append((name, state, get, put))
        del self._undo[:-MAX_CHANGES]
        self._redo.clear()

    def undo(self):
        """Takes the last change back. Returns its name, None if there is none."""
        return self._step(self._undo, self._redo)

    def redo(self):
        """Makes the last change again that undo() took back. Returns its name, None if there is none."""
        return self._step(self._redo, self._undo)

    def names(self):
        """What undo() would take back, the next one last."""
        return [name for name, *_ in self._undo]

    @staticmethod
    def _step(source, target):
        if not source:
            return None
        name, state, get, put = source.pop()
        target.append((name, get(), get, put))
        put(*state)
        return name
