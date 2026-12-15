"""Files that are not at their recorded place, e.g. since a drive is mounted elsewhere on this computer. No Qt in here.

A "move" is a pair (old folder, new folder): everything below the old one is now at the same place below the new one.
From one file that was found, learn() derives the widest move, so that it also helps with other recordings."""
from pathlib import Path


class FilesMissing(FileNotFoundError):
    """A result cannot be opened without these files (paths where they should be)."""

    def __init__(self, files):
        self.files = [Path(f) for f in files]
        super().__init__("Not found: " + ", ".join(str(f) for f in self.files))


def _common_end(a, b):
    """Number of last parts (file name, folder, ...) that two paths have in common."""
    n = 0
    for x, y in zip(reversed(Path(a).parts[1:]), reversed(Path(b).parts[1:])):  # without the root
        if x != y:
            break
        n += 1
    return n


def moved(path, moves, accept=None):
    """Where the file `path` is according to the moves, None if it is at none of these places.
    accept(file): whether it is the right one (default: every file of this name)."""
    path = Path(path)
    for old, new in moves:
        if path.is_relative_to(old):
            candidate = Path(new) / path.relative_to(old)
            if candidate.is_file() and (accept is None or accept(candidate)):
                return candidate
    return None


def learn(path, found):
    """The move that explains that the file `path` was found at `found` (both with the same file name)."""
    path, found = Path(path), Path(found)
    n = _common_end(path, found)
    return str(path.parents[n - 1]), str(found.parents[n - 1])


def search(missing, folder):
    """Looks for files in a folder that the user chose, which may also be one further up: by their name, with as many
    of the folders they were in as possible. Returns the moves that were learned."""
    folder = Path(folder)
    found = {}
    for path in map(Path, missing):
        parts = path.parts[1:]
        candidates = [folder.joinpath(*parts[k:]) for k in range(len(parts))]
        candidate = next((c for c in candidates if c.is_file()), None)
        if candidate is not None:
            found.setdefault(candidate, []).append(path)
    moves = []
    for candidate, paths in found.items():
        # Files of the same name in different folders, e.g. cam1/video.ccv and cam2/video.ccv: the one that fits best
        ends = [_common_end(p, candidate) for p in paths]
        if ends.count(max(ends)) == 1:
            move = learn(paths[ends.index(max(ends))], candidate)
            if move not in moves:
                moves.append(move)
    return moves
