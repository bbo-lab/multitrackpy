"""Paths with placeholders like {storage} (bbo.path_management), so that stored paths work on every machine.

Paths that a result file stores of files in its own folder (model, poses, possibly detections) are written as
"./name" instead (relative_to: the folder of the file that stores the path): the files of a result can then be moved
together, e.g. into a git repository, and are the same wherever they were written.
"""
from pathlib import Path


def decode_path(path, relative_to=None):
    """Resolves placeholders like {storage} in a path, and "./name" against the folder relative_to."""
    from bbo import path_management
    return Path(path_management.decode_path(Path(path).as_posix() if not isinstance(path, str) else path,
                                            relative_to=relative_to))


def move_path(path, old_folder, new_folder):
    """A stored path of a file in old_folder, as it has to be stored in a file in new_folder: only "./name" paths
    change."""
    from bbo import path_management
    if not path_management.is_relative(path) or Path(old_folder).resolve() == Path(new_folder).resolve():
        return path
    return encode_path(decode_path(path, old_folder), new_folder)


def encode_path(path, relative_to=None):
    """Replaces machine specific parts of a path by placeholders like {storage}; a path directly in the folder
    relative_to becomes "./name"."""
    from bbo import path_management
    return str(path_management.encode_path(Path(path).as_posix(), relative_to=relative_to))
