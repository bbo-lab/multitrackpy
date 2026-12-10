"""Paths with placeholders like {storage} (bbo.path_management), so that stored paths work on every machine."""
from pathlib import Path


def decode_path(path):
    """Resolves placeholders like {storage} in a path."""
    from bbo import path_management
    return Path(path_management.decode_path(Path(path).as_posix() if not isinstance(path, str) else path))


def encode_path(path):
    """Replaces machine specific parts of a path by placeholders like {storage}."""
    from bbo import path_management
    return str(path_management.encode_path(Path(path).as_posix()))
