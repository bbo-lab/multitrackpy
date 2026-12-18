"""Other ways to say what to track than the arguments of the command line: python -m multitrackpy --importer NAME FILE ...

Each module here is one of them. It has

    arguments(file, entry, parser)      the arguments of the command line that FILE stands for, as a list of texts.
                                        entry: what else was given after FILE, or None. parser: the one of the command line
    result_file(file, entry)            the main file of the result that this is about, for the GUI

and is the only place that knows the format of FILE and imports what reads it.
"""
import importlib


def get(name):
    """The importer with this name. Raises ValueError if there is none, or if what it needs is not installed."""
    try:
        return importlib.import_module(f'{__name__}.{name}')
    except ImportError as e:
        raise ValueError(f"The importer {name} cannot be used: {e}") from None
