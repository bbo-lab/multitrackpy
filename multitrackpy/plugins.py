"""Parts of multitrackpy that are one file each in a folder of the package: adding a file adds the part, removing the
file removes it. Nothing else has to be changed. What such a file has to contain is said in the __init__.py of its
folder.

A file that does not work is reported and left out, the program goes on without it. Files whose names start with "_"
are not loaded: something that several files of a folder share can be there. The order is by name, or by a number ORDER
in the files (default 100).
"""
import functools
import importlib
import logging
import pkgutil

logger = logging.getLogger(__name__)
problems = {}  # name of a file or of something in it -> text, what did not work since the program started


def report(name, error):
    """Keeps and logs that something does not work, once for each name."""
    if name not in problems:
        problems[name] = f"{name} does not work and is left out: {type(error).__name__}: {error}"
        logger.error(problems[name], exc_info=error)


def call(name, function, *args, default=None):
    """function(*args) of a file. If that fails, it is reported under this name, and the result is `default`."""
    try:
        return function(*args)
    except Exception as e:
        report(name, e)
        return default


def modules(package):
    """The modules in the folder of a package (given by its name), without those that cannot be imported."""
    names = [info.name for info in pkgutil.iter_modules(importlib.import_module(package).__path__)]
    found = [call(f"{package}.{name}", importlib.import_module, f"{package}.{name}")
             for name in names if not name.startswith('_')]
    return sorted((m for m in found if m is not None), key=lambda m: (getattr(m, 'ORDER', 100), m.__name__))


def classes(package, base):
    """For folders where every file has one class that is derived from `base`: name of the file -> this class."""
    found = {}
    for module in modules(package):
        own = [c for c in vars(module).values()
               if isinstance(c, type) and issubclass(c, base) and c.__module__ == module.__name__]
        if len(own) == 1:
            found[module.__name__.rpartition('.')[2]] = own[0]
        else:
            report(module.__name__, ValueError(f"it has {len(own)} classes that are a {base.__name__}, not one"))
    return found


def objects(package, base):
    """One object of each of these classes, made once: name -> object. The name is that of the file, unless the class has
    an attribute `name`; the object has it, too."""
    return _objects(package, base, tuple(importlib.import_module(package).__path__))


@functools.lru_cache(maxsize=None)
def _objects(package, base, folders):
    found = {}
    for file, its_class in classes(package, base).items():
        made = call(f"{package}.{file}", its_class)
        if made is not None:
            made.name = getattr(made, 'name', None) or file
            found[made.name] = made
    return found
