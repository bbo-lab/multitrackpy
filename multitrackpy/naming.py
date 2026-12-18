"""Coordinate systems, and the names of the files of a result.

Everything that multitrackpy stores about a recording is either

    an object           named points in a coordinate system          PREFIX_object_NAME.yml
    a transformation    from one coordinate system into another      PREFIX_transformation_FROM_to_TO.yml

each with a yml file as main file, and tables (csv) next to it where there is one row per frame or per click. The
only other file is PREFIX_detections.h5 (the blobs that the tracking works on).

    PREFIX_object_leds.yml                                    the LEDs (object model), in tracking_leds
    PREFIX_transformation_tracking_leds_to_camera_system.yml  the poses per frame: the result of tracking
        ..._to_camera_system.csv                                  its table
        ..._to_camera_system_candidates.csv                       alternative poses of ambiguous frames
    PREFIX_object_NAME.yml, PREFIX_object_NAME_marks.csv      marked objects (markedobjects.py)
    PREFIX_transformation_camera_system_to_xyplane.yml        from a marked xy plane (transformations.py)
    PREFIX_transformation_tracking_leds_to_anat.yml           from marked eyes and nose (transformations.py)

Object files hold points and nothing else, transformation files hold a transformation and name what it was made
from. The files of a result name each other relative to their folder and are moved together.
"""
from pathlib import Path

# Coordinate systems
CAMERA_SYSTEM = 'camera_system'  # of the calibration (camera 0)
TRACKING_LEDS = 'tracking_leds'  # of the object model: defined by the LEDs
XYPLANE = 'xyplane'  # of a marked xy plane (an object of this kind): z is its normal, up if the plane is the floor
ANAT = 'anat'  # head of the animal, x forward, y left, z up: defined by marked eyes and nose

LEDS = 'leds'  # name of the object that holds the LEDs

_OBJECT, _TRANSFORMATION, _TO = '_object_', '_transformation_', '_to_'


def _check(name, what):
    if not name or any(c in name for c in '/\\ \t\n') or name.startswith('.'):
        raise ValueError(f"{what} names are used in file names: no spaces or slashes ({name!r})")
    if any(marker in f'_{name}_' for marker in (_OBJECT, _TRANSFORMATION, _TO)):
        raise ValueError(f"{what} names are used in file names, where 'object', 'transformation' and 'to' between "
                         f"underscores have a meaning ({name!r})")
    return name


def animal_entry(animal):
    """The entry of a file that belongs to one of several animals: all that has to do with tracking_leds and anat. {} if it
    is not known which one it is, e.g. because there is only one."""
    return {} if animal is None else {'animal': _check(animal, 'Animal')}


def object_file(prefix, name):
    """PREFIX_object_NAME.yml"""
    prefix = Path(prefix)
    return prefix.with_name(f"{prefix.name}{_OBJECT}{_check(name, 'Object')}.yml")


def transformation_file(prefix, source, target):
    """PREFIX_transformation_SOURCE_to_TARGET.yml"""
    prefix = Path(prefix)
    return prefix.with_name(f"{prefix.name}{_TRANSFORMATION}{_check(source, 'Coordinate system')}{_TO}"
                            f"{_check(target, 'Coordinate system')}.yml")


def tracking_file(prefix):
    """The result of tracking: PREFIX_transformation_tracking_leds_to_camera_system.yml"""
    return transformation_file(prefix, TRACKING_LEDS, CAMERA_SYSTEM)


def object_name(file):
    """NAME of PREFIX_object_NAME.yml"""
    stem = Path(str(file).replace('\\', '/')).stem
    if _OBJECT not in stem:
        raise ValueError(f"{file} is not named like an object file")
    return stem[stem.rindex(_OBJECT) + len(_OBJECT):]


def prefix_of(file):
    """The prefix (with folder) of an object or transformation file, or of one of their tables. For other file
    names: the name without extension."""
    file = Path(file)
    stem = file.name[:-len(file.suffix)] if file.suffix else file.name
    # The last marker counts: names of objects and coordinate systems cannot contain one, prefixes can
    end = max(stem.rfind(_TRANSFORMATION), stem.rfind(_OBJECT))
    return file.with_name(stem if end < 0 else stem[:end])
