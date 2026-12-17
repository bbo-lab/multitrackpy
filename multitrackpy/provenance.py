"""Where a result comes from: comment header ("# key: value" lines, format of bbo.header) of the result files.

    # generator: multitrackpy
    # generator_version: 2.0.0
    # generator_commit: 22e3466               (only if run from a git checkout; "+modified" for uncommitted changes)
    # dep-file_calibration: {storage}/.../multicam_calibration.yml
    # dep-hash_calibration: <sha256 of the file>
    # dep-file_video0: {storage}/.../cam1.ccv
    # dep-size_video0: <bytes>                (videos are too large to be hashed)
    # dep-file_time0: {storage}/.../cam1.txt  (frame times of each video and, as time_base, those of the frame indices,
    # dep-hash_time0: <sha256 of the file>     if they were given)
    # dep-file_leds: ./run_object_leds.yml    (pose files: a file in the same folder)
    # header_version: 0.2

Paths are encoded with bbo.path_management; files in the folder of the result are named relative to it ("./name"), so
that model and poses can be moved together (keep their names). bbo.header.check_header(file) verifies that the files a result depends on
are still the ones it was made from, and warns if it was written by another version of multitrackpy than the one
installed. The header holds no date, so that running the same again gives the same files.
"""
import importlib
from importlib import metadata
from pathlib import Path

from bbo import header as bbo_header

PACKAGES = {'bbo-calibcamlib': 'calibcamlib', 'bbo-svidreader': 'svidreader', 'bbo-ccvtools': 'ccvtools', 'bbo-bbo': 'bbo',
            'numpy': 'numpy', 'scipy': 'scipy'}  # name -> module
RECORDING = ('video', 'time', 'time_base')  # names for entries(): videos and their frame times


def versions():
    """Versions of multitrackpy (with commit, if run from a git checkout) and of the packages results depend on."""
    info = bbo_header.generator_info('multitrackpy')
    result = {'multitrackpy': info.get(bbo_header.GENERATOR_VERSION)}
    if bbo_header.GENERATOR_COMMIT in info:
        result['multitrackpy_commit'] = info[bbo_header.GENERATOR_COMMIT]
    for package, module in PACKAGES.items():
        # What the package says itself: for editable installs, the metadata keep the version of the day of the installation
        try:
            result[package] = str(importlib.import_module(module).__version__)
        except (ImportError, AttributeError):
            try:
                result[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                pass
    return result


def make_header(hashed=None, sized=None, carry=None, relative_to=None):
    """Header entries (dict) of a result file.

    hashed: name -> file the result depends on, recorded with path and sha256 hash.
    sized: name -> large file the result depends on (videos), recorded with path and size.
    carry: dependency entries taken over from the header of an earlier result (for files that are not read again).
    relative_to: folder that the file with this header is written to. Files in the same folder are recorded as
        "./name": the files of a result can be moved together, and do not depend on where they were written.
    """
    header = bbo_header.make_header_dict({k: str(v) for k, v in (hashed or {}).items()}, generator='multitrackpy',
                                         size_dep_dict={k: str(v) for k, v in (sized or {}).items()},
                                         relative_to=None if relative_to is None else str(relative_to))
    version = header.pop('header_version')
    for key, value in (carry or {}).items():
        header.setdefault(key, value)
    header['header_version'] = version
    return header


def entries(header, *names):
    """The dependency entries of a header for these names, to take them over into another file. Names without their
    number: 'video' gives those of all videos."""
    return {k: v for k, v in (header or {}).items()
            if k.startswith('dep-') and k.split('_', 1)[-1].rstrip('0123456789') in names}


def move_entries(entries, old_folder, new_folder):
    """Dependency entries of a header in old_folder, as they have to be written into a file in new_folder: "./name"
    entries refer to the folder of the file they are in."""
    from multitrackpy.paths import move_path
    return {k: move_path(v, old_folder, new_folder) if k.startswith('dep-file_') else v for k, v in entries.items()}


def find(file, entry, sha256=None):
    """Path of a file that the result `file` names (`entry`: path as stored in it), also if it is no longer at that
    place but next to `file` (accepted if it has the given hash). Raises FileNotFoundError."""
    found = bbo_header.find_dependency(file, entry, sha256)
    if found is None:
        raise FileNotFoundError(f"{entry}, named in {file}, is not found (also not next to it)")
    return Path(found)


def format_header(header):
    return '' if not header else bbo_header.format_header(header)


def read_header(filename):
    """Header entries of a file (dict of strings), None if it has none."""
    return bbo_header.read_header(filename) or None
