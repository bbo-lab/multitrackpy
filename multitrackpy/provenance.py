"""Where a result comes from: comment header ("# key: value" lines, format of bbo.header) of the result files.

    # generator: multitrackpy
    # generator_version: 2.0.0
    # generator_commit: 22e3466               (only if run from a git checkout; "+modified" for uncommitted changes)
    # dep-file_calibration: {storage}/.../multicam_calibration.yml
    # dep-hash_calibration: <sha256 of the file>
    # dep-file_video0: {storage}/.../cam1.ccv
    # dep-size_video0: <bytes>                (videos are too large to be hashed)
    # header_version: 0.1

Paths are encoded with bbo.path_management. bbo.header.check_header(file) verifies that the files a result depends on
are still the ones it was made from, and warns if it was written by another version of multitrackpy than the one
installed. The header holds no date, so that running the same again gives the same files.
"""
from importlib import metadata

from bbo import header as bbo_header

PACKAGES = ('bbo-calibcamlib', 'bbo-svidreader', 'bbo-ccvtools', 'bbo-bbo', 'numpy', 'scipy')


def versions():
    """Versions of multitrackpy (with commit, if run from a git checkout) and of the packages results depend on."""
    info = bbo_header.generator_info('multitrackpy')
    result = {'multitrackpy': info.get(bbo_header.GENERATOR_VERSION)}
    if bbo_header.GENERATOR_COMMIT in info:
        result['multitrackpy_commit'] = info[bbo_header.GENERATOR_COMMIT]
    for package in PACKAGES:
        try:
            result[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return result


def make_header(hashed=None, sized=None, carry=None):
    """Header entries (dict) of a result file.

    hashed: name -> file the result depends on, recorded with path and sha256 hash.
    sized: name -> large file the result depends on (videos), recorded with path and size.
    carry: dependency entries taken over from the header of an earlier result (for files that are not read again).
    """
    header = bbo_header.make_header_dict({k: str(v) for k, v in (hashed or {}).items()}, generator='multitrackpy',
                                         size_dep_dict={k: str(v) for k, v in (sized or {}).items()})
    version = header.pop('header_version')
    for key, value in (carry or {}).items():
        header.setdefault(key, value)
    header['header_version'] = version
    return header


def format_header(header):
    return '' if not header else bbo_header.format_header(header)


def read_header(filename):
    """Header entries of a file (dict of strings), None if it has none."""
    return bbo_header.read_header(filename) or None
