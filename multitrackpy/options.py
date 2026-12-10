"""Option dictionaries: every component has a get_default_..._opts() with all its options and their defaults.

Callers pass only what they want to change. `merge` is the one place where changes are applied to defaults, and it
rejects names that the component does not have (a misspelled option would otherwise silently do nothing).
"""
import logging

logger = logging.getLogger(__name__)


def merge(defaults, *changes, name='options', strict=True):
    """Returns a copy of `defaults` with the `changes` (dicts or None, later ones win) applied.

    strict: unknown names raise a KeyError. Otherwise they are dropped with a warning, which is meant for options
    that were stored by another version of the program.
    """
    out = dict(defaults)
    for change in changes:
        if not change:
            continue
        unknown = [key for key in change if key not in defaults]
        if unknown and strict:
            raise KeyError(f"Unknown {name}: {', '.join(map(str, unknown))}. Known: {', '.join(defaults)}")
        if unknown:
            logger.warning(f"Ignoring unknown {name}: {', '.join(map(str, unknown))}")
        out.update({key: value for key, value in change.items() if key in defaults})
    return out


def add_arguments(parser, title, prefix, defaults, bool_as_int=False):
    """Adds one command line argument --<prefix><name> per option to an argparse parser, in a group of its own.

    bool_as_int: switches take 0 or 1 (for options that are on by default); otherwise they are flags.
    """
    group = parser.add_argument_group(title)
    for key, value in defaults.items():
        if isinstance(value, bool) and bool_as_int:
            group.add_argument(f'--{prefix}{key}', type=lambda s: bool(int(s)), default=None, metavar=str(int(value)))
        elif isinstance(value, bool):
            group.add_argument(f'--{prefix}{key}', action='store_true', default=None)
        else:
            group.add_argument(f'--{prefix}{key}', type=type(value), default=None, metavar=str(value))


def from_arguments(args, prefix, defaults):
    """The options that were given on the command line (see add_arguments), or None if there were none."""
    opts = {key: getattr(args, prefix + key) for key in defaults if getattr(args, prefix + key) is not None}
    return opts or None
