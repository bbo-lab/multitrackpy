"""Option dictionaries: every component has a get_default_..._opts() with all its options and their defaults.

Callers pass only what they want to change. `merge` is the one place where changes are applied to defaults, and it
rejects names that the component does not have (a misspelled option would otherwise silently do nothing). The Group of a
component, OPTIONS, says how its options are given on the command line.
"""
import logging
from dataclasses import dataclass
from typing import Callable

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


@dataclass(frozen=True)
class Group:
    """The options of a component as command line arguments --<prefix><name>."""
    title: str  # heading in the help
    prefix: str
    get_defaults: Callable  # the get_default_..._opts() of the component
    bool_as_int: bool = False  # switches take 0 or 1 (for options that are on by default); otherwise they are flags

    def add_to(self, parser, title=None):
        """Adds the arguments to an argparse parser, in a group of their own."""
        group = parser.add_argument_group(title or self.title)
        for key, value in self.get_defaults().items():
            if isinstance(value, bool) and self.bool_as_int:
                how = {'type': lambda s: bool(int(s)), 'metavar': str(int(value))}
            elif isinstance(value, bool):
                how = {'action': 'store_true'}
            else:
                how = {'type': type(value), 'metavar': str(value)}
            group.add_argument(f'--{self.prefix}{key}', default=None, **how)

    def given(self, args):
        """The options that were given on the command line, or None if there were none."""
        values = {key: getattr(args, self.prefix + key) for key in self.get_defaults()}
        return {key: value for key, value in values.items() if value is not None} or None
