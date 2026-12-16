"""Text files: yaml and tab separated tables, both with an optional comment header (lines starting with #)."""
from pathlib import Path

import numpy as np
import yaml


def to_builtin(obj):
    """Replaces numpy types, tuples and paths in nested data by what yaml (and json) can write. Keys are texts or integers."""
    if isinstance(obj, dict):
        return {int(k) if isinstance(k, (int, np.integer)) else str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_builtin(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


def write_yaml(filename, data, header='', **dump_args):
    """Writes data as yaml, after the header text (comment lines, see provenance.format_header)."""
    with open(filename, 'w') as f:
        f.write(header)
        yaml.safe_dump(to_builtin(data), f, sort_keys=False, default_flow_style=None, **dump_args)


def read_yaml(filename):
    with open(filename, 'r') as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------------------------------------------------
# Tab separated tables
# ---------------------------------------------------------------------------------------------------------------------
def format_int(values):
    return np.char.mod('%d', np.asarray(values).astype(np.int64))


def format_float(values, decimals):
    # Rounding first and adding 0 avoids "-0.0000"
    return np.char.mod(f'%.{int(decimals)}f', np.round(np.asarray(values, dtype=float), int(decimals)) + 0.0)


def write_table(filename, columns, header=''):
    """columns: list of (name, array of strings), see format_int and format_float."""
    with open(filename, 'w', newline='\n') as f:
        f.write(header)
        f.write('\t'.join(name for name, _ in columns) + '\n')
        for row in zip(*[values for _, values in columns]):
            f.write('\t'.join(row) + '\n')


def read_table(filename, text_columns=(), columns=None):
    """Tab separated table -> dict of columns (float arrays; strings for text_columns). columns: the only ones to read, as
    far as they are there (default: all).

    The file may start with comment lines (#); the first other line holds the column names."""
    n_comments = 0
    with open(filename, 'r') as f:
        line = f.readline()
        while line.startswith('#'):
            n_comments += 1
            line = f.readline()
        names = line.rstrip('\n').split('\t')
        has_data = bool(f.readline().strip())
    numeric = [i for i, name in enumerate(names) if name not in text_columns and (columns is None or name in columns)]
    if not has_data:
        return {name: np.zeros(0) for name in names}
    skip = n_comments + 1
    data = np.loadtxt(filename, delimiter='\t', skiprows=skip, usecols=numeric, ndmin=2, comments=None)
    table = {names[i]: data[:, k] for k, i in enumerate(numeric)}
    for name in text_columns:
        if name in names:
            table[name] = np.loadtxt(filename, delimiter='\t', skiprows=skip, usecols=[names.index(name)],
                                     dtype=str, ndmin=1, comments=None)
    return table
