"""What a run tells on the terminal: messages, and progress of the long loops.

Functions that report take a `progress` mode: False - no output; True - messages, and one updating text line per
loop; 'bar' - messages, and a tqdm progress bar per loop.
"""


def message(mode, text):
    """Prints a message, unless output is switched off."""
    if mode:
        print(text)


class Progress:
    """mode: False - no output; True - a text line; 'bar' - tqdm progress bar (text line if tqdm is missing)."""

    def __init__(self, total, desc, mode=True, unit='frames'):
        self.total, self.desc, self.unit, self.done = int(total), desc, unit, 0
        self.bar, self.text = None, bool(mode)
        if mode == 'bar':
            try:
                from tqdm import tqdm
                self.bar = tqdm(total=self.total, desc=desc, unit=' ' + unit, smoothing=0.05, dynamic_ncols=True)
                self.text = False
            except ImportError:
                pass

    def update(self, n):
        self.done += int(n)
        if self.bar is not None:
            self.bar.update(int(n))
        elif self.text:
            print(f"\r{self.desc}: {self.done}/{self.total} {self.unit}", end='', flush=True)

    def close(self):
        if self.bar is not None:
            self.bar.close()
        elif self.text:
            print()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
