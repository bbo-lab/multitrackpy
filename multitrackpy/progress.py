"""Progress display for the long loops: nothing, one updating text line, or a tqdm progress bar."""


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
