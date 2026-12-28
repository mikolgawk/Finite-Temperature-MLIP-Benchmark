"""Throttled terminal updates for the benchmark CLI. No model or GPU operations."""

from __future__ import annotations

from contextlib import contextmanager
import shutil
import sys
from time import monotonic

from .md_eager._validation import md_settings
from .observables import _prefix


def _duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return (f"{hours}:" if hours else "") + f"{minutes:02d}:{seconds:02d}"


def _work(args, meta):
    """Use trajectory lengths for a rough run estimate after one successful system."""
    try:
        if "timing" in args.metrics:
            return md_settings(meta, 10 if args.quick else None)[-1]
        return _prefix(meta)
    except (KeyError, TypeError, ValueError, OverflowError):
        # Leave missing metadata and invalid inputs to the actual benchmark.
        return None


class Progress:
    """Track only fresh work. Never count reloaded checkpoints as fast evaluations."""

    def __init__(self, args, inputs):
        self.stream = None if args.no_progress else sys.stderr
        self.live = bool(self.stream and not getattr(self.stream, "closed", False)
                         and getattr(self.stream, "isatty", lambda: False)())
        self.started = self.last_system = monotonic()
        self.weights = [1 if args.check else _work(args, meta) for meta, _ in inputs.values()]
        self.estimate = not args.resume and all(self.weights)
        self.work = self.seconds = 0
        self.width = 0

    def _write(self, text, *, live=False):
        if self.stream is None:
            return
        try:
            if self.live:
                if live:
                    text = text[:max(1, shutil.get_terminal_size().columns - 1)]
                line = text.ljust(self.width)
                self.width = len(text) if live else 0
                text = "\r" + line + ("\r" if live and not text else "")
            print(text, file=self.stream, end="" if live else "\n", flush=True)
        except (OSError, ValueError):
            # A closed log stream must never turn a valid MD step into a failure.
            self.stream = None

    def _line(self, name, count, total, unit, elapsed, eta=None):
        pieces = [name]
        if total:
            if self.live and shutil.get_terminal_size().columns >= 75:
                filled = 12 * count // total
                pieces.append("[" + "#" * filled + "-" * (12 - filled) + "]")
            pieces.append(f"{count}/{total}" + (f" {unit}" if unit else "") + f" {100 * count // total:3d}%")
        elif count:
            pieces.append(f"{count} {unit}")
        pieces.append("elapsed " + _duration(elapsed))
        if eta is not None:
            pieces.append("ETA " + _duration(max(1, round(eta))))
        return "  ".join(pieces)

    @contextmanager
    def stage(self, name):
        if self.stream is None:
            yield None
            return
        label = {"energy-force": "E/F", "pressure": "Stress"}.get(name, name.upper())
        unit = {"md": "steps", "check": "systems"}.get(name, "frames")
        start = monotonic()
        next_update = start + (0.5 if self.live else 5)
        first = None
        count, total = 0, None

        def update(done, size):
            nonlocal count, total, first, next_update
            count, total = done, size
            if self.stream is None:
                return
            now = monotonic()
            if first is None:
                first = now
            if size == done:
                # The MD engine may print its own summary before returning.
                if self.width:
                    self._write("", live=True)
                return
            if now < next_update or (size and done == 1):
                return
            next_update = now + (0.5 if self.live else 60)
            # Ignore model setup, reference parsing and the first call for rate estimation.
            eta = (now - first) * (size - done) / (done - 1) if size and done > 1 else None
            self._write(self._line(label, done, size, unit, now - start, eta), live=self.live)

        try:
            yield update
        finally:
            if self.width:
                self._write("", live=False)
        self._write(self._line(label, count, total or count, unit, monotonic() - start))

    def system_done(self, index, succeeded):
        if self.stream is None:
            return
        now = monotonic()
        eta = None
        if self.estimate:
            if succeeded:
                self.seconds += now - self.last_system
                self.work += self.weights[index - 1]
            if self.work and index < len(self.weights):
                eta = self.seconds * sum(self.weights[index:]) / self.work
        self.last_system = now
        self._write(self._line("Systems", index, len(self.weights), "", now - self.started, eta))
