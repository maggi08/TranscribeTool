"""Persist a run's two streams to disk: a full log and a clean progress log.

Owned by the main window, which feeds it the same ``output`` / ``progress``
signals the two panes consume. One pair of timestamped files per run, written
into ``<destination>/logs`` so they sit next to the results.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

try:
    import run_events
except Exception:  # pragma: no cover
    run_events = None

# Events that belong in the persistent progress log (transient UI-only ones
# like item_start / chunk / step are skipped to keep the file clean).
_PERSIST_KINDS = {"batch_start", "item_done", "item_skip", "item_fail", "summary"}


class RunLogWriter:
    def __init__(self) -> None:
        self._full = None
        self._progress = None

    def start(self, log_dir: str) -> None:
        self.close()
        if not log_dir or not log_dir.strip():
            return
        try:
            d = Path(log_dir).expanduser()
            d.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            self._full = (d / f"run-{stamp}-full.log").open(
                "w", encoding="utf-8", buffering=1)
            self._progress = (d / f"run-{stamp}-progress.log").open(
                "w", encoding="utf-8", buffering=1)
        except Exception:
            self._full = self._progress = None

    def on_output(self, text: str) -> None:
        if self._full is not None:
            try:
                self._full.write(text)
            except Exception:
                pass

    def on_progress(self, evt: dict) -> None:
        if self._progress is None or run_events is None:
            return
        if evt.get("kind") not in _PERSIST_KINDS:
            return
        try:
            self._progress.write(run_events.render_human(evt) + "\n")
        except Exception:
            pass

    def close(self) -> None:
        for f in (self._full, self._progress):
            if f is not None:
                try:
                    f.close()
                except Exception:
                    pass
        self._full = self._progress = None
