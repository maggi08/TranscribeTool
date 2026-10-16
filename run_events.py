"""Structured progress events — shared between the CLI scripts and the GUI.

The CLI scripts (parse.py / download.py / transcribe.py) print a lot of raw
detail: ffmpeg noise, per-chunk counters, tracebacks. That stream is the *full*
log. On top of it, the scripts emit a handful of **structured events** —
batch_start / item_done / item_fail / summary — so a consumer can render a clean
"12 of 40 done, 2 failed" progress view without parsing free-form text.

Transport is deliberately dumb: one event = one line on stdout, prefixed with a
rare sentinel and carrying a JSON payload. It rides the same pipe every print()
uses, so the GUI's existing output interception (job_runner._SignalWriter) is the
only place that needs to know about it.

This is purely the *structured* channel for the GUI. On a plain terminal it is a
no-op — the scripts already narrate themselves with their own prints, so we add
nothing there and never leak sentinel gibberish. ``render_human`` below is used
by the GUI (progress pane + progress.log) to turn events back into clean text.
"""
from __future__ import annotations

import json
import os
import sys

# ASCII Record Separator + a short tag. RS (0x1e) effectively never appears in
# normal transcript text or tool output, so a line starting with this is
# unambiguously one of our events.
SENTINEL = "\x1etpevt "


def _events_enabled() -> bool:
    return os.environ.get("TRANSCRIBE_UI_EVENTS") == "1"


def emit(kind: str, **fields) -> None:
    """Emit one progress event as a sentinel-tagged JSON line (GUI mode only).

    A no-op on a plain terminal. Never raises — logging progress must not be
    able to break a run.
    """
    if not _events_enabled():
        return
    try:
        evt = {"kind": kind, **fields}
        sys.stdout.write(SENTINEL + json.dumps(evt, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    except Exception:
        pass


def parse_line(line: str) -> dict | None:
    """Return the event dict if ``line`` is a sentinel event, else None."""
    if not line.startswith(SENTINEL):
        return None
    try:
        payload = line[len(SENTINEL):].strip()
        evt = json.loads(payload)
        return evt if isinstance(evt, dict) else None
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Human rendering — used both by the GUI progress pane and the progress.log file
# so the two stay byte-for-byte consistent.
# --------------------------------------------------------------------------- #

_STEP_LABELS = {
    "parse": "Парсинг",
    "download": "Загрузка",
    "transcribe": "Транскрипция",
    "frames": "Кадры",
    "cleanup": "Очистка",
}


def _counter(index, total) -> str:
    if index and total:
        return f"[{index}/{total}] "
    if total:
        return f"[/{total}] "
    return ""


def render_human(evt: dict) -> str:
    """Render one event as a single clean human-readable line."""
    kind = evt.get("kind", "")
    step = evt.get("step", "")
    name = evt.get("name", "")
    index = evt.get("index")
    total = evt.get("total")

    if kind == "batch_start":
        label = _STEP_LABELS.get(step, step or "Шаг")
        extra = evt.get("label")
        head = f"=== {label}: {total or 0} шт. ==="
        return f"{head} — {extra}" if extra else head
    if kind == "item_start":
        return f"{_counter(index, total)}… {name}"
    if kind == "item_done":
        note = evt.get("note")
        line = f"{_counter(index, total)}✓ {name}"
        return f"{line} — {note}" if note else line
    if kind == "item_skip":
        note = evt.get("note") or "уже сделано"
        return f"{_counter(index, total)}⏭ {name} — {note}"
    if kind == "item_fail":
        err = evt.get("error") or "ошибка"
        return f"{_counter(index, total)}✗ {name} — {err}"
    if kind == "chunk":
        return f"    фрагмент [{index}/{total}]"
    if kind == "summary":
        ok = evt.get("ok", 0)
        failed = evt.get("failed", 0)
        skipped = evt.get("skipped", 0)
        tot = evt.get("total", ok + failed + skipped)
        label = _STEP_LABELS.get(step, step or "Итог")
        parts = [f"{ok} ок"]
        if failed:
            parts.append(f"{failed} ошибки")
        if skipped:
            parts.append(f"{skipped} пропущено")
        return f"Итог ({label}): {', '.join(parts)} (из {tot})"
    # Unknown event kind — degrade gracefully.
    return f"{kind}: {name}".strip()


# --------------------------------------------------------------------------- #
# Convenience wrappers
# --------------------------------------------------------------------------- #

def batch_start(step: str, total: int, label: str = "") -> None:
    emit("batch_start", step=step, total=total, label=label)


def item_start(step: str, index: int, total: int, name: str) -> None:
    emit("item_start", step=step, index=index, total=total, name=name)


def item_done(step: str, index: int, total: int, name: str, note: str = "") -> None:
    emit("item_done", step=step, index=index, total=total, name=name, note=note)


def item_skip(step: str, index: int, total: int, name: str, note: str = "") -> None:
    emit("item_skip", step=step, index=index, total=total, name=name, note=note)


def item_fail(step: str, index: int, total: int, name: str, error: str = "") -> None:
    emit("item_fail", step=step, index=index, total=total, name=name, error=error)


def chunk(step: str, index: int, total: int, name: str = "") -> None:
    emit("chunk", step=step, index=index, total=total, name=name)


def summary(step: str, ok: int, failed: int, skipped: int, total: int) -> None:
    emit("summary", step=step, ok=ok, failed=failed, skipped=skipped, total=total)
