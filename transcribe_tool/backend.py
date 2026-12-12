"""Whisper-backend availability for the GUI.

The choice of the engine itself lives in transcribe.py (`pick_backend_name`), reached
through `engine.planned_backend`. This module only answers "is X installed" for the
Settings note and gives the label text.
"""
from __future__ import annotations

import importlib.util

from .engine import planned_backend


def mlx_available() -> bool:
    """True when the engine's own auto rule picks mlx (Apple Silicon and the CLI found)."""
    return planned_backend("auto") == ("mlx", "")


def faster_whisper_available() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def human_label(backend_name: str) -> str:
    return {
        "mlx": "mlx-whisper (fast)",
        "faster-whisper": "faster-whisper (low power)",
    }.get(backend_name, backend_name)
