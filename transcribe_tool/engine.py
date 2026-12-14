"""transcribe.py as a module, for the GUI's labels.

The GUI never copies the engine's rules (which backend, which model): it loads the
script from `paths.script_path` (source tree or the frozen bundle) and calls them.
Importing it has no side effects: it only defines names, `main()` runs under
`__main__` only, and neither `sys.argv` nor the cwd is touched.

The GUI must open even when the script cannot be imported (no `fcntl` on Windows, a
bad env value, a file missing from the bundle): `load_transcribe` then returns None
and the callers degrade (no mlx, no model name in the label).
"""
from __future__ import annotations

import importlib.util
import os
import sys
import traceback
from functools import lru_cache
from types import ModuleType

from . import config
from .paths import script_path

_MODULE_NAME = "transcribe_engine"


@lru_cache(maxsize=1)
def load_transcribe() -> ModuleType | None:
    """The engine module, or None when it cannot be imported (logged to stderr once)."""
    try:
        spec = importlib.util.spec_from_file_location(_MODULE_NAME, script_path("transcribe.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[_MODULE_NAME] = module  # dataclasses and pickling look the module up here
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(_MODULE_NAME, None)
        print("transcribe.py could not be loaded; the GUI shows no model name:\n"
              + traceback.format_exc(), file=sys.stderr)
        return None
    return module


def cli_model(field_value: str | None) -> str | None:
    """The value for `--model`: None unless the field differs from the default.

    With the default left in the field the engine decides by language.
    """
    value = (field_value or "").strip()
    if not value or value == config.DEFAULTS["faster_whisper_model"]:
        return None
    return value


def planned_backend(preference: str) -> tuple[str, str]:
    """(backend the run will use, hint) by the engine's own rule, `pick_backend_name`.

    An explicit "mlx" without the CLI makes the job raise: the name stays "mlx" and the
    hint says so. When the engine cannot be loaded the GUI falls back to faster-whisper.
    """
    engine = load_transcribe()
    if engine is None:
        return "faster-whisper", "model rule unavailable"
    try:
        return engine.pick_backend_name(preference), ""
    except RuntimeError:
        return "mlx", "not installed, the run will fail"


def effective_model(language: str | None, field_value: str | None,
                    backend_name: str) -> tuple[str, str]:
    """(model that will really run, note) for the engine the run will use.

    The rule lives in transcribe.resolve_model. ("", "") when the engine cannot be loaded
    or the rule fails on the environment (a bad WHISPER_MODELS_DIR): the GUI must still open.
    """
    engine = load_transcribe()
    if engine is None:
        return "", ""
    try:
        name, note = engine.resolve_model(
            language, cli_model(field_value), os.environ.get("WHISPER_MODEL"), backend_name)
    except engine.ModelFolderMissing:
        return cli_model(field_value) or engine.KK_ALIAS, "Kazakh model is not converted, the run will fail"
    except Exception as exc:
        _warn_once(f"model rule failed: {exc}")
        return "", "model unknown, check WHISPER_MODELS_DIR"
    return name or config.DEFAULTS["faster_whisper_model"], "Kazakh model is not converted" if note else ""


@lru_cache(maxsize=None)
def _warn_once(message: str) -> None:
    print(message, file=sys.stderr)
