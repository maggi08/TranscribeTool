"""GUI model choice: `_build_steps` argv and the engine label per row of the stage-3 table.

Fast: offscreen Qt, no model is loaded. WHISPER_MODELS_DIR points at a scratch dir.
"""
from __future__ import annotations

import os
import sys

import pytest

from conftest import REPO

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(REPO))

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from transcribe_tool import backend, config, engine, paths  # noqa: E402
from transcribe_tool.widgets.unified_tab import UnifiedTab  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("WHISPER_MODELS_DIR", str(tmp_path))
    monkeypatch.delenv("WHISPER_MODEL", raising=False)
    return tmp_path


@pytest.fixture(autouse=True)
def scratch_environ(monkeypatch):
    """apply_bundled_bins writes PATH/PYTHONUNBUFFERED into os.environ: keep that out of pytest's."""
    monkeypatch.setattr(os, "environ", os.environ.copy())


def fake_apple(monkeypatch, mlx_cli):
    mod = engine.load_transcribe()
    monkeypatch.setattr(mod, "_is_apple_silicon", lambda: True)
    monkeypatch.setattr(mod, "_find_mlx_whisper", lambda: mlx_cli)
    return mod


def make_kk(models_dir):
    t = engine.load_transcribe()
    for dirname, files in ((t.KK_MLX_DIR_NAME, t.KK_MLX_REQUIRED_FILES),
                           (t.KK_CT2_DIR_NAME, t.KK_CT2_REQUIRED_FILES)):
        folder = models_dir / dirname
        folder.mkdir(exist_ok=True)
        for name in files:
            (folder / name).write_text("x")


@pytest.fixture
def kk_ready(models_dir):
    make_kk(models_dir)
    return models_dir


@pytest.fixture
def tab(qapp, monkeypatch, tmp_path):
    cfg = dict(config.DEFAULTS)
    monkeypatch.setattr(config, "config_dir", lambda: tmp_path / "cfg")  # save() stays in scratch
    (tmp_path / "cfg").mkdir()
    monkeypatch.setattr(config, "load", lambda: dict(cfg))
    tab = UnifiedTab()
    tab._test_cfg = cfg
    tab.dest_path.setText(str(tmp_path / "out"))
    tab.input_text.setPlainText(str(tmp_path))
    return tab


def set_row(tab, language, model):
    tab._test_cfg["faster_whisper_model"] = model
    tab._select_language(language)
    tab._refresh_backend_label()


def transcribe_args(tab):
    for name, _script, args in tab._build_steps():
        if name == "transcribe":
            return args
    raise AssertionError("no transcribe step")


def model_args(args):
    return args[args.index("--model") + 1] if "--model" in args else None


# (language, field, --language sent, --model sent, label model, converted folder present)
ROWS = [
    ("kk", "large-v3", "kk", None, "kk-turbo", True),
    ("kk", "small", "kk", "small", "small", True),
    ("kk", "kk-turbo", "kk", "kk-turbo", "kk-turbo", True),
    ("ru", "large-v3", "ru", None, "large-v3", True),
    ("", "large-v3", None, None, "large-v3", True),
    ("kk", "large-v3", "kk", None, "large-v3", False),  # not converted: engine falls back
]


@pytest.mark.parametrize("language, field, sent_lang, sent_model, label_model, present", ROWS)
def test_row(tab, models_dir, language, field, sent_lang, sent_model, label_model, present):
    if present:
        make_kk(models_dir)
    set_row(tab, language, field)
    args = transcribe_args(tab)
    assert (args[args.index("--language") + 1] if "--language" in args else None) == sent_lang
    assert model_args(args) == sent_model
    text = tab.backend_label.text()
    assert text.startswith("Backend: ") and f" · {label_model}" in text
    assert ("not converted" in text) == (not present)


def test_field_compared_after_strip(tab, models_dir):
    set_row(tab, "ru", "  large-v3 ")
    assert model_args(transcribe_args(tab)) is None


def test_label_follows_language(tab, kk_ready):
    set_row(tab, "ru", "large-v3")
    assert tab.backend_label.text().endswith(" · large-v3")
    tab._select_language("kk")  # no explicit refresh: the combo signal does it
    assert tab.backend_label.text().endswith(" · kk-turbo")


def test_mlx_check_is_the_engine_one(monkeypatch):
    fake_apple(monkeypatch, None)
    assert backend.mlx_available() is False
    fake_apple(monkeypatch, "/x/mlx_whisper")
    assert backend.mlx_available() is True


def test_load_has_no_side_effects():
    argv, cwd = list(sys.argv), os.getcwd()
    engine.load_transcribe.cache_clear()
    engine.load_transcribe()
    assert (sys.argv, os.getcwd()) == (argv, cwd)


@pytest.fixture
def broken_engine(monkeypatch, tmp_path):
    """transcribe.py fails to import (no fcntl on Windows, a bad env value, a missing file)."""
    bad = tmp_path / "transcribe.py"
    bad.write_text("raise ImportError('No module named fcntl')\n")
    monkeypatch.setattr(engine, "script_path", lambda name: bad)
    engine.load_transcribe.cache_clear()
    yield
    engine.load_transcribe.cache_clear()
    sys.modules.pop(engine._MODULE_NAME, None)


def test_gui_opens_when_engine_cannot_load(qapp, broken_engine, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(config, "load", lambda: dict(config.DEFAULTS))
    tab = UnifiedTab()
    tab.input_text.setPlainText(str(tmp_path))
    tab.dest_path.setText(str(tmp_path / "out"))
    assert engine.load_transcribe() is None
    assert engine._MODULE_NAME not in sys.modules
    assert backend.mlx_available() is False
    text = tab.backend_label.text()
    assert text.startswith("Backend: faster-whisper") and "·" not in text
    assert "model rule unavailable" in text
    tab._select_language("kk")
    args = transcribe_args(tab)
    assert "--language" in args and "--model" not in args
    assert capsys.readouterr().err.count("could not be loaded") == 1  # logged once


def test_label_matches_job_path(monkeypatch, tmp_path):
    """mlx_whisper found only through the Homebrew/bundled dirs that jobs add to PATH."""
    fake = tmp_path / "bin"
    fake.mkdir()
    exe = fake / "mlx_whisper"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(paths, "bundled_bin_dir", lambda: fake)
    mod = engine.load_transcribe()
    monkeypatch.setattr(mod, "_is_apple_silicon", lambda: True)
    monkeypatch.setattr(mod, "__file__", str(tmp_path / "transcribe.py"))  # no .venv next to it
    assert backend.mlx_available() is False
    paths.apply_bundled_bins()  # what main() does at startup and JobRunner.start before a job
    assert backend.mlx_available() is True


def test_settings_group_title(qapp, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QGroupBox
    from transcribe_tool.widgets.settings_dialog import SettingsDialog
    monkeypatch.setattr(config, "load", lambda: dict(config.DEFAULTS))
    dialog = SettingsDialog()
    titles = [g.title() for g in dialog.findChildren(QGroupBox)]
    assert "Model" in titles and "faster-whisper model" not in titles


def test_label_mlx_without_cli_matches_job(tab, models_dir, monkeypatch):
    """Config says mlx, no CLI: the job raises, so the label says that instead of "mlx (fast)"."""
    mod = fake_apple(monkeypatch, None)
    tab._test_cfg["whisper_backend"] = "mlx"
    tab._refresh_backend_label()
    text = tab.backend_label.text()
    assert "not installed, the run will fail" in text
    with pytest.raises(RuntimeError):
        mod.select_backend("mlx")
    tab.low_power.setChecked(True)  # Low power overrides: the job uses faster-whisper
    assert tab.backend_label.text().startswith("Backend: faster-whisper")
    assert "not installed" not in tab.backend_label.text()


def test_pick_backend_name(monkeypatch):
    mod = fake_apple(monkeypatch, None)
    with pytest.raises(RuntimeError):
        mod.pick_backend_name("mlx")
    assert mod.pick_backend_name("faster-whisper") == "faster-whisper"
    assert mod.pick_backend_name("auto") == "faster-whisper"  # Apple Silicon, no CLI
    fake_apple(monkeypatch, "/x/mlx_whisper")
    assert mod.pick_backend_name("auto") == "mlx"
    assert mod.pick_backend_name("mlx") == "mlx"
    monkeypatch.setattr(mod, "_is_apple_silicon", lambda: False)
    assert mod.pick_backend_name("auto") == "faster-whisper"  # CLI found but not Apple Silicon


def test_bad_models_dir_does_not_break_gui(tab, monkeypatch, capsys):
    monkeypatch.setenv("WHISPER_MODELS_DIR", "~nouser_xyz/x")
    set_row(tab, "kk", "large-v3")
    text = tab.backend_label.text()
    assert text.startswith("Backend: ") and "check WHISPER_MODELS_DIR" in text
    tab._refresh_backend_label()
    assert capsys.readouterr().err.count("model rule failed") == 1  # logged once


def test_activation_refreshes_label(tab, models_dir, monkeypatch):
    from PySide6.QtCore import QEvent
    set_row(tab, "kk", "large-v3")
    assert "not converted" in tab.backend_label.text()
    make_kk(models_dir)
    assert "not converted" in tab.backend_label.text()  # nothing recomputes it by itself
    monkeypatch.setattr(UnifiedTab, "isActiveWindow", lambda self: True)  # offscreen never activates
    QApplication.sendEvent(tab, QEvent(QEvent.ActivationChange))
    assert "not converted" not in tab.backend_label.text()
    assert tab.backend_label.text().endswith(" · kk-turbo")


def test_bundled_bins_idempotent_and_first(monkeypatch, tmp_path):
    bundled = tmp_path / "bin"
    bundled.mkdir()
    monkeypatch.setattr(paths, "bundled_bin_dir", lambda: bundled)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    paths.apply_bundled_bins()
    first = os.environ["PATH"]
    for _ in range(3):
        paths.apply_bundled_bins()
    assert os.environ["PATH"] == first
    parts = first.split(os.pathsep)
    assert parts[0] == str(bundled) and parts.count(str(bundled)) == 1
    assert paths.environ_with_bundled_bins()["PATH"] == first


def test_startup_and_jobs_apply_bundled_bins(monkeypatch):
    from transcribe_tool import main as main_module
    from transcribe_tool.jobs import job_runner
    calls = []
    monkeypatch.setattr(paths, "apply_bundled_bins", lambda: calls.append(1))
    # main() builds the whole app: only its first step is under test, stop it right after.
    monkeypatch.setattr(main_module, "QApplication", lambda *a, **k: (_ for _ in ()).throw(SystemExit))
    with pytest.raises(SystemExit):
        main_module.main()
    assert calls == [1]

    class StubThread:
        def __init__(self, *args):
            self.output = self.progress = self.finished_with_code = _Sig()
            self.started = False

        def start(self):
            self.started = True

    class _Sig:
        def connect(self, *_):
            pass

    monkeypatch.setattr(job_runner, "_ScriptThread", StubThread)
    runner = job_runner.JobRunner()
    runner.start("x.py", [])
    assert calls == [1, 1]
