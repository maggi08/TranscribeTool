"""Model choice in transcribe.py: the state x action table, kk-turbo folders, resolvers.

Fast: no model is loaded and nothing is downloaded.
"""
from __future__ import annotations

import contextlib
import sys

import pytest

from conftest import REPO

sys.path.insert(0, str(REPO))
import transcribe  # noqa: E402


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("WHISPER_MODELS_DIR", str(tmp_path))
    return tmp_path


def make_folder(folder, names):
    folder.mkdir(exist_ok=True)
    for name in names:
        (folder / name).write_text("x")


def make_kk_folders(models_dir):
    make_folder(models_dir / transcribe.KK_MLX_DIR_NAME, transcribe.KK_MLX_REQUIRED_FILES)
    make_folder(models_dir / transcribe.KK_CT2_DIR_NAME, transcribe.KK_CT2_REQUIRED_FILES)


@pytest.mark.parametrize("language, cli, env, expected", [
    ("kk", None, None, ("kk-turbo", False)),
    ("kk", "large-v3", None, ("large-v3", True)),
    ("kk", None, "small", ("small", True)),
    ("ru", None, None, (None, False)),
    ("en", None, None, (None, False)),
    (None, None, None, (None, False)),
    ("ru", "kk-turbo", None, ("kk-turbo", True)),
    (None, None, "kk-turbo", ("kk-turbo", True)),
    ("kk", "tiny", "small", ("tiny", True)),
    (" KK ", None, None, ("kk-turbo", False)),
    ("Kazakh", None, None, ("kk-turbo", False)),
    ("kazakh", None, None, ("kk-turbo", False)),
    ("kz", None, None, (None, False)),
])
def test_choose_model_table(language, cli, env, expected):
    assert transcribe.choose_model(language, cli, env) == expected


def test_alias_points_to_the_local_folder_of_each_backend(models_dir):
    make_kk_folders(models_dir)

    assert transcribe._resolve_mlx_model("kk-turbo") == str(models_dir / transcribe.KK_MLX_DIR_NAME)
    assert transcribe._resolve_fw_model("kk-turbo") == str(models_dir / transcribe.KK_CT2_DIR_NAME)


@pytest.mark.parametrize("resolve", [transcribe._resolve_mlx_model, transcribe._resolve_fw_model])
def test_alias_without_folder_raises_with_path_and_command(resolve, models_dir):
    with pytest.raises(transcribe.ModelFolderMissing) as err:
        resolve("kk-turbo")

    assert str(models_dir) in str(err.value)
    assert "tools/convert_kk_model.py" in str(err.value)


def test_fw_resolver_rules(tmp_path):
    folder = tmp_path / "ct2-model"
    folder.mkdir()

    assert transcribe._resolve_fw_model(str(folder)) == str(folder)
    assert transcribe._resolve_fw_model("mlx-community/whisper-small-mlx") == "small"
    assert transcribe._resolve_fw_model("mlx-community/whisper-large-v3-mlx") == "large-v3"
    assert transcribe._resolve_fw_model("Systran/faster-whisper-small") == "Systran/faster-whisper-small"
    assert transcribe._resolve_fw_model("small") == "small"
    assert transcribe._resolve_fw_model(None) == "large-v3"


def test_mlx_resolver_rules(tmp_path):
    folder = tmp_path / "mlx-model"
    folder.mkdir()

    assert transcribe._resolve_mlx_model(str(folder)) == str(folder)
    assert transcribe._resolve_mlx_model("org/repo") == "org/repo"
    assert transcribe._resolve_mlx_model("small") == "mlx-community/whisper-small"
    assert transcribe._resolve_mlx_model(None) == transcribe.DEFAULT_MLX_MODEL


def run_main(monkeypatch, capsys, argv, tmp_path):
    media = tmp_path / "a.m4a"
    media.write_bytes(b"x")
    monkeypatch.setattr(sys, "argv", ["transcribe.py", str(media), *argv])
    monkeypatch.setattr(transcribe.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(transcribe, "_collect_files", lambda target: [])
    code = None
    try:
        transcribe.main()
    except SystemExit as exc:
        code = exc.code
    return code, capsys.readouterr()


def test_main_explicit_kk_turbo_without_folder_exits_without_traceback(
        models_dir, monkeypatch, capsys, tmp_path):
    monkeypatch.delenv("WHISPER_MODEL", raising=False)

    code, out = run_main(monkeypatch, capsys, ["--backend", "faster-whisper", "--model", "kk-turbo"], tmp_path)

    assert code == 2
    assert "Kazakh model folder not found" in out.err
    assert "tools/convert_kk_model.py" in out.err
    assert "Traceback" not in out.err


def test_main_implicit_kk_without_folder_falls_back_to_large_v3(
        models_dir, monkeypatch, capsys, tmp_path):
    monkeypatch.delenv("WHISPER_MODEL", raising=False)

    code, out = run_main(monkeypatch, capsys, ["--backend", "faster-whisper", "--language", "kk"], tmp_path)

    assert code is None
    assert "Falling back to large-v3" in out.err
    assert "Using model: large-v3" in out.out


def test_main_implicit_kk_with_folder_logs_the_folder(models_dir, monkeypatch, capsys, tmp_path):
    make_kk_folders(models_dir)
    monkeypatch.delenv("WHISPER_MODEL", raising=False)

    code, out = run_main(monkeypatch, capsys, ["--backend", "faster-whisper", "--language", "kk"], tmp_path)

    assert f"Using model: {models_dir / transcribe.KK_CT2_DIR_NAME}" in out.out


def test_fw_resolver_openai_ids_map_to_size_names():
    assert transcribe._resolve_fw_model("openai/whisper-small") == "small"
    assert transcribe._resolve_fw_model("openai/whisper-large-v3") == "large-v3"


def test_fw_resolver_returns_expanded_home_path(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "ct2").mkdir()

    assert transcribe._resolve_fw_model("~/ct2") == str(tmp_path / "ct2")
    assert transcribe._resolve_mlx_model("~/ct2") == str(tmp_path / "ct2")


@pytest.mark.parametrize("backend, dir_name, files", [
    ("mlx", transcribe.KK_MLX_DIR_NAME, transcribe.KK_MLX_REQUIRED_FILES),
    ("faster-whisper", transcribe.KK_CT2_DIR_NAME, transcribe.KK_CT2_REQUIRED_FILES),
])
def test_kk_folder_empty_or_partial_is_incomplete(backend, dir_name, files, models_dir):
    folder = models_dir / dir_name
    folder.mkdir()
    with pytest.raises(transcribe.ModelFolderMissing) as err:
        transcribe._kk_folder(backend)
    assert "incomplete" in str(err.value)

    make_folder(folder, files[:-1])
    with pytest.raises(transcribe.ModelFolderMissing) as err:
        transcribe._kk_folder(backend)
    assert files[-1] in str(err.value)

    (folder / files[-1]).write_text("")   # present but empty
    with pytest.raises(transcribe.ModelFolderMissing):
        transcribe._kk_folder(backend)

    (folder / files[-1]).write_text("x")
    assert transcribe._kk_folder(backend) == str(folder)


@pytest.mark.parametrize("raw, expected", [
    ("kk", "kk"), ("KK", "kk"), (" kk ", "kk"), ("kazakh", "kk"), ("Kazakh", "kk"),
    ("ru", "ru"), (" Russian ", "Russian"), ("", None), ("  ", None), (None, None),
])
def test_normalize_language(raw, expected):
    assert transcribe.normalize_language(raw) == expected


@pytest.mark.parametrize("raw", ["KK", " kk ", "kazakh", "Kazakh"])
def test_choose_model_accepts_any_kazakh_spelling(raw):
    assert transcribe.choose_model(raw) == (transcribe.KK_ALIAS, False)


@pytest.mark.parametrize("raw, expected", [("KK", "kk"), ("kazakh", "kk"), (" kk ", "kk"), ("ru", "ru")])
def test_main_passes_the_normalised_language_to_the_engine(
        models_dir, monkeypatch, capsys, tmp_path, raw, expected):
    make_kk_folders(models_dir)
    monkeypatch.delenv("WHISPER_MODEL", raising=False)
    media = tmp_path / "a.m4a"
    media.write_bytes(b"x")
    seen = []
    monkeypatch.setattr(sys, "argv", ["transcribe.py", str(media), "--backend", "faster-whisper",
                                      "--language", raw])
    monkeypatch.setattr(transcribe.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(transcribe, "_collect_files", lambda target: [media])
    monkeypatch.setattr(transcribe, "_require_disk", lambda: None)
    monkeypatch.setattr(transcribe, "whisper_lock", contextlib.nullcontext)
    monkeypatch.setattr(transcribe, "_transcribe_file",
                        lambda backend, audio, language, *a, **k: seen.append(language))

    transcribe.main()

    assert seen == [expected]


@pytest.mark.parametrize("backend_name", ["mlx", "faster-whisper"])
def test_resolve_model(models_dir, backend_name):
    resolve = transcribe.resolve_model
    assert resolve("ru", None, None, backend_name) == (None, "")
    assert resolve("kk", "small", None, backend_name) == ("small", "")
    # implicit kk without a folder: falls back to the default, with the reason
    name, note = resolve("kk", None, None, backend_name)
    assert name is None and "Kazakh model folder not found" in note
    # explicit kk without a folder: raises
    with pytest.raises(transcribe.ModelFolderMissing):
        resolve("ru", "kk-turbo", None, backend_name)
    make_kk_folders(models_dir)
    assert resolve("kk", None, None, backend_name) == ("kk-turbo", "")
