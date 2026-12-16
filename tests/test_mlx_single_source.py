"""Fast tests (no model): mlx builds .txt, .srt and .words.json from its own .json segments,
with the files the mlx_whisper CLI used to write (rules of mlx_whisper/writers.py)."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import transcribe as T

WRITERS = Path(T.__file__).parent / ".venv" / "lib"


def _cli_writers():
    found = sorted(WRITERS.glob("python*/site-packages/mlx_whisper/writers.py"))
    if not found:
        pytest.skip("mlx_whisper writers.py not installed")
    spec = importlib.util.spec_from_file_location("mlx_writers_under_test", found[0])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def w(word, start, end):
    return {"word": word, "start": start, "end": end, "probability": 0.9}


RESULT = {"language": "kk", "segments": [
    {"start": 0.0, "end": 2.0, "text": " Сәлем әлем",
     "words": [w(" Сәлем", 0.1, 0.5), w(" әлем", 0.5, 1.9)]},
    {"start": 2.0, "end": 3.0, "text": " Спасибо за просмотр",
     "words": [w(" Спасибо", 2.0, 2.4), w(" за", 2.4, 2.6), w(" просмотр", 2.6, 3.0)]},
    {"start": 3.0, "end": 4.0, "text": " ", "words": []},
    {"start": 4.0, "end": 6.0, "text": " a --> b",
     "words": [w(" a", 4.2, 4.5), w(" -->", 4.5, 5.0), w(" b", 5.0, 5.9995)]},
    {"start": 6.0, "end": 7.0, "text": " Конец", "words": [w(" Конец", 6.1, 6.9)]},
]}


def _run_mlx(tmp_path, monkeypatch, result, audio_name="clip.wav", srt=True, buggy=False):
    audio = tmp_path / audio_name

    def fake_run(cmd, check):
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        assert cmd[cmd.index("--output-format") + 1] == "json"
        name = (out_dir / audio.stem).with_suffix(".json") if buggy else out_dir / (audio.stem + ".json")
        name.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")

    monkeypatch.setattr(T.subprocess, "run", fake_run)
    monkeypatch.setattr(T, "whisper_lock", lambda *a, **k: contextlib.nullcontext())
    return T.MlxBackend("mlx_whisper_stub", "tiny").transcribe_file(audio, tmp_path, "kk", srt=srt)


def _cli_files(tmp_path, result):
    mod = _cli_writers()
    ref = tmp_path / "ref"
    ref.mkdir()
    mod.WriteTXT(str(ref))(result, "clip")
    mod.WriteSRT(str(ref))(result, "clip")
    return ref / "clip.txt", ref / "clip.srt"


def _old_filter(txt: Path, srt: Path):
    """The removed _filter_hallucinations_files, as it was at 48d717c."""
    lines = txt.read_text(encoding="utf-8").splitlines()
    kept = [ln for ln in lines if not T.is_hallucination(ln)]
    if len(kept) != len(lines):
        txt.write_text("".join(ln + "\n" for ln in kept), encoding="utf-8")
    cues = T._read_srt(srt)
    kept_cues = [c for c in cues if not T.is_hallucination(c[2])]
    if len(kept_cues) != len(cues):
        T._write_srt(srt, kept_cues)


def test_mlx_files_byte_identical_to_old_cli_plus_filter(tmp_path, monkeypatch):
    out = tmp_path / "new"
    out.mkdir()
    txt = _run_mlx(out, monkeypatch, RESULT)
    ref_txt, ref_srt = _cli_files(tmp_path, RESULT)
    _old_filter(ref_txt, ref_srt)
    assert txt.read_bytes() == ref_txt.read_bytes()
    assert (out / "clip.srt").read_bytes() == ref_srt.read_bytes()
    assert (out / "clip.txt").read_text(encoding="utf-8").splitlines()[1] == ""   # empty segment kept as a blank line


def _long_word(seed: str, n: int = 599) -> str:
    """n letters with no repeated chunk (a real model's 600-letter word would be a loop)."""
    out, i = "", 0
    while len(out) < n:
        out += hashlib.sha256(f"{seed}{i}".encode()).hexdigest()
        i += 1
    return out[:n]


X_WORD, Y_WORD = _long_word("x"), _long_word("y")
LONG = {"language": "kk", "segments": [
    {"start": 0.0, "end": 2.0, "text": " one",
     "words": [w(" " + X_WORD, 0.0, 1.0), w(" " + Y_WORD, 1.0, 2.0)]},   # 1198 chars: line wraps at 1000
    {"start": 2.0, "end": 3.0, "text": " ", "words": []},                      # empty segment between cues
    {"start": 3.0, "end": 4.0, "text": " two", "words": [w(" two", 3.0, 4.0)]},
]}


def test_srt_wrap_and_empty_segment_byte_identical_to_cli(tmp_path, monkeypatch):
    out = tmp_path / "new"
    out.mkdir()
    _run_mlx(out, monkeypatch, LONG)
    _ref_txt, ref_srt = _cli_files(tmp_path, LONG)
    assert (out / "clip.srt").read_bytes() == ref_srt.read_bytes()
    assert "\n" + Y_WORD in (out / "clip.srt").read_text(encoding="utf-8")


def test_no_hallucination_in_all_three_files_mlx(tmp_path, monkeypatch):
    _run_mlx(tmp_path, monkeypatch, RESULT)
    for name in ("clip.txt", "clip.srt", "clip.words.json"):
        assert "Спасибо" not in (tmp_path / name).read_text(encoding="utf-8")


def test_cue_time_comes_from_words(tmp_path, monkeypatch):
    _run_mlx(tmp_path, monkeypatch, RESULT)
    first = (tmp_path / "clip.srt").read_text(encoding="utf-8").split("\n\n")[0]
    assert first == "1\n00:00:00,100 --> 00:00:01,900\nСәлем әлем"


def test_srt_false_writes_no_srt(tmp_path, monkeypatch):
    _run_mlx(tmp_path, monkeypatch, RESULT, srt=False)
    assert not (tmp_path / "clip.srt").exists()
    assert (tmp_path / "clip.txt").exists() and (tmp_path / "clip.words.json").exists()


def test_dot_in_name_json_found(tmp_path, monkeypatch):
    txt = _run_mlx(tmp_path, monkeypatch, RESULT, audio_name="a.b.wav", buggy=True)
    assert txt.name == "a.b.txt" and txt.exists()
    assert (tmp_path / "a.b.words.json").exists() and (tmp_path / "a.b.srt").exists()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".whisper-")]


def test_cli_txt_srt_not_taken(tmp_path, monkeypatch):
    """Leftovers of a CLI that wrote .txt/.srt itself never reach the result."""
    def fake_run(cmd, check):
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        (out_dir / "clip.json").write_text(json.dumps(RESULT), encoding="utf-8")
        (out_dir / "clip.txt").write_text("CLI TXT\n", encoding="utf-8")
        (out_dir / "clip.srt").write_text("CLI SRT\n", encoding="utf-8")
    monkeypatch.setattr(T.subprocess, "run", fake_run)
    monkeypatch.setattr(T, "whisper_lock", lambda *a, **k: contextlib.nullcontext())
    T.MlxBackend("x", "tiny").transcribe_file(tmp_path / "clip.wav", tmp_path, "kk", srt=True)
    assert "CLI" not in (tmp_path / "clip.txt").read_text(encoding="utf-8")
    assert "CLI" not in (tmp_path / "clip.srt").read_text(encoding="utf-8")


def test_faster_whisper_hallucination_absent_from_all_three(tmp_path):
    word = lambda x, s, e: SimpleNamespace(word=x, start=s, end=e, probability=0.9)  # noqa: E731
    segs = [SimpleNamespace(start=0.0, end=1.0, text=" Привет", words=[word(" Привет", 0.0, 1.0)]),
            SimpleNamespace(start=1.0, end=2.0, text=" Спасибо за просмотр", words=[word(" Спасибо", 1.0, 2.0)]),
            SimpleNamespace(start=2.0, end=3.0, text="  ", words=[])]
    backend = T.FasterWhisperBackend("tiny")
    backend._model = SimpleNamespace(transcribe=lambda *a, **k: (iter(segs), SimpleNamespace(language="ru")))
    audio = tmp_path / "clip.wav"
    backend.transcribe_file(audio, tmp_path, "ru", srt=True)
    assert (tmp_path / "clip.txt").read_text(encoding="utf-8") == "Привет\n"       # no blank line for empty
    assert (tmp_path / "clip.srt").read_text(encoding="utf-8") == "1\n00:00:00,000 --> 00:00:01,000\nПривет\n\n"
    assert "Спасибо" not in (tmp_path / "clip.words.json").read_text(encoding="utf-8")
