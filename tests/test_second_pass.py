"""Fast tests (no model): the second pass over the gaps, one function for both engines (AC-4.1 .. AC-4.7).

The engines are stubs: `FasterWhisperBackend._model` and the mlx_whisper CLI (`subprocess.run`) return
canned segments; the audio is silence and the VAD answers what the test says."""
from __future__ import annotations

import contextlib
import json
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import transcribe as T

RATE = T.SAMPLE_RATE


# --- windows: pauses, long speech without pauses, a short file ---

def test_windows_cut_at_the_longest_pause():
    speech = [(0.0, 8.0), (9.0, 15.0), (20.0, 26.0)]
    assert T.vad_windows(speech) == [(0.0, 15.0), (20.0, 26.0)]


def test_windows_long_speech_without_pauses_is_cut_every_twenty_seconds():
    assert T.vad_windows([(0.0, 45.0)]) == [(0.0, 20.0), (20.0, 40.0), (40.0, 45.0)]


def test_windows_short_file_under_twenty_seconds_is_one_window():
    assert T.vad_windows([(1.0, 8.0), (10.0, 15.0)]) == [(1.0, 15.0)]
    assert T.vad_windows([]) == []


# --- engines as stubs ---

def env(monkeypatch, seconds=30, speech=((0.0, 30.0),), disk=100.0):
    silence = lambda path: np.zeros(int(RATE * seconds), dtype="float32")  # noqa: E731
    monkeypatch.setattr(T, "load_audio", silence)
    monkeypatch.setattr(T, "load_audio_ffmpeg", silence)
    monkeypatch.setattr(T, "vad_speech", lambda audio: list(speech))
    monkeypatch.setattr(T, "_disk_free_gb", lambda: disk)
    monkeypatch.setattr(T, "_require_disk", lambda: None)
    monkeypatch.setattr(T, "whisper_lock", lambda *a, **k: contextlib.nullcontext())


def fw_word(text, start, end):
    return SimpleNamespace(word=" " + text, start=start, end=end, probability=0.9)


def fw_seg(words, end=None):
    return SimpleNamespace(start=words[0].start, end=end if end is not None else words[-1].end,
                           text="".join(w.word for w in words), words=words)


def ladder(first, last, prefix):
    """One word per second from `first` to `last`."""
    return [fw_word(f"{prefix}{i}", float(i), float(i + 1)) for i in range(first, last)]


# first pass of a 30 s file with speech all the way: words at 0-5 and 25-30, a gap in between
FIRST_FW = [fw_seg(ladder(0, 5, "a")), fw_seg(ladder(25, 30, "c"))]


def fw_backend(first, rounds, prompt=None):
    """A backend whose model returns `first` for a path and the next of `rounds` for a clip call."""
    calls = []
    feed = iter(rounds)

    def transcribe(audio, **kwargs):
        calls.append((audio, kwargs))
        if "clip_timestamps" in kwargs:
            return iter(next(feed)), SimpleNamespace(language="kk")
        return iter(first), SimpleNamespace(language="kk")

    backend = T.FasterWhisperBackend("tiny")
    backend._model = SimpleNamespace(transcribe=transcribe)
    backend.initial_prompt = prompt
    return backend, calls


def files(tmp_path, stem="clip"):
    txt = (tmp_path / f"{stem}.txt").read_text(encoding="utf-8")
    srt = T._read_srt(tmp_path / f"{stem}.srt")
    doc = json.loads((tmp_path / f"{stem}.words.json").read_text(encoding="utf-8"))
    return txt, srt, doc


def test_fw_gap_is_refilled_into_all_three_files(tmp_path, monkeypatch):
    env(monkeypatch)
    backend, calls = fw_backend(FIRST_FW, [[fw_seg(ladder(5, 25, "b"))]])
    backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None, srt=True)
    txt, srt, doc = files(tmp_path)
    assert "b10" in txt and any("b10" in c[2] for c in srt)
    assert "b10" in [w["w"] for w in doc["words"]] and len(doc["words"]) == 30
    assert len(calls) == 2 and "clip_timestamps" in calls[1][1]
    assert calls[1][1]["clip_timestamps"] == [5.0, 25.0]


def test_fw_second_pass_gets_the_detected_language_and_the_prompt(tmp_path, monkeypatch):
    env(monkeypatch)
    backend, calls = fw_backend(FIRST_FW, [[fw_seg(ladder(5, 25, "b"))]], prompt="Notion, PLI")
    backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None)
    first, second = calls[0][1], calls[1][1]
    assert first["language"] is None and second["language"] == "kk"   # what the first pass detected
    for kw in (first, second):
        assert kw["initial_prompt"] == "Notion, PLI" and kw["hotwords"] == "Notion, PLI"
    assert {k: v for k, v in second.items() if k not in ("language", "clip_timestamps")} == \
        {k: v for k, v in first.items() if k != "language"}
    assert isinstance(calls[0][0], str) and isinstance(calls[1][0], np.ndarray)  # decoded once, reused


def test_no_gap_no_second_run_and_the_same_bytes_fw(tmp_path, monkeypatch):
    env(monkeypatch, seconds=5, speech=((0.0, 5.0),))
    first = [fw_seg(ladder(0, 5, "a"))]
    backend, calls = fw_backend(first, [])
    backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None, srt=True)
    ref = tmp_path / "ref"
    ref.mkdir()
    T._write_transcript_files(ref, "clip", fw_tuples(first), "kk", "tiny", srt=True)
    assert len(calls) == 1
    for name in ("clip.txt", "clip.srt", "clip.words.json"):
        assert (tmp_path / name).read_bytes() == (ref / name).read_bytes()


def fw_tuples(segments):
    return T.FasterWhisperBackend._as_tuples(segments)


def test_at_most_two_rounds_even_while_gaps_remain(tmp_path, monkeypatch):
    env(monkeypatch)
    rounds = [[fw_seg([fw_word("x", 6.0, 6.1)])], [fw_seg([fw_word("y", 7.0, 7.1)])],
              [fw_seg([fw_word("z", 8.0, 8.1)])]]
    backend, calls = fw_backend(FIRST_FW, rounds)
    backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None)
    assert sum(1 for c in calls if "clip_timestamps" in c[1]) == 2
    assert "z" not in (tmp_path / "clip.txt").read_text(encoding="utf-8")


def test_a_round_without_new_words_is_the_last(tmp_path, monkeypatch):
    env(monkeypatch)
    backend, calls = fw_backend(FIRST_FW, [[], [fw_seg([fw_word("y", 7.0, 7.1)])]])
    backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None)
    assert sum(1 for c in calls if "clip_timestamps" in c[1]) == 1


def test_a_loop_of_the_first_pass_is_a_gap(tmp_path, monkeypatch, capsys):
    env(monkeypatch)
    loop = [fw_word("бала", 5.0 + i * 0.5, 5.5 + i * 0.5) for i in range(30)]   # 5-20 s of one word
    backend, calls = fw_backend([fw_seg(ladder(0, 5, "a")), fw_seg(loop), fw_seg(ladder(25, 30, "c"))],
                                [[fw_seg(ladder(6, 24, "b"))]])
    backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None)
    assert len(calls) == 2 and calls[1][1]["clip_timestamps"][0] < 6.5
    assert "b10" in (tmp_path / "clip.txt").read_text(encoding="utf-8")
    assert capsys.readouterr().out.count("Loop trimmed") == 1     # once, not once per look at it


def test_loop_of_a_round_is_trimmed_before_the_merge_and_logged_once(tmp_path, monkeypatch, capsys):
    env(monkeypatch)
    loop = [fw_word("бала", 6.0 + i * 0.5, 6.5 + i * 0.5) for i in range(12)]
    backend, calls = fw_backend(FIRST_FW, [[fw_seg(loop)], []])
    backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None)
    assert (tmp_path / "clip.txt").read_text(encoding="utf-8").count("бала") == 1
    assert capsys.readouterr().out.count("Loop trimmed") == 1


def test_flat_words_of_a_round_are_cut(tmp_path, monkeypatch):
    env(monkeypatch)
    flat = [fw_word("р", 9.0, 9.0), fw_word("р", 9.0, 9.0), fw_word("р", 9.0, 9.0)]
    backend, _calls = fw_backend(FIRST_FW, [[fw_seg([fw_word("б", 6.0, 8.0)] + flat)], []])
    backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None)
    assert "р" not in (tmp_path / "clip.txt").read_text(encoding="utf-8")
    assert "б" in (tmp_path / "clip.txt").read_text(encoding="utf-8")


def test_labels_grow_monotonically_and_added_segments_do_not_overlap(tmp_path, monkeypatch):
    env(monkeypatch)
    # first-pass segments end a bit after their last word; the added ones run over the window edges
    first = [fw_seg(ladder(0, 5, "a"), end=6.0), fw_seg(ladder(25, 30, "c"))]
    added = [fw_seg(ladder(5, 26, "b")[:-1], end=25.9)]        # starts at the gap start, ends late
    backend, _calls = fw_backend(first, [added, []])
    backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None, srt=True)
    _txt, srt, doc = files(tmp_path)
    for prev, nxt in zip(srt, srt[1:]):
        assert prev[0] <= prev[1] <= nxt[0] + 1e-9 and nxt[0] <= nxt[1]
    starts = [w["start"] for w in doc["words"]]
    assert starts == sorted(starts)
    assert [(s["start"], s["end"]) for s in doc["segments"]] == [(c[0], c[1]) for c in srt]
    assert max(c[1] for c in srt) <= 30.0


def test_added_segment_stays_inside_the_file(tmp_path, monkeypatch):
    env(monkeypatch, seconds=30)
    segs = T.second_pass(
        [(0.0, 5.0, " a", [(" a", 0.0, 5.0, 0.9)])], tmp_path / "clip.wav",
        lambda windows, samples: [(20.0, 31.0, " z", [(" z", 20.0, 31.0, 0.9)])], "clip")
    assert segs[-1][1] <= 30.0 and segs[-1][3][-1][2] <= 30.0


# --- failures keep the first pass ---

def first_pass_only(tmp_path):
    txt, _srt, doc = files(tmp_path)
    return "a1" in txt and "c26" in txt and len(doc["words"]) == 10


def one_line(capsys):
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "Second pass stopped" in ln]
    assert len(lines) == 1 and lines[0].startswith("  Second pass stopped (")
    return lines[0]


def test_fw_without_vad_keeps_the_first_pass(tmp_path, monkeypatch, capsys):
    env(monkeypatch)

    def no_vad(path):
        raise ModuleNotFoundError("No module named 'onnxruntime'")

    monkeypatch.setattr(T, "load_audio", no_vad)
    backend, calls = fw_backend(FIRST_FW, [])
    backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None, srt=True)
    assert first_pass_only(tmp_path) and len(calls) == 1
    assert "onnxruntime" in one_line(capsys)


def test_decode_error_keeps_the_first_pass(tmp_path, monkeypatch, capsys):
    env(monkeypatch)

    def broken(path):
        raise RuntimeError("Invalid data found when processing input")

    monkeypatch.setattr(T, "load_audio", broken)
    backend, _calls = fw_backend(FIRST_FW, [])
    backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None, srt=True)
    assert first_pass_only(tmp_path)
    assert "Invalid data" in one_line(capsys)


def test_fw_lazy_generator_error_keeps_the_first_pass(tmp_path, monkeypatch, capsys):
    env(monkeypatch)

    def boom():
        raise RuntimeError("out of memory")
        yield  # pragma: no cover

    backend, calls = fw_backend(FIRST_FW, [])
    first_transcribe = backend._model.transcribe

    def transcribe(audio, **kwargs):
        if "clip_timestamps" in kwargs:
            return boom(), SimpleNamespace(language="kk")
        return first_transcribe(audio, **kwargs)

    backend._model.transcribe = transcribe
    backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None, srt=True)
    assert first_pass_only(tmp_path)
    assert "out of memory" in one_line(capsys)


def test_low_disk_skips_the_second_pass_without_exiting(tmp_path, monkeypatch, capsys):
    env(monkeypatch, disk=0.5)
    backend, calls = fw_backend(FIRST_FW, [])
    backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None, srt=True)
    assert first_pass_only(tmp_path) and len(calls) == 1
    assert "free on disk" in one_line(capsys)


def test_system_exit_of_the_lock_or_disk_check_keeps_the_first_pass(tmp_path, monkeypatch, capsys):
    env(monkeypatch)

    def exits(windows, samples):
        raise SystemExit(2)

    first = [(0.0, 5.0, " a", [(" a", 0.0, 5.0, 0.9)])]
    assert T.second_pass(first, tmp_path / "clip.wav", exits, "clip") == first
    assert "Second pass stopped" in capsys.readouterr().out


@pytest.mark.parametrize("cancel", [KeyboardInterrupt, type("_CancelledByUser", (BaseException,), {})])
def test_cancel_goes_through(tmp_path, monkeypatch, cancel):
    env(monkeypatch)

    def cancelled(windows, samples):
        raise cancel()

    with pytest.raises(cancel):
        T.second_pass([(0.0, 5.0, " a", [(" a", 0.0, 5.0, 0.9)])], tmp_path / "clip.wav",
                      cancelled, "clip")


def test_round_line_names_gaps_and_seconds(tmp_path, monkeypatch, capsys):
    env(monkeypatch)
    backend, _calls = fw_backend(FIRST_FW, [[fw_seg(ladder(5, 25, "b"))]])
    backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "Second pass" in ln]
    assert lines == ["  Second pass, round 1: 1 gap(s) over 3 s, 20 s of speech to decode again"]


# --- mlx: the CLI stub ---

def mlx_word(text, start, end):
    return {"word": " " + text, "start": start, "end": end, "probability": 0.9}


def mlx_seg(words):
    return {"start": words[0]["start"], "end": words[-1]["end"],
            "text": "".join(w["word"] for w in words), "words": words}


def mlx_ladder(first, last, prefix, shift=0.0):
    return [mlx_word(f"{prefix}{i}", i + shift, i + 1 + shift) for i in range(first, last)]


FIRST_MLX = {"language": "kk", "segments": [mlx_seg(mlx_ladder(0, 5, "a")), mlx_seg(mlx_ladder(25, 30, "c"))]}


def run_mlx(tmp_path, monkeypatch, first, rounds, events=None, fail_second=None, prompt=None):
    """Runs MlxBackend.transcribe_file with the CLI stubbed. `rounds`: results of the clip calls
    in the time of the joined file. Returns the commands."""
    commands = []
    feed = iter(rounds)
    log = events if events is not None else []

    def fake_run(cmd, check):
        commands.append(cmd)
        log.append("run")
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        if "--clip-timestamps" in cmd:
            if fail_second:
                raise fail_second
            with wave.open(cmd[1]) as h:   # the joined file is there while the CLI runs
                commands[-1] = cmd + [f"frames={h.getnframes()}"]
            (out_dir / "windows.json").write_text(json.dumps(
                {"language": "kk", "segments": next(feed)}, ensure_ascii=False), encoding="utf-8")
        else:
            (out_dir / "clip.json").write_text(json.dumps(first, ensure_ascii=False), encoding="utf-8")

    @contextlib.contextmanager
    def lock(*a, **k):
        log.append("lock")
        try:
            yield
        finally:
            log.append("unlock")

    monkeypatch.setattr(T.subprocess, "run", fake_run)
    monkeypatch.setattr(T, "whisper_lock", lock)
    monkeypatch.setattr(T, "_require_disk", lambda: log.append("disk"))
    backend = T.MlxBackend("mlx_whisper_stub", "tiny")
    backend.initial_prompt = prompt
    backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None, srt=True)
    return commands


def mlx_env(monkeypatch, **kw):
    env(monkeypatch, **kw)
    monkeypatch.setattr(T, "_require_disk", lambda: None)


def test_mlx_gap_is_refilled_into_all_three_files(tmp_path, monkeypatch):
    mlx_env(monkeypatch)
    # the window 5-25 s is the joined file's 0-20 s; its words come back in that time
    commands = run_mlx(tmp_path, monkeypatch, FIRST_MLX, [[mlx_seg(mlx_ladder(0, 20, "b"))]])
    txt, srt, doc = files(tmp_path)
    assert "b10" in txt and any("b10" in c[2] for c in srt)
    words = {w["w"]: w["start"] for w in doc["words"]}
    assert words["b0"] == 5.0 and words["b10"] == 15.0 and len(words) == 30   # mapped back
    assert len(commands) == 2
    second = commands[1]
    assert second[second.index("--clip-timestamps") + 1] == "0.00,20.00"
    assert "frames=%d" % (20 * RATE) in second


def test_mlx_second_pass_gets_the_detected_language_and_the_prompt(tmp_path, monkeypatch):
    mlx_env(monkeypatch)
    first = dict(FIRST_MLX, language="ru")
    commands = run_mlx(tmp_path, monkeypatch, first, [[mlx_seg(mlx_ladder(0, 20, "b"))]],
                       prompt="Notion, PLI")
    for cmd in commands:
        assert cmd[cmd.index("--initial-prompt") + 1] == "Notion, PLI"
    assert "--language" not in commands[0]                       # the caller gave none
    assert commands[1][commands[1].index("--language") + 1] == "ru"   # the first pass detected it
    for flag in ("--condition-on-previous-text", "--compression-ratio-threshold", "--temperature",
                 "--word-timestamps", "--hallucination-silence-threshold", "--model"):
        assert commands[0][commands[0].index(flag) + 1] == commands[1][commands[1].index(flag) + 1]


def test_mlx_lock_and_disk_around_each_call(tmp_path, monkeypatch):
    mlx_env(monkeypatch)
    events: list[str] = []
    # two rounds: the second stub round adds a word so that the second one runs too
    rounds = [[mlx_seg([mlx_word("x", 1.0, 1.2)])], [mlx_seg([mlx_word("y", 1.0, 1.2)])]]
    run_mlx(tmp_path, monkeypatch, FIRST_MLX, rounds, events=events)
    # the first call: lock, run, unlock (its disk check is main()'s); each later one: disk, lock, run, unlock
    assert events == ["lock", "run", "unlock"] + ["disk", "lock", "run", "unlock"] * 2


def test_mlx_no_gap_no_second_call_and_the_same_bytes(tmp_path, monkeypatch):
    mlx_env(monkeypatch, seconds=5, speech=((0.0, 5.0),))
    first = {"language": "kk", "segments": [mlx_seg(mlx_ladder(0, 5, "a"))]}
    events: list[str] = []
    commands = run_mlx(tmp_path, monkeypatch, first, [], events=events)
    ref = tmp_path / "ref"
    ref.mkdir()
    T._write_transcript_files(ref, "clip", T._segments_from_mlx_json(first), "kk",
                              T.MlxBackend("x", "tiny").model, srt=True, mlx_cli_rules=True)
    assert len(commands) == 1 and events.count("run") == 1
    for name in ("clip.txt", "clip.srt", "clip.words.json"):
        assert (tmp_path / name).read_bytes() == (ref / name).read_bytes()


def test_mlx_at_most_two_rounds(tmp_path, monkeypatch):
    mlx_env(monkeypatch)
    rounds = [[mlx_seg([mlx_word("x", 1.0, 1.2)])], [mlx_seg([mlx_word("y", 1.0, 1.2)])],
              [mlx_seg([mlx_word("z", 1.0, 1.2)])]]
    commands = run_mlx(tmp_path, monkeypatch, FIRST_MLX, rounds)
    assert len(commands) == 3   # the first pass and two rounds


def test_mlx_cli_failure_keeps_the_first_pass(tmp_path, monkeypatch, capsys):
    mlx_env(monkeypatch)
    run_mlx(tmp_path, monkeypatch, FIRST_MLX, [],
            fail_second=subprocess.CalledProcessError(1, ["mlx_whisper"]))
    assert first_pass_only(tmp_path)
    assert "exited with code 1" in one_line(capsys)
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".whisper-")]


def test_mlx_lock_timeout_keeps_the_first_pass(tmp_path, monkeypatch, capsys):
    mlx_env(monkeypatch)
    log: list[str] = []

    def fake_run(cmd, check):
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        (out_dir / "clip.json").write_text(json.dumps(FIRST_MLX, ensure_ascii=False), encoding="utf-8")

    @contextlib.contextmanager
    def lock(*a, **k):
        if log:
            raise SystemExit(2)     # what whisper_lock does when the timeout runs out
        log.append("first")
        yield

    monkeypatch.setattr(T.subprocess, "run", fake_run)
    monkeypatch.setattr(T, "whisper_lock", lock)
    T.MlxBackend("mlx_whisper_stub", "tiny").transcribe_file(tmp_path / "clip.wav", tmp_path, None, srt=True)
    assert first_pass_only(tmp_path)
    assert "Second pass stopped" in one_line(capsys)


def test_mlx_low_disk_keeps_the_first_pass_and_does_not_exit(tmp_path, monkeypatch, capsys):
    mlx_env(monkeypatch, disk=0.5)
    commands = run_mlx(tmp_path, monkeypatch, FIRST_MLX, [])
    assert first_pass_only(tmp_path) and len(commands) == 1
    assert "free on disk" in one_line(capsys)


def test_mlx_require_disk_exit_between_rounds_keeps_the_first_pass(tmp_path, monkeypatch, capsys):
    mlx_env(monkeypatch)

    def run_with_disk_exit(*args, **kwargs):
        raise SystemExit(3)

    monkeypatch.setattr(T, "_require_disk", run_with_disk_exit)
    backend = T.MlxBackend("mlx_whisper_stub", "tiny")
    (tmp_path / "w").mkdir()
    first = [(0.0, 5.0, " a", [(" a", 0.0, 5.0, 0.9)]), (25.0, 30.0, " c", [(" c", 25.0, 30.0, 0.9)])]
    out = T.second_pass(first, tmp_path / "clip.wav",
                        lambda windows, samples: backend._decode_windows(windows, samples, tmp_path / "w", "kk"),
                        "clip")
    assert out == first and "Second pass stopped" in capsys.readouterr().out


# --- the merge: an edge start, a gap inside one segment, nothing to add ---

def _seg(*pairs, end=None):
    """A first-pass segment (start, end, text, words) of (text, start, end) words."""
    words = [(" " + t, s, e, 0.9) for t, s, e in pairs]
    return (pairs[0][1], end if end is not None else pairs[-1][2], "".join(w[0] for w in words), words)


def test_segment_starting_on_the_right_edge_is_dropped_but_flat_words_inside_stay():
    first = [_seg(("a", 0.0, 5.0)), _seg(("c", 25.0, 30.0))]
    second = [_seg(("x", 5.0, 25.0)), _seg(("y", 25.0, 25.5)),
              _seg(("p", 6.0, 6.0), ("q", 6.0, 6.0), ("r", 6.0, 7.0))]
    out = T.merge_second_pass(first, second, [(5.0, 25.0)], 30.0)
    assert sorted(s[2] for s in out) == [" a", " c", " p q r", " x"]
    assert not [s for s in out if s[2] == " y"] and all(s[1] > s[0] for s in out)
    assert [w[1:3] for w in [s for s in out if s[2] == " p q r"][0][3]] == [(6.0, 6.0), (6.0, 6.0), (6.0, 7.0)]


def test_nothing_to_add_leaves_the_first_pass_untouched():
    one = _seg(("a", 0.0, 5.0), ("b", 25.0, 30.0), end=30.0)
    first = [one]
    assert T.merge_second_pass(first, [], [(5.0, 25.0)], 30.0) == first
    assert T.merge_second_pass(first, [_seg(("y", 25.0, 25.5))], [(5.0, 25.0)], 30.0)[0] is one
    assert T.merge_second_pass(first, [_seg(("x", 40.0, 41.0))], [(5.0, 25.0)], 60.0)[0] is one


@pytest.mark.usefixtures("words_hold_their_span")
def test_a_gap_inside_one_segment_splits_it_by_words():
    one = _seg(("a", 0.0, 5.0), ("b", 25.0, 30.0))
    out = T.merge_second_pass([one], [_seg(("x", 5.0, 25.0))], [(5.0, 25.0)], 30.0)
    assert [(s[0], s[1], s[2]) for s in out] == [(0.0, 5.0, " a"), (5.0, 25.0, " x"), (25.0, 30.0, " b")]
    assert [w[0] for s in out for w in s[3]] == [" a", " x", " b"]


def _looped():
    ws = [(" a", 0.0, 0.5, 0.9), (" b", 0.5, 1.0, 0.9)]
    ws += [(" la", 1.0 + i * 0.3, 1.3 + i * 0.3, 0.9) for i in range(8)]
    ws += [(" c", 20.0, 20.5, 0.9), (" d", 20.5, 21.0, 0.9)]
    return (0.0, 21.0, "".join(w[0] for w in ws), ws)


def test_a_loop_in_a_split_segment_is_logged_once(capsys):
    one = _looped()
    T._trim_segment(one, "s")
    want = capsys.readouterr().out
    assert want.count("Loop trimmed") == 1
    out = T.merge_second_pass([one], [_seg(("x", 5.0, 15.0))], [(5.0, 15.0)], 30.0, "s")
    assert len(out) == 3
    printed = capsys.readouterr().out
    for s in out:
        T._trim_segment(s, "s")                      # the writing sees no loop in the parts
    assert printed + capsys.readouterr().out == want


def test_a_loop_in_a_segment_kept_as_it_is_is_logged_once_by_the_writing(capsys):
    one = _looped()
    out = T.merge_second_pass([one], [_seg(("x", 40.0, 41.0))], [(5.0, 15.0)], 60.0, "s")
    assert out[0] is one and capsys.readouterr().out == ""
    T._trim_segment(out[0], "s")
    assert capsys.readouterr().out.count("Loop trimmed") == 1


def test_a_word_of_no_length_before_the_window_is_not_a_cue_of_its_own():
    one = (0.0, 21.0, " a b", [(" a", 0.0, 0.0, 0.9), (" b", 20.0, 21.0, 0.9)])
    out = T.merge_second_pass([one], [_seg(("x", 5.0, 6.0))], [(0.0, 20.0)], 30.0)
    assert all(s[1] > s[0] for s in out)
    assert sorted(w[0] for s in out for w in s[3]) == [" a", " b", " x"]
    assert all(p[1] <= n[0] for p, n in zip(out, out[1:]))


def test_the_marks_of_split_parts_come_from_their_words():
    one = (0.0, 2.0, " a b", [(" a", 0.0, 1.0, 0.9), (" b", 20.0, 21.0, 0.9)])
    out = T.merge_second_pass([one], [_seg(("x", 5.0, 6.0))], [(5.0, 15.0)], 30.0)
    assert [(s[0], s[1]) for s in out] == [(0.0, 1.0), (5.0, 6.0), (20.0, 21.0)]


@pytest.mark.usefixtures("words_hold_their_span")
def test_marks_reaching_into_the_window_are_pulled_to_their_words():
    first = [_seg(("a", 0.0, 5.0), end=7.0), _seg(("c", 25.0, 30.0)), ]
    first[1] = (22.0,) + first[1][1:]
    out = T.merge_second_pass(first, [_seg(("x", 5.0, 25.0))], [(5.0, 25.0)], 30.0)
    assert [(s[0], s[1]) for s in out] == [(0.0, 5.0), (5.0, 25.0), (25.0, 30.0)]


def test_a_segment_without_words_keeps_the_mark_rule():
    first = [(0.0, 6.0, " a", []), (25.0, 30.0, " c", [])]
    out = T.merge_second_pass(first, [_seg(("x", 5.0, 25.0))], [(5.0, 25.0)], 30.0)
    assert [(s[0], s[1], s[2]) for s in out] == [(0.0, 6.0, " a"), (6.0, 25.0, " x"), (25.0, 30.0, " c")]


# --- three files, both engines: one first-pass segment with the gap inside it ---

def _check_three_files(tmp_path):
    txt, srt, doc = files(tmp_path)
    expected = [f"a{i}" for i in range(0, 5)] + [f"b{i}" for i in range(5, 25)] + [f"c{i}" for i in range(25, 30)]
    assert txt.split() == expected                                   # order, nothing lost
    words = doc["words"]
    assert [w["w"] for w in words] == expected
    assert all(p["end"] <= n["start"] + 1e-9 for p, n in zip(words, words[1:]))   # no overlaps
    assert all(c[0] <= c[1] for c in srt)
    assert all(p[1] <= n[0] + 1e-9 for p, n in zip(srt, srt[1:]))
    assert " ".join(c[2] for c in srt).split() == expected
    segs = doc["segments"]
    assert all(p["end"] <= n["start"] + 1e-9 for p, n in zip(segs, segs[1:]))


def test_fw_gap_inside_one_segment_keeps_every_word_in_order(tmp_path, monkeypatch):
    env(monkeypatch)
    first = [fw_seg(ladder(0, 5, "a") + ladder(25, 30, "c"))]
    backend, calls = fw_backend(first, [[fw_seg(ladder(5, 25, "b"))]])
    backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None, srt=True)
    assert len(calls) == 2
    _check_three_files(tmp_path)


def test_mlx_gap_inside_one_segment_keeps_every_word_in_order(tmp_path, monkeypatch):
    mlx_env(monkeypatch)
    one = {"language": "kk", "segments": [mlx_seg(mlx_ladder(0, 5, "a") + mlx_ladder(25, 30, "c"))]}
    run_mlx(tmp_path, monkeypatch, one, [[mlx_seg([mlx_word(f"b{i + 5}", i, i + 1) for i in range(20)])]])
    _check_three_files(tmp_path)


# --- a broken or missing windows.json, a killed CLI: the first pass stays ---

def _mlx_second_writes(tmp_path, monkeypatch, write):
    """The first call writes clip.json, a clip call runs `write(out_dir)` (or raises)."""
    mlx_env(monkeypatch)

    def fake_run(cmd, check):
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        if "--clip-timestamps" in cmd:
            write(out_dir)
        else:
            (out_dir / "clip.json").write_text(json.dumps(FIRST_MLX, ensure_ascii=False), encoding="utf-8")

    monkeypatch.setattr(T.subprocess, "run", fake_run)
    monkeypatch.setattr(T, "whisper_lock", lambda *a, **k: contextlib.nullcontext())
    T.MlxBackend("mlx_whisper_stub", "tiny").transcribe_file(tmp_path / "clip.wav", tmp_path, None, srt=True)


def test_mlx_broken_windows_json_keeps_the_first_pass(tmp_path, monkeypatch, capsys):
    _mlx_second_writes(tmp_path, monkeypatch, lambda d: (d / "windows.json").write_text("{broken", encoding="utf-8"))
    assert first_pass_only(tmp_path)
    one_line(capsys)


def test_mlx_missing_windows_json_keeps_the_first_pass(tmp_path, monkeypatch, capsys):
    _mlx_second_writes(tmp_path, monkeypatch, lambda d: None)
    assert first_pass_only(tmp_path)
    one_line(capsys)


def test_mlx_killed_cli_keeps_the_first_pass(tmp_path, monkeypatch, capsys):
    mlx_env(monkeypatch)
    run_mlx(tmp_path, monkeypatch, FIRST_MLX, [],
            fail_second=subprocess.CalledProcessError(-9, ["mlx_whisper"]))
    assert first_pass_only(tmp_path)
    assert "exited with code -9" in one_line(capsys)


# --- one rule for the search of gaps and for the writing: a loop is cut inside a segment ---

def _run_loop_case(tmp_path, monkeypatch, engine, groups, found):
    """`groups`: the first-pass segments as lists of (text, start, end); `found`: the words of the
    second pass per window, in the time of the original audio. Returns the written files."""
    env(monkeypatch)
    if engine == "fw":
        first = [fw_seg([fw_word(t, a, b) for t, a, b in g]) for g in groups]
        backend, _calls = fw_backend(first, [[fw_seg([fw_word(t, a, b) for t, a, b in w]) for w in found], []])
        backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None, srt=True)
    else:
        mlx_env(monkeypatch)
        first = {"language": "kk", "segments": [mlx_seg([mlx_word(t, a, b) for t, a, b in g]) for g in groups]}
        marks, _ = T.plan_cut([(w[0][1], w[-1][2]) for w in found])
        joined = [mlx_seg([mlx_word(t, a - m[2] + m[0], b - m[2] + m[0]) for t, a, b in w])
                  for w, m in zip(found, marks)]
        run_mlx(tmp_path, monkeypatch, first, [joined, []])

    return files(tmp_path)


@pytest.mark.parametrize("engine", ["fw", "mlx"])
def test_loop_over_two_segments_keeps_the_speech_under_it_once(tmp_path, monkeypatch, engine):
    # 5-13 s and 13-25 s are loops of 8 and 12 repeats: each is cut to one word where it is written,
    # so what is left under them is a gap; the speech found there goes in once, with a length
    loop_a = [("қазақстан", float(i), float(i + 1)) for i in range(5, 13)]
    loop_b = [("қазақстан", float(i), float(i + 1)) for i in range(13, 25)]
    groups = [[(f"a{i}", float(i), float(i + 1)) for i in range(5)], loop_a, loop_b,
              [(f"c{i}", float(i), float(i + 1)) for i in range(25, 30)]]
    found = [[(f"r{i}", float(i), float(i + 1)) for i in range(6, 13)],
             [(f"r{i}", float(i), float(i + 1)) for i in range(14, 25)]]
    txt, _srt, doc = _run_loop_case(tmp_path, monkeypatch, engine, groups, found)
    tokens = txt.split()
    for i in list(range(6, 13)) + list(range(14, 25)):
        assert tokens.count(f"r{i}") == 1, f"r{i}"          # nothing lost, nothing twice
    assert tokens.count("қазақстан") == 2                   # one of each loop, as the writing cuts it
    assert all(w["end"] > w["start"] for w in doc["words"])  # no word the clamp flattened
    assert [w["w"] for w in doc["words"]] == tokens
    starts = [w["start"] for w in doc["words"]]
    assert starts == sorted(starts)
    assert all(p["end"] <= n["start"] + 1e-9 for p, n in zip(doc["words"], doc["words"][1:]))


@pytest.mark.parametrize("engine", ["fw", "mlx"])
def test_four_calls_in_four_segments_are_speech_and_get_no_fifth(tmp_path, monkeypatch, engine):
    env(monkeypatch, seconds=8, speech=((0.0, 8.0),))
    marks = [(0.0, 0.5), (2.0, 2.5), (4.0, 4.5), (6.0, 6.5)]
    if engine == "fw":
        backend, calls = fw_backend([fw_seg([fw_word("Алло.", a, b)]) for a, b in marks],
                                    [[fw_seg([fw_word("Алло.", 7.42, 7.5)])]])
        backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None, srt=True)
        assert len(calls) == 1                                # no gap: no second call
    else:
        first = {"language": "kk", "segments": [mlx_seg([mlx_word("Алло.", a, b)]) for a, b in marks]}
        commands = run_mlx(tmp_path, monkeypatch, first, [[mlx_seg([mlx_word("Алло.", 7.42, 7.5)])]])
        assert len(commands) == 1
    txt, _srt, doc = files(tmp_path)
    assert txt.count("Алло.") == 4 and len(doc["words"]) == 4


def test_loop_with_one_repeat_per_segment_is_kept_and_its_gap_is_not_refilled(tmp_path, monkeypatch):
    # the known limit: the rule cuts inside a segment, so a series of one repeat per segment is
    # neither cut nor seen as a gap
    env(monkeypatch)
    loop = [fw_seg([fw_word("қазақстан", float(i), float(i + 1))]) for i in range(5, 25)]
    backend, calls = fw_backend([fw_seg(ladder(0, 5, "a"))] + loop + [fw_seg(ladder(25, 30, "c"))], [])
    backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None)
    assert len(calls) == 1
    assert (tmp_path / "clip.txt").read_text(encoding="utf-8").count("қазақстан") == 20


# --- the mlx second pass: a short wait for the lock, the first pass's decoder ---

def test_mlx_second_pass_waits_for_the_lock_briefly_the_first_pass_as_long_as_before(tmp_path, monkeypatch):
    mlx_env(monkeypatch)
    timeouts = []

    @contextlib.contextmanager
    def lock(*a, **k):
        timeouts.append((a, k))
        yield

    def fake_run(cmd, check):
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        if "--clip-timestamps" in cmd:
            (out_dir / "windows.json").write_text(json.dumps({"language": "kk", "segments": []}), encoding="utf-8")
        else:
            (out_dir / "clip.json").write_text(json.dumps(FIRST_MLX, ensure_ascii=False), encoding="utf-8")

    monkeypatch.setattr(T.subprocess, "run", fake_run)
    monkeypatch.setattr(T, "whisper_lock", lock)
    T.MlxBackend("mlx_whisper_stub", "tiny").transcribe_file(tmp_path / "clip.wav", tmp_path, None)
    assert T.SECOND_PASS_LOCK_TIMEOUT == 120
    assert timeouts == [((), {}), ((120,), {})]    # the first call: the default (an hour); the second: 120 s


def test_mlx_second_pass_decodes_with_ffmpeg_and_fw_with_pyav(tmp_path, monkeypatch):
    mlx_env(monkeypatch)
    used = []
    monkeypatch.setattr(T, "load_audio", lambda p: used.append("pyav") or np.zeros(RATE * 30, dtype="float32"))
    monkeypatch.setattr(T, "load_audio_ffmpeg", lambda p: used.append("ffmpeg") or np.zeros(RATE * 30, dtype="float32"))
    run_mlx(tmp_path, monkeypatch, FIRST_MLX, [[]])
    assert used == ["ffmpeg"]
    used.clear()
    backend, _calls = fw_backend(FIRST_FW, [[]])
    backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None)
    assert used == ["pyav"]


def test_mlx_ffmpeg_failure_is_a_second_pass_failure_the_first_pass_stays(tmp_path, monkeypatch, capsys):
    mlx_env(monkeypatch)

    def broken(path):
        raise RuntimeError("ffmpeg could not decode the audio: Invalid data")

    monkeypatch.setattr(T, "load_audio_ffmpeg", broken)
    commands = run_mlx(tmp_path, monkeypatch, FIRST_MLX, [])
    assert first_pass_only(tmp_path) and len(commands) == 1
    assert "ffmpeg could not decode" in one_line(capsys)


def test_load_audio_ffmpeg_runs_the_command_of_mlx_whisper_and_reports_a_failure(monkeypatch):
    seen = []

    def fake_run(cmd, capture_output, check):
        seen.append(cmd)
        return SimpleNamespace(stdout=np.array([0, 16384, -32768], dtype="<i2").tobytes())

    monkeypatch.setattr(T.subprocess, "run", fake_run)
    out = T.load_audio_ffmpeg(Path("x.mkv"))
    assert out.dtype == np.float32 and out.tolist() == [0.0, 0.5, -1.0]
    assert seen[0] == ["ffmpeg", "-nostdin", "-i", "x.mkv", "-threads", "0", "-f", "s16le", "-ac", "1",
                       "-acodec", "pcm_s16le", "-ar", "16000", "-"]

    def failing(cmd, capture_output, check):
        raise subprocess.CalledProcessError(1, cmd, stderr=b"moov atom not found")

    monkeypatch.setattr(T.subprocess, "run", failing)
    with pytest.raises(RuntimeError, match="moov atom not found"):
        T.load_audio_ffmpeg(Path("x.mkv"))


# --- a word Whisper stretched over speech it skipped: the speech behind it is decoded again ---

def test_merge_cuts_a_stretched_word_to_make_room_for_what_is_added():
    first = [_seg(("a", 0.0, 1.0), ("q", 1.0, 14.0)), _seg(("c", 14.0, 15.0))]
    out = T.merge_second_pass(first, [_seg(("x", 3.0, 8.0), ("y", 8.0, 13.5))], [(3.0, 14.0)], 15.0)
    assert [(s[0], s[1], s[2]) for s in out] == [(0.0, 3.0, " a q"), (3.0, 13.5, " x y"), (14.0, 15.0, " c")]
    assert [w[1:3] for w in out[0][3]] == [(0.0, 1.0), (1.0, 3.0)]   # q held to 1.0 + 2.0


def test_a_stretched_word_nothing_is_added_behind_is_kept_as_it_was():
    stretched = _seg(("a", 0.0, 1.0), ("q", 1.0, 14.0))
    other = _seg(("c", 20.0, 21.0))
    out = T.merge_second_pass([stretched, other], [_seg(("x", 22.0, 23.0))], [(21.5, 30.0)], 30.0)
    assert out[0] is stretched


def test_fw_speech_under_a_stretched_word_is_refilled(tmp_path, monkeypatch):
    env(monkeypatch)
    first = [fw_seg(ladder(0, 5, "a") + [fw_word("q", 5.0, 25.0)] + ladder(25, 30, "c"))]
    backend, calls = fw_backend(first, [[fw_seg(ladder(7, 25, "b"))]])
    backend.transcribe_file(tmp_path / "clip.wav", tmp_path, None, srt=True)
    assert len(calls) == 2 and calls[1][1]["clip_timestamps"] == [7.0, 25.0]
    txt, srt, doc = files(tmp_path)
    words = doc["words"]
    assert [x["w"] for x in words] == ([f"a{i}" for i in range(5)] + ["q"] + [f"b{i}" for i in range(7, 25)]
                                       + [f"c{i}" for i in range(25, 30)])
    assert [(x["start"], x["end"]) for x in words if x["w"] == "q"] == [(5.0, 7.0)]
    assert all(p["end"] <= n["start"] + 1e-9 for p, n in zip(words, words[1:]))
    assert all(p[1] <= n[0] + 1e-9 for p, n in zip(srt, srt[1:])) and "b10" in txt
