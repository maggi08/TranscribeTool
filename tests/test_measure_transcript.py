"""Fast tests (no model): the metric functions of tools/measure_transcript.py on synthetic words."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import measure_transcript as M  # noqa: E402
import transcribe as T  # noqa: E402  (tools/ puts the repo root on sys.path)


def w(text, start, end):
    return {"w": text, "start": start, "end": end, "p": 0.9}


def test_full_coverage_and_no_gaps():
    speech = [(0.0, 4.0)]
    words = [w("а", 0.0, 2.0), w("б", 2.0, 4.0)]
    assert M.coverage(speech, words) == 1.0
    assert T.find_gaps(speech, words, 4.0) == []


def test_tolerance_half_second():
    # one word at 1.0-2.0 covers speech 0.5-2.5 of 0-10 -> 2 s of 10
    assert abs(M.coverage([(0.0, 10.0)], [w("а", 1.0, 2.0)]) - 0.2) < 1e-9


@pytest.mark.usefixtures("words_hold_their_span")
def test_gap_longer_than_three_seconds_found():
    speech = [(0.0, 20.0)]
    words = [w("а", 0.0, 5.0), w("б", 12.0, 20.0)]
    gaps = T.find_gaps(speech, words, 20.0)
    assert gaps == [(5.0, 12.0)]


@pytest.mark.usefixtures("words_hold_their_span")
def test_gap_of_exactly_three_seconds_is_not_a_gap():
    speech = [(0.0, 10.0)]
    words = [w("а", 0.0, 3.5), w("б", 7.5, 10.0)]  # uncovered 4.0-7.0 = 3.0 s
    assert T.find_gaps(speech, words, 10.0) == []


def test_silence_without_words_is_not_a_gap():
    speech = [(0.0, 2.0), (30.0, 32.0)]
    words = [w("а", 0.0, 2.0), w("б", 30.0, 32.0)]
    assert T.find_gaps(speech, words, 40.0) == []
    assert M.coverage(speech, words) == 1.0


def test_gap_spans_short_pauses_between_vad_spans():
    speech = [(0.0, 1.0), (10.0, 12.0), (12.5, 14.0), (20.0, 21.0)]
    words = [w("а", 0.0, 1.0), w("б", 20.0, 21.0)]
    assert T.find_gaps(speech, words, 21.0) == [(1.0, 20.0)]


def test_longest_run_folds_case_and_punctuation():
    words = [w("Мен", 0, 1)] + [w(t, i + 1, i + 2) for i, t in
                                enumerate(["Қазақстан", "қазақстан,", "Қазақстан.", "қазақстан"])] + [w("бар", 6, 7)]
    assert M.longest_run(words) == ("қазақстан", 4, 1)


def test_longest_run_empty():
    assert M.longest_run([])[1] == 0


def test_high_compression_segments():
    segs = [{"start": 0, "end": 1, "compression_ratio": 1.2},
            {"start": 1, "end": 2, "compression_ratio": 3.1}, {"start": 2, "end": 3}]
    assert M.high_compression(segs) == [segs[1]]


def tw(text, start, end):
    """A word as transcribe.py carries it: (word with its leading space, start, end, probability)."""
    return (" " + text, start, end, 0.9)


def tseg(words, text=None):
    return (words[0][1], words[-1][2], text if text is not None else "".join(x[0] for x in words),
            words)


def test_merge_second_pass_keeps_only_gap_segments():
    first = [tseg([tw("а", 0.0, 2.0)])]
    second = [tseg([tw("б", 0.5, 1.0)]), tseg([tw("в", 10.2, 12.0)])]
    merged = T.merge_second_pass(first, second, [(10.0, 13.0)])
    assert [s[0] for s in merged] == [0.0, 10.2]


def test_segments_with_words_keeps_each_word_once():
    doc = {"segments": [{"start": 0.0, "end": 5.0}, {"start": 4.0, "end": 9.0}],
           "words": [w("а", 1.0, 2.0), w("б", 4.5, 5.0), w("в", 6.0, 7.0)]}
    segs = M.segments_with_words(doc)
    assert sum(len(s["words"]) for s in segs) == 3


# --- words outside speech, rows, two-pass configurations (stubs, no model) ---

def test_words_outside_speech_counts_text_on_silence():
    speech = [(10.0, 12.0)]
    words = [w("а", 9.6, 9.9),    # within 0.5 s of speech
             w("б", 11.0, 11.5),  # inside
             w("в", 20.0, 21.0),  # on silence
             w("г", 0.0, 1.0)]    # on silence
    assert M.words_outside_speech(speech, words) == 2


def test_words_outside_speech_partial_overlap_is_inside():
    assert M.words_outside_speech([(10.0, 12.0)], [w("а", 12.2, 14.0)]) == 0


def test_words_outside_speech_without_speech_counts_every_word():
    assert M.words_outside_speech([], [w("а", 0.0, 1.0), w("б", 5.0, 6.0)]) == 2


def test_compute_metrics_old_doc_fills_outside():
    doc = {"words": [w("а", 0.0, 1.0), w("б", 30.0, 31.0)],
           "segments": [{"start": 0.0, "end": 1.0, "text": "а"}]}  # no compression_ratio
    m = M.compute_metrics([(0.0, 1.0)], doc, 40.0)
    assert m.outside == 1 and m.has_cr is False


def test_format_row_cells_match_table_head():
    cells = M.TABLE_HEAD.split("\n")[0].count("|")
    m = M.compute_metrics([(0.0, 1.0)], {"words": [w("а", 5.0, 6.0)], "segments": []}, 10.0)
    assert M.format_row("G", "fw", Path("kk-x.m4a"), m, 10.0).count("|") == cells
    assert M.format_row("B", "mlx", Path("kk-x.m4a"), None, None).count("|") == cells


def test_two_pass_bases():
    assert M.TWO_PASS_BASE == {"F": "A", "G": "C", "H": "A", "I": "A"}
    assert "G" in M.CONFIGS


def _run_cell(monkeypatch, tmp_path, config, results, words, speech=((0.0, 30.0),)):
    calls = []

    def fake_mlx(audio, model, language, cfg, clips):
        calls.append((cfg, clips))
        return [{"start": 20.0, "end": 22.0, "text": "x", "compression_ratio": None,
                 "words": [w("x", 20.0, 22.0)]}]

    monkeypatch.setattr(M, "run_mlx", fake_mlx)
    clock = iter(range(0, 1000, 5))  # each monotonic() call advances 5 s
    monkeypatch.setattr(M.time, "monotonic", lambda: float(next(clock)))
    M.run_cell("mlx", config, Path("kk-s.m4a"), "kk", "m", list(speech), [0] * (16000 * 30),
               None, tmp_path, results)
    return calls, results[(config, "mlx")]


def _base_doc(words, elapsed):
    seg = {"start": 0.0, "end": 5.0, "text": "a", "compression_ratio": None}
    return {"words": words, "segments": [seg], "elapsed_s": elapsed}


@pytest.mark.usefixtures("words_hold_their_span")
def test_run_cell_f_and_g_second_pass_uses_base_letter_over_gaps(monkeypatch, tmp_path):
    for config, base in (("F", "A"), ("G", "C")):
        results = {(base, "mlx"): _base_doc([w("a", 0.0, 5.0)], 100.0)}
        calls, doc = _run_cell(monkeypatch, tmp_path, config, results, None)
        assert calls == [(base, [(5.0, 30.0)])]  # base reused, only the second pass ran
        assert doc["second_pass_windows"] == [5.0, 30.0]
        assert any(x["w"] == "x" for x in doc["words"])
        assert doc["elapsed_s"] > 100.0  # base elapsed + second pass


def test_run_cell_without_base_runs_it_then_second_pass(monkeypatch, tmp_path):
    calls, doc = _run_cell(monkeypatch, tmp_path, "G", {}, None)
    assert [c[0] for c in calls][0] == "C" and calls[0][1] is None
    assert doc["config"] == "G"


@pytest.mark.usefixtures("words_hold_their_span")
def test_run_cell_no_gaps_skips_second_pass(monkeypatch, tmp_path):
    results = {("C", "mlx"): _base_doc([w("a", 0.0, 30.0)], 100.0)}
    calls, doc = _run_cell(monkeypatch, tmp_path, "G", results, None)
    assert calls == []
    assert doc["second_pass_windows"] == []
    assert doc["elapsed_s"] >= 100.0


def _stub_matrix(monkeypatch, calls):
    monkeypatch.setattr(T, "load_audio", lambda p: [0] * (16000 * 30))
    monkeypatch.setattr(T, "vad_speech", lambda a: [(0.0, 30.0)])
    monkeypatch.setattr(M.T, "resolve_model", lambda *a, **k: ("m", None))
    monkeypatch.setattr(M.T, "_resolve_mlx_model", lambda n: n)

    def fake_mlx(audio, model, language, cfg, clips):
        calls.append((cfg, clips))
        return [{"start": 20.0, "end": 22.0, "text": "x", "compression_ratio": None,
                 "words": [w("x", 20.0, 22.0)]}]

    monkeypatch.setattr(M, "run_mlx", fake_mlx)


def _matrix_args(tmp_path, configs, resume):
    return M.build_parser().parse_args(
        ["matrix", "--samples", "kk-s.m4a", "--configs", configs, "--backends", "mlx",
         "--out", str(tmp_path)] + (["--resume"] if resume else []))


@pytest.mark.usefixtures("words_hold_their_span")
def test_matrix_resume_reuses_base_not_in_configs(monkeypatch, tmp_path):
    import json
    calls = []
    _stub_matrix(monkeypatch, calls)
    (tmp_path / "C-mlx-kk-s.words.json").write_text(
        json.dumps(_base_doc([w("a", 0.0, 5.0)], 50.0)), encoding="utf-8")
    assert M.cmd_matrix(_matrix_args(tmp_path, "G", True)) == 0
    assert calls == [("C", [(5.0, 30.0)])]
    assert (tmp_path / "G-mlx-kk-s.words.json").exists()


def test_matrix_runs_base_before_two_pass_config(monkeypatch, tmp_path):
    calls = []
    _stub_matrix(monkeypatch, calls)
    assert M.cmd_matrix(_matrix_args(tmp_path, "G,F,C,A", False)) == 0
    order = [c[0] for c in calls if c[1] is None]
    assert order == ["A", "C"]  # F and G did not rerun their bases


# --- fix round 2: lock, hallucination filter, disk, best_of, phrase repeat ---

def _fw_stub(monkeypatch, tmp_path, events, resumed=()):
    import contextlib
    import json
    import sys as _sys
    import types

    @contextlib.contextmanager
    def lock():
        events.append("lock")
        try:
            yield
        finally:
            events.append("unlock")

    class FakeModel:
        def __init__(self, *a, **k):
            events.append("load")

        def __del__(self):
            events.append("release")

    fake = types.ModuleType("faster_whisper")
    fake.WhisperModel = FakeModel
    monkeypatch.setitem(_sys.modules, "faster_whisper", fake)
    monkeypatch.setattr(T, "load_audio", lambda p: [0] * (16000 * 30))
    monkeypatch.setattr(T, "vad_speech", lambda a: [(0.0, 30.0)])
    monkeypatch.setattr(M.T, "resolve_model", lambda *a, **k: ("m", None))
    monkeypatch.setattr(M.T, "_resolve_fw_model", lambda n: n)
    monkeypatch.setattr(M.T, "whisper_lock", lock)
    monkeypatch.setattr(M.T, "_require_disk", lambda: events.append("disk"))

    def fake_cell(backend, config, sample, language, label, speech, audio, model, out_dir, results):
        events.append(f"cell {config}")
        results[(config, backend)] = {"words": [w("a", 0.0, 30.0)], "segments": [], "elapsed_s": 1.0}

    monkeypatch.setattr(M, "run_cell", fake_cell)
    for c in resumed:
        (tmp_path / f"{c}-fw-kk-s.words.json").write_text(
            json.dumps({"words": [w("a", 0.0, 30.0)], "segments": []}), encoding="utf-8")


def _fw_args(tmp_path, configs, resume):
    return M.build_parser().parse_args(
        ["matrix", "--samples", "kk-s.m4a", "--configs", configs, "--backends", "fw",
         "--out", str(tmp_path)] + (["--resume"] if resume else []))


def test_fw_one_lock_per_sample_order_and_release(monkeypatch, tmp_path):
    events: list = []
    _fw_stub(monkeypatch, tmp_path, events)
    assert M.cmd_matrix(_fw_args(tmp_path, "A,C", False)) == 0
    assert events == ["lock", "disk", "load", "disk", "cell A", "disk", "cell C", "release", "unlock"]


def test_fw_no_lock_and_no_model_when_all_resumed(monkeypatch, tmp_path):
    events: list = []
    _fw_stub(monkeypatch, tmp_path, events, resumed=("A", "C"))
    assert M.cmd_matrix(_fw_args(tmp_path, "A,C", True)) == 0
    assert events == []


def test_drop_hallucinations_removes_segment_and_its_words_idempotently():
    doc = {"words": [w("а", 0.0, 1.0), w("Thanks", 5.0, 6.0), w("б", 9.0, 10.0)],
           "segments": [{"start": 0.0, "end": 2.0, "text": "а"},
                        {"start": 5.0, "end": 7.0, "text": "Thanks for watching!"},
                        {"start": 9.0, "end": 11.0, "text": "б"}]}
    assert M.T.is_hallucination("Thanks for watching!")
    out = M.drop_hallucinations(doc)
    assert [x["w"] for x in out["words"]] == ["а", "б"] and len(out["segments"]) == 2
    assert M.drop_hallucinations(out) == out
    clean = {"words": [w("а", 0.0, 1.0)], "segments": [{"start": 0.0, "end": 2.0, "text": "а"}]}
    assert M.drop_hallucinations(clean) is clean


def test_doc_from_segments_drops_hallucinated_segment():
    segs = [{"start": 0.0, "end": 1.0, "text": "а", "words": [w("а", 0.0, 1.0)]},
            {"start": 2.0, "end": 3.0, "text": "Thanks for watching!", "words": [w("T", 2.0, 3.0)]}]
    doc = M.doc_from_segments("kk", "m", segs)
    assert len(doc["words"]) == 1 and len(doc["segments"]) == 1


def test_mlx_config_e_passes_best_of_five(monkeypatch, tmp_path):
    import sys as _sys
    import types
    seen = {}
    fake = types.ModuleType("mlx_whisper")
    fake.transcribe = lambda *a, **k: seen.update(k) or {"segments": []}
    monkeypatch.setitem(_sys.modules, "mlx_whisper", fake)
    M._mlx_run_main(["a.m4a", "m", "kk", str(tmp_path / "o.json")])
    assert seen["best_of"] == 5


def _ws(text):
    return [w(t, i, i + 0.5) for i, t in enumerate(text.split())]


def test_phrase_repeat_two_word_loop():
    words = _ws("мен бар Қазақстан айтқандағы қазақстан, Айтқандағы қазақстан айтқандағы соң")
    assert M.longest_phrase_repeat(words) == ("қазақстан айтқандағы", 3, 2)


def test_phrase_repeat_one_word_run_not_reported():
    assert M.longest_phrase_repeat(_ws("а а а а а б")) == ("", 0, 0.0)


def test_phrase_repeat_smallest_period_wins_and_needs_two():
    assert M.longest_phrase_repeat(_ws("а б а б а б а б"))[:2] == ("а б", 4)
    assert M.longest_phrase_repeat(_ws("а б в г д"))[1] == 0
    assert M.longest_phrase_repeat([])[1] == 0


def test_phrase_column_in_row_and_head():
    m = M.compute_metrics([(0.0, 9.0)], {"words": _ws("а б а б"), "segments": []}, 10.0)
    assert "а б ×2" in M.format_row("F", "mlx", Path("kk-x.m4a"), m, 1.0)
    assert M.TABLE_HEAD.split("\n")[0].split("|")[7].strip() == "Повтор фразы"


# --- fix round 3: mlx cut-and-join, loop collapse, config H ---

def test_plan_cut_windows_are_contiguous_on_the_frame_grid():
    marks, slices = T.plan_cut([(10.0, 12.504), (30.0, 31.0), (50.0, 53.0)])
    assert marks[0][0] == 0.0
    for prev, nxt in zip(marks, marks[1:]):
        assert prev[1] == nxt[0]  # adjacent in the joined file
    assert marks[0] == (0.0, 2.5, 10.0)  # 2.504 s cut to the 0.01 s grid
    assert [b - a for a, b in slices] == [40000, 16000, 48000]
    assert T.cut_clips_arg(marks) == "0.00,2.50,2.50,3.50,3.50,6.50"


def _seg(start, end, words):
    return (start, end, "t", words)


def test_map_back_two_windows_and_clamp_at_window_end():
    marks, _ = T.plan_cut([(10.0, 12.0), (30.0, 32.0)])  # joined 0-2, 2-4
    segs = [_seg(0.5, 1.9, [tw("а", 0.5, 1.0), tw("б", 1.5, 2.6)]),   # "б" crosses the window end
            _seg(2.5, 3.5, [tw("в", 2.5, 3.0)])]
    out = T.map_back(segs, marks)
    assert (out[0][0], out[0][3][0][1]) == (10.5, 10.5)
    assert out[0][3][1][2] == 12.0           # clamped, not 12.6
    assert (out[1][0], out[1][3][0][2]) == (30.5, 31.0)


def test_map_back_three_windows_word_goes_to_its_own_window():
    marks, _ = T.plan_cut([(0.0, 2.0), (10.0, 12.0), (20.0, 22.0)])
    segs = [_seg(1.5, 4.5, [tw("а", 1.5, 1.9), tw("б", 2.1, 2.5), tw("в", 4.1, 4.5)])]
    words = T.map_back(segs, marks)[0][3]
    assert [x[1] for x in words] == [1.5, 10.1, 20.1]


def test_collapse_word_loop_thresholds_three_vs_four():
    assert len(M.collapse_loops(_ws("а а а б"))[0]) == 4          # 3 in a row stays
    out, loops = M.collapse_loops(_ws("а а а а б"))
    assert [x["w"] for x in out] == ["а", "б"] and loops[0][:2] == ("а", 4)


def test_collapse_phrase_loop_thresholds_two_vs_three():
    assert len(M.collapse_loops(_ws("а б а б в"))[0]) == 5        # 2 repetitions stay
    out, loops = M.collapse_loops(_ws("а б а б а б в"))
    assert [x["w"] for x in out] == ["а", "б", "в"] and loops[0][:2] == ("а б", 3)


def test_loop_does_not_raise_coverage():
    speech = [(0.0, 30.0)]
    loop = [w("а", 20.0 + i * 0.5, 20.5 + i * 0.5) for i in range(20)]  # 10 s of one word
    doc = {"words": [w("б", 0.0, 1.0)] + loop, "segments": []}
    m = M.compute_metrics(speech, doc, 30.0)
    assert m.raw_coverage > 0.35 and m.coverage < 0.15
    assert m.run_len == 20 and m.words == 2  # the raw run stays visible, words are collapsed


def test_refill_windows_inside_gaps_drop_short_ones():
    speech = [(10.0, 14.0), (14.5, 15.0), (40.0, 40.8)]
    assert T.refill_windows(speech, [(9.0, 16.0)]) == [(10.0, 15.0)]
    assert T.refill_windows(speech, [(39.0, 41.0)]) == []  # 0.8 s < 1 s


def _h_run(monkeypatch, tmp_path, results, new_words_per_call):
    """run_cell for H with the engine stubbed; every call returns the next list of words."""
    calls = []
    feed = iter(new_words_per_call)

    def fake_mlx(audio, model, language, cfg, clips):
        calls.append((cfg, list(clips)))
        ws = next(feed, [])
        # a list of word lists is one segment per window, as the engines return them
        groups = ws if ws and isinstance(ws[0], list) else ([ws] if ws else [])
        return [{"start": g[0]["start"], "end": g[-1]["end"], "text": "x",
                 "compression_ratio": None, "words": g} for g in groups]

    monkeypatch.setattr(M, "run_mlx", fake_mlx)
    M.run_cell("mlx", "H", Path("kk-s.m4a"), "kk", "m", [(0.0, 30.0)], [0] * (16000 * 30),
               None, tmp_path, results)
    return calls, results[("H", "mlx")]


@pytest.mark.usefixtures("words_hold_their_span")
def test_h_stops_when_no_gaps_remain(monkeypatch, tmp_path):
    results = {("A", "mlx"): _base_doc([w("a", 0.0, 5.0)], 10.0)}
    calls, doc = _h_run(monkeypatch, tmp_path, results, [[[w("x", 5.0, 25.0)], [w("y", 25.0, 30.0)]]])
    assert len(calls) == 1 and calls[0] == ("A", [(5.0, 25.0), (25.0, 30.0)])  # speech in the gap, cut to 20 s
    assert len(doc["second_pass_rounds"]) == 1


@pytest.mark.usefixtures("words_hold_their_span")
def test_h_stops_when_a_round_adds_nothing(monkeypatch, tmp_path):
    results = {("A", "mlx"): _base_doc([w("a", 0.0, 5.0)], 10.0)}
    calls, doc = _h_run(monkeypatch, tmp_path, results, [[]])
    assert len(calls) == 1 and doc["second_pass_rounds"] == [[5.0, 25.0, 25.0, 30.0]]


def test_h_stops_after_three_rounds(monkeypatch, tmp_path):
    results = {("A", "mlx"): _base_doc([w("a", 0.0, 5.0)], 10.0)}
    feed = [[w("x", 6.0, 7.0)], [w("y", 9.0, 10.0)], [w("z", 12.0, 13.0)], [w("q", 20.0, 21.0)]]
    calls, doc = _h_run(monkeypatch, tmp_path, results, feed)
    assert len(calls) == 3 and len(doc["second_pass_rounds"]) == 3
    assert doc["elapsed_s"] >= 10.0 and len(doc["words"]) == 4


@pytest.mark.usefixtures("words_hold_their_span")
def test_matrix_resume_reuses_a_for_h(monkeypatch, tmp_path):
    import json
    calls = []
    _stub_matrix(monkeypatch, calls)
    (tmp_path / "A-mlx-kk-s.words.json").write_text(
        json.dumps(_base_doc([w("a", 0.0, 5.0)], 50.0)), encoding="utf-8")
    assert M.cmd_matrix(_matrix_args(tmp_path, "H", True)) == 0
    assert {c[0] for c in calls} == {"A"} and calls[0][1] == [(5.0, 25.0), (25.0, 30.0)]
    assert (tmp_path / "H-mlx-kk-s.words.json").exists()


# --- fix round 4: raw segments kept, window edges, gaps on the shipped words, base stored ---

def test_map_back_start_a_hair_before_window_is_clamped_to_window_start():
    marks, _ = T.plan_cut([(10.0, 12.0), (30.0, 32.0)])  # joined 0-2, 2-4
    # 1.995 is within 0.011 s of window 2: it belongs to window 2 and must not land before it
    seg = T.map_back([_seg(1.995, 3.0, [tw("б", 1.995, 2.5)])], marks)[0]
    assert seg[0] == 30.0 and seg[3][0][1] == 30.0
    # the same hair before the very first window
    first = T.map_back([_seg(-0.005, 0.5, [tw("в", -0.005, 0.4)])], marks)[0]
    assert first[0] == 10.0 and first[3][0][1] == 10.0


def test_merge_accepts_the_window_start_drops_the_right_edge_and_nothing_outside():
    windows = [(10.0, 12.0)]
    first = [tseg([tw("а", 0.0, 1.0)])]
    second = [tseg([tw("б", 10.0, 11.0)]),   # window start
              tseg([tw("в", 12.0, 12.0)]),   # starts on the right edge: no length left after the clamp, dropped
              tseg([tw("а", 0.0, 1.0)]),     # first-pass region
              tseg([tw("г", 12.5, 13.0)])]
    merged = T.merge_second_pass(first, second, windows)
    assert [x[0] for x in merged] == [0.0, 10.0]
    assert sum(1 for s in merged for x in s[3] if x[0] == " а") == 1  # no duplicate


def test_two_pass_document_keeps_raw_loops(monkeypatch, tmp_path):
    loop = [w("а", 1.0 + i * 0.5, 1.5 + i * 0.5) for i in range(8)]
    base = {"words": loop, "segments": [{"start": 1.0, "end": 5.0, "text": "а"}], "elapsed_s": 5.0}
    calls, doc = _run_cell(monkeypatch, tmp_path, "F", {("A", "mlx"): base}, None)
    assert M.longest_run(doc["words"])[1] == 8  # the raw run is saved, not collapsed
    assert M.compute_metrics([(0.0, 30.0)], doc, 30.0).run_len == 8


def test_loop_cut_inside_each_segment_leaves_a_gap_that_h_refills(monkeypatch, tmp_path):
    # changed: the round used to start because the app collapsed the words of the whole file; now the
    # app looks for gaps in what it writes (T.effective_words: a loop is cut inside a segment), so the
    # round starts because each of the three 8-repeat segments is cut to one word
    loop = [w("а", 5.0 + i * 1.0, 5.5 + i * 1.0) for i in range(24)]  # 5-29 s, in 3 segments
    segs = [{"start": 5.0 + 8 * k, "end": 13.0 + 8 * k, "text": "а", "compression_ratio": None,
             "words": loop[8 * k:8 * k + 8]} for k in range(3)]
    base = {"words": loop, "segments": [{k: v for k, v in x.items() if k != "words"} for x in segs],
            "elapsed_s": 5.0}
    calls, doc = _h_run(monkeypatch, tmp_path, {("A", "mlx"): base}, [[w("x", 10.0, 11.0)]])
    assert calls and calls[0][0] == "A"  # the cut words leave a gap, so a round ran


def test_loop_of_one_repeat_per_segment_starts_no_round_but_the_metric_stays_strict(monkeypatch, tmp_path):
    # changed: the same loop with one repeat per segment is not cut by the app's rule (the known
    # limit), so no round runs on it; the coverage metric still collapses the whole file
    loop = [w("а", i * 1.0, 0.5 + i * 1.0) for i in range(30)]
    segs = [{"start": x["start"], "end": x["end"], "text": "а", "compression_ratio": None, "words": [x]}
            for x in loop]
    base = {"words": loop, "segments": [{k: v for k, v in x.items() if k != "words"} for x in segs],
            "elapsed_s": 5.0}
    calls, doc = _h_run(monkeypatch, tmp_path, {("A", "mlx"): base}, [[w("x", 10.0, 11.0)]])
    assert not calls
    assert M.compute_metrics([(0.0, 30.0)], doc, 30.0).coverage < 0.4


def test_config_a_flags_equal_the_apps_flags():
    # the tool keeps its own flag lists (the app's are built into the backends); this fails
    # when a flag of the app changes and configuration A, the base of F-I, does not
    mlx = T.MlxBackend.__new__(T.MlxBackend)
    mlx.exe, mlx.model = "mlx", "m"
    cmd = mlx._command(Path("a.wav"), Path("."), None)
    flags = M.mlx_flags("A")
    assert cmd[cmd.index(flags[0]):] == flags
    fw = T.FasterWhisperBackend.__new__(T.FasterWhisperBackend)
    app = fw._decode_kwargs()
    assert {k: v for k, v in app.items() if k not in ("initial_prompt", "hotwords")} == M.fw_kwargs("A", None)


@pytest.mark.usefixtures("words_hold_their_span")
def test_hallucinated_segment_does_not_hide_a_gap(monkeypatch, tmp_path):
    assert M.T.is_hallucination("Thanks for watching!")
    base = {"words": [w("a", 0.0, 5.0), w("Thanks", 5.0, 30.0)],
            "segments": [{"start": 0.0, "end": 5.0, "text": "a"},
                         {"start": 5.0, "end": 30.0, "text": "Thanks for watching!"}],
            "elapsed_s": 5.0}
    calls, doc = _h_run(monkeypatch, tmp_path, {("A", "mlx"): base}, [[w("x", 6.0, 7.0)]])
    assert calls and calls[0][1][0][0] == 5.0  # the gap behind the hallucination is refilled


def test_base_run_by_a_two_pass_config_is_stored_and_reused(monkeypatch, tmp_path):
    calls = []
    _stub_matrix(monkeypatch, calls)
    assert M.cmd_matrix(_matrix_args(tmp_path, "F,H", False)) == 0
    assert (tmp_path / "A-mlx-kk-s.words.json").exists()
    assert [c[0] for c in calls if c[1] is None] == ["A"]  # the base ran once for both


# --- fix round 5: config I (H with 2 rounds + squash of flat words) ---

def _flat(n, start=10.0):
    return [w("р", start + i * 0.01, start + i * 0.01) for i in range(n)]


def _sq_seg(words):
    return {"start": words[0]["start"], "end": words[-1]["end"],
            "text": " ".join(x["w"] for x in words), "compression_ratio": None, "words": words}


def _tflat(n, start=10.0):
    return [tw("р", start + i * 0.01, start + i * 0.01) for i in range(n)]


def test_squash_series_of_two_is_kept_of_three_is_cut():
    head = [tw("а", 10.0, 11.0), tw("б", 11.0, 12.0)]
    two = tseg(head + _tflat(2, 12.0) + [tw("в", 13.0, 14.0)])
    assert T.squash_flat_words([two]) == [two]
    out = T.squash_flat_words([tseg(head + _tflat(3, 12.0) + [tw("в", 13.0, 14.0)])])
    assert len(out) == 1 and out[0][2] == " а б" and out[0][1] == 12.0
    assert out[0][3] == head  # words before the series are untouched


def test_squash_threshold_is_compared_on_rounded_duration():
    def seg(d):
        starts = (10.03, 10.04, 10.11, 10.12)  # end - start is 0.02000000000000135 on float
        return tseg([tw("а", 1.0, 2.0)] + [tw("р", t, round(t + d, 2)) for t in starts])
    assert [x[2] for x in T.squash_flat_words([seg(0.02)])] == [" а"]
    assert T.squash_flat_words([seg(0.03)])[0][2] == " а р р р р"


def test_squash_segment_of_flat_words_disappears():
    keep = tseg([tw("а", 1.0, 2.0)])
    assert T.squash_flat_words([tseg(_tflat(4)), keep]) == [keep]


def test_i_squashes_second_pass_and_stops_after_two_rounds(monkeypatch, tmp_path):
    results = {("A", "mlx"): _base_doc([w("a", 0.0, 5.0)], 10.0)}
    feed = [[w("x", 6.0, 7.0)] + _flat(3, 8.0), [w("y", 9.0, 10.0)], [w("z", 12.0, 13.0)]]
    calls = []
    it = iter(feed)

    def fake_mlx(audio, model, language, cfg, clips):
        calls.append((cfg, list(clips)))
        ws = next(it, [])
        return [_sq_seg(ws)] if ws else []

    monkeypatch.setattr(M, "run_mlx", fake_mlx)
    M.run_cell("mlx", "I", Path("kk-s.m4a"), "kk", "m", [(0.0, 30.0)], [0] * (16000 * 30),
               None, tmp_path, results)
    doc = results[("I", "mlx")]
    assert len(calls) == 2 and len(doc["second_pass_rounds"]) == 2
    assert [x["w"] for x in doc["words"]] == ["a", "x", "y"]  # the flat series is gone


def test_i_keeps_first_pass_raw_and_f_h_do_not_squash(monkeypatch, tmp_path):
    loop = _flat(5, 1.0)
    base = {"words": loop + [w("a", 20.0, 25.0)],
            "segments": [{"start": 1.0, "end": 1.05, "text": "р"}, {"start": 20.0, "end": 25.0, "text": "a"}],
            "elapsed_s": 5.0}
    out = {}
    for config in "FHI":
        monkeypatch.setattr(M, "run_mlx", lambda *a: [_sq_seg(_flat(3, 6.0))])
        res = {("A", "mlx"): base}
        M.run_cell("mlx", config, Path("kk-s.m4a"), "kk", "m", [(0.0, 30.0)], [0] * (16000 * 30),
                   None, tmp_path, res)
        out[config] = res[(config, "mlx")]["words"]
    assert sum(1 for x in out["I"] if x["start"] < 2.0) == 5  # first pass of I stays raw
    assert len(out["F"]) > len(out["I"]) and len(out["H"]) > len(out["I"])  # F/H keep flat words


def test_i_filters_a_round_like_the_app_loops_and_hallucinations_go_before_the_merge(monkeypatch, tmp_path):
    loop = [w("да", 6.0 + i * 0.5, 6.5 + i * 0.5) for i in range(5)]       # a word 4+ times: a loop
    feed = [[_sq_seg([w("б", 5.5, 6.0)]), _sq_seg(loop), _sq_seg([w("Спасибо за просмотр", 9.0, 10.0)])]]
    seen = {}
    for config in "HI":
        it = iter(feed)
        monkeypatch.setattr(M, "run_mlx", lambda *a, it=it: next(it, []))
        res = {("A", "mlx"): _base_doc([w("a", 0.0, 5.0)], 10.0)}
        M.run_cell("mlx", config, Path("kk-s.m4a"), "kk", "m", [(0.0, 30.0)], [0] * (16000 * 30),
                   None, tmp_path, res)
        seen[config] = [x["w"] for x in res[(config, "mlx")]["words"]]
    assert seen["I"] == ["a", "б", "да"] or seen["I"] == ["a", "б"]  # the app's filter: loop cut, hallucination gone
    assert seen["I"].count("да") < 5 and "Спасибо за просмотр" not in seen["I"]
    assert seen["H"].count("да") == 5                                  # H keeps the round as the engine gave it


def test_i_uses_the_apps_round_filter(monkeypatch, tmp_path):
    calls = []
    real = M.T._round_filter
    monkeypatch.setattr(M.T, "_round_filter", lambda segs, stem: calls.append(stem) or real(segs, stem))
    monkeypatch.setattr(M, "run_mlx", lambda *a: [_sq_seg([w("x", 6.0, 7.0)])])
    res = {("A", "mlx"): _base_doc([w("a", 0.0, 5.0)], 10.0)}
    M.run_cell("mlx", "I", Path("kk-s.m4a"), "kk", "m", [(0.0, 30.0)], [0] * (16000 * 30), None, tmp_path, res)
    assert calls and set(calls) == {"kk-s"}


# --- a word Whisper stretched over speech it skipped holds at most WORD_HOLD_MAX_S ---

def test_a_stretched_word_does_not_cover_the_speech_behind_it():
    speech = [(0.0, 20.0)]
    words = [w("а", 0.0, 1.0), w("қазіргі", 1.0, 19.0), w("б", 19.0, 20.0)]
    assert T.find_gaps(speech, words, 20.0) == [(3.0, 19.0)]     # held to 1.0 + 2.0
    assert M.coverage(speech, words) < 0.3


def test_a_word_of_two_seconds_still_covers_its_span():
    speech = [(0.0, 6.0)]
    words = [w("а", 0.0, 2.0), w("б", 2.0, 4.0), w("в", 4.0, 6.0)]
    assert T.find_gaps(speech, words, 6.0) == [] and M.coverage(speech, words) == 1.0
