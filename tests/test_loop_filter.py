"""Fast tests (no model): the loop filter, one rule for both engines (AC-3.1 .. AC-3.4, AC-3.6)."""
from __future__ import annotations

import json

import pytest

import transcribe as T

HEAD = "баланың бәрі алматыдағы әйгілі республикалық физика"


def mk_words(tokens, t0=0.0, step=0.5):
    """(word, start, end, prob) with the engines' leading space."""
    return [(" " + t, round(t0 + i * step, 3), round(t0 + (i + 1) * step, 3), 0.9)
            for i, t in enumerate(tokens)]


def mk_seg(tokens, t0=0.0, step=0.5):
    words = mk_words(tokens, t0, step)
    return (t0, words[-1][2], "".join(w[0] for w in words), words)


def run(tmp_path, segs, engine, stem="a"):
    mlx = engine == "mlx"
    T._write_transcript_files(tmp_path, stem, segs, "kk", "m", srt=True, mlx_cli_rules=mlx)
    txt = (tmp_path / f"{stem}.txt").read_text(encoding="utf-8")
    srt = T._read_srt(tmp_path / f"{stem}.srt")
    doc = json.loads((tmp_path / f"{stem}.words.json").read_text(encoding="utf-8"))
    return txt, srt, doc


ENGINES = pytest.mark.parametrize("engine", ["mlx", "fw"])


@ENGINES
def test_word_loop_with_cut_fragment_keeps_one_occurrence(tmp_path, engine):
    """AC-3.1, AC-3.4"""
    tokens = HEAD.split() + ["қазақстан"] * 27 + ["қ"]
    txt, srt, doc = run(tmp_path, [mk_seg(tokens)], engine)
    assert txt == HEAD + " қазақстан\n"
    assert [c[2] for c in srt] == [HEAD + " қазақстан"]
    assert doc["segments"][0]["text"] == HEAD + " қазақстан"
    assert [w["w"] for w in doc["words"]][-1] == "қазақстан" and len(doc["words"]) == 7
    last_end = 7 * 0.5
    assert srt[0][1] == last_end and doc["segments"][0]["end"] == last_end
    assert doc["words"][-1]["end"] == last_end


@ENGINES
def test_chunk_loop_word_is_removed_from_all_files(tmp_path, engine):
    """AC-3.2: the real shape is a head, the chunk 25 times, a cut tail"""
    junk = "өзіңіз" + "деріңіз" * 25 + "ріңіз"
    txt, srt, doc = run(tmp_path, [mk_seg(["ғаңызға", "қарасында", junk])], engine)
    assert txt == "ғаңызға қарасында\n"
    assert [c[2] for c in srt] == ["ғаңызға қарасында"]
    assert [w["w"] for w in doc["words"]] == ["ғаңызға", "қарасында"]
    assert srt[0][1] == 1.0 and doc["segments"][0]["end"] == 1.0


@ENGINES
@pytest.mark.parametrize("phrase", ["да да да", "нет, нет, нет", "ну и что ну и что"])
def test_short_repeats_are_speech(tmp_path, engine, phrase):
    """AC-3.3: 3 words in a row, and a phrase twice, stay as they are"""
    seg = mk_seg(phrase.split())
    txt, srt, doc = run(tmp_path, [seg], engine)
    assert txt == phrase + "\n"
    assert doc["words"][-1]["end"] == seg[1]


@ENGINES
def test_phrase_loop_three_times_collapses_to_one(tmp_path, engine):
    txt, _srt, doc = run(tmp_path, [mk_seg("мен бар қазақ елі қазақ елі қазақ елі".split())], engine)
    assert txt == "мен бар қазақ елі\n"
    assert doc["words"][-1]["end"] == 2.0


@ENGINES
def test_loop_in_the_middle_keeps_real_words_after_it(tmp_path, engine):
    tokens = ["а", "бала", "бала", "бала", "бала", "бала", "ж", "үйге", "келді"]
    txt, _srt, doc = run(tmp_path, [mk_seg(tokens)], engine)
    # "ж" is not the beginning of "бала": real words stay; the series is cut to one
    assert txt == "а бала ж үйге келді\n"
    assert doc["words"][-1]["end"] == 4.5


@ENGINES
def test_loop_only_segment_keeps_one_occurrence_and_neighbours_stay(tmp_path, engine):
    segs = [mk_seg(["қазақстан"] * 9, t0=0.0), mk_seg(["сәлем", "әлем"], t0=10.0)]
    txt, _srt, doc = run(tmp_path, segs, engine)
    assert txt == "қазақстан\nсәлем әлем\n"
    assert [s["text"] for s in doc["segments"]] == ["қазақстан", "сәлем әлем"]


@ENGINES
def test_fully_removed_segment_leaves_no_trace(tmp_path, engine):
    segs = [mk_seg(["деріңіз" * 5], t0=0.0), mk_seg(["сәлем"], t0=3.0)]
    txt, srt, doc = run(tmp_path, segs, engine)
    assert txt == "сәлем\n"
    assert len(srt) == 1 and len(doc["segments"]) == 1 and len(doc["words"]) == 1


@ENGINES
def test_segment_without_words_is_judged_by_its_text(tmp_path, engine):
    seg = (0.0, 6.0, " мен бар бар бар бар бар", [])
    txt, _srt, doc = run(tmp_path, [seg], engine)
    assert txt == "мен бар\n"
    assert doc["segments"] == [{"start": 0.0, "end": 6.0, "text": "мен бар"}]


def test_segment_without_loop_is_the_same_object():
    seg = mk_seg("Да, да, да. Нет!".split())
    assert T._trim_segment(seg, "a") is seg


def test_no_loop_files_equal_files_with_filter_off(tmp_path, monkeypatch):
    segs = [mk_seg("раз два три".split()), mk_seg("да да да".split(), t0=5.0)]
    for engine, mlx in (("mlx", True), ("fw", False)):
        d1, d2 = tmp_path / engine / "on", tmp_path / engine / "off"
        d1.mkdir(parents=True), d2.mkdir(parents=True)
        T._write_transcript_files(d1, "a", segs, "kk", "m", srt=True, mlx_cli_rules=mlx)
        with monkeypatch.context() as m:
            m.setattr(T, "_trim_segment", lambda seg, stem, quiet=False: seg)
            T._write_transcript_files(d2, "a", segs, "kk", "m", srt=True, mlx_cli_rules=mlx)
        for name in ("a.txt", "a.srt", "a.words.json"):
            assert (d1 / name).read_bytes() == (d2 / name).read_bytes()


@pytest.mark.parametrize("n, trimmed", [(3, False), (4, True)])
def test_word_threshold_three_vs_four(n, trimmed):
    kept, loops = T.find_loops(["а"] * n + ["б"])
    assert bool(loops) is trimmed and len(kept) == (2 if trimmed else n + 1)


@pytest.mark.parametrize("n, trimmed", [(2, False), (3, True)])
def test_phrase_threshold_two_vs_three(n, trimmed):
    kept, loops = T.find_loops(["а", "б"] * n + ["в"])
    assert bool(loops) is trimmed and len(kept) == (3 if trimmed else 2 * n + 1)


def test_case_and_punctuation_do_not_hide_a_loop():
    kept, loops = T.find_loops(["Қазақстан,", "қазақстан.", "ҚАЗАҚСТАН", "қазақстан!", "дәл"])
    assert kept == [0, 4] and loops[0][:2] == ("қазақстан", 4)


def test_fragment_must_start_the_repeated_unit():
    kept, _ = T.find_loops(["бала"] * 4 + ["ба"])
    assert kept == [0]
    kept, _ = T.find_loops(["бала"] * 4 + ["үй"])
    assert kept == [0, 4]


def test_real_long_words_are_not_chunk_loops():
    for word in ["самосовершенствования", "өзіңіздеріңіз", "республикалық", "ахаха"]:
        assert T.find_loops([word])[1] == []


@pytest.mark.parametrize("word", ["хахахаха", "ха-ха-ха-ха-ха", "мамамамама", "2020202020",
                                  "1000000000", "1234" * 6])
def test_short_or_numeric_repeats_inside_a_word_are_speech(word):
    """a laugh, a baby word, a number: the stretch is under 20 letters or not letters"""
    assert T.find_loops([word])[1] == []


@pytest.mark.parametrize("word", ["өзіңіз" + "деріңіз" * 25 + "ріңіз", "өзіңіз" + "деріңіз" * 4])
def test_long_letter_stretch_inside_a_word_is_a_loop(word):
    kept, loops = T.find_loops([word])
    assert kept == [] and len(loops) == 1


def test_fragment_is_dropped_only_at_the_end_of_the_segment():
    kept, _ = T.find_loops("вот вот вот вот в доме".split())
    assert kept == [0, 4, 5]
    kept, _ = T.find_loops(["алма"] * 5 + ["а"])
    assert kept == [0]
    kept, _ = T.find_loops("а б в а б в а б в а".split())
    assert kept == [0, 1, 2]
    kept, _ = T.find_loops("а б в а б в а б в а б г".split())
    assert kept == [0, 1, 2, 9, 10, 11]  # "г" does not continue the unit: the tail stays


@ENGINES
def test_segment_that_becomes_a_hallucination_after_the_trim_is_dropped(tmp_path, engine):
    segs = [mk_seg(["Спасибо", "за", "просмотр"] * 3, t0=0.0), mk_seg(["сәлем"], t0=10.0)]
    txt, srt, doc = run(tmp_path, segs, engine)
    assert txt == "сәлем\n"
    assert [c[2] for c in srt] == ["сәлем"]
    assert [s["text"] for s in doc["segments"]] == ["сәлем"]
    assert [w["w"] for w in doc["words"]] == ["сәлем"]


def test_log_line_survives_a_console_without_the_letters(tmp_path, monkeypatch):
    import io
    raw = io.BytesIO()
    monkeypatch.setattr("sys.stdout", io.TextIOWrapper(raw, encoding="cp1252"))
    tokens = ["сөз"] + ["қазақстан"] * 27 + ["қ"]
    run(tmp_path, [mk_seg(tokens)], "mlx")
    T.sys.stdout.flush()
    assert b"Loop trimmed (a)" in raw.getvalue() and b"\\u049b" in raw.getvalue()
    assert (tmp_path / "a.txt").exists()


def test_log_line_with_a_writer_without_encoding(monkeypatch):
    class W:
        def __init__(self):
            self.out = []

        def write(self, s):
            s.encode("ascii")   # a writer that cannot take the letters: the first print raises
            self.out.append(s)

        def flush(self):
            pass
    w = W()
    monkeypatch.setattr("sys.stdout", w)
    with pytest.raises(UnicodeEncodeError):
        print("  Loop trimmed: қазақстан")        # the writer does reject them ...
    T._log_line("  Loop trimmed: қазақстан")       # ... so the escape branch runs, with ascii as the fallback
    assert "".join(w.out).strip() == "Loop trimmed: \\u049b\\u0430\\u0437\\u0430\\u049b\\u0441\\u0442\\u0430\\u043d"


def test_log_line_names_word_count_and_second(tmp_path, capsys):
    tokens = ["сөз"] + ["қазақстан"] * 27 + ["қ"]
    run(tmp_path, [mk_seg(tokens, t0=117.5)], "mlx", stem="chunk_0002")
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "Loop" in ln]
    assert lines == ['  Loop trimmed (chunk_0002): "қазақстан" x27 from 118.0s']


def test_same_word_in_different_segments_is_not_a_loop(tmp_path):
    segs = [mk_seg(["да"], t0=i * 2.0) for i in range(6)]
    txt, _srt, doc = run(tmp_path, segs, "fw")
    assert txt == "да\n" * 6 and len(doc["words"]) == 6
