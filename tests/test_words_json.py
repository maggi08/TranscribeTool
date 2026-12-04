"""Fast tests (no model): the .words.json format and the hallucination filter."""
from __future__ import annotations

import json
from types import SimpleNamespace

import transcribe as T


def seg(start, end, text, words):
    return (start, end, text, [(w, s, e, p) for w, s, e, p in words])


def test_format_keys_and_values():
    doc = T._build_words_doc("ru", "large-v3", [
        seg(0.0, 1.0, " Привет мир ", [(" Привет", 0.0, 0.4, 0.98765), (" мир", 0.5, 1.0, 0.5)]),
    ])
    assert list(doc) == ["language", "model", "words", "segments"]
    assert doc["language"] == "ru" and doc["model"] == "large-v3"
    assert doc["segments"] == [{"start": 0.0, "end": 1.0, "text": "Привет мир"}]
    assert doc["words"][0] == {"w": "Привет", "start": 0.0, "end": 0.4, "p": 0.988}
    assert all(set(w) == {"w", "start", "end", "p"} for w in doc["words"])


def test_hallucinated_segment_drops_its_words_too():
    """AC-2.2"""
    doc = T._build_words_doc("ru", "m", [
        seg(0.0, 2.0, "Реальная речь", [("Реальная", 0.0, 1.0, 0.9), ("речь", 1.0, 2.0, 0.9)]),
        seg(2.0, 4.0, "Субтитры сделал DimaTorzok",
            [("Субтитры", 2.0, 2.5, 0.4), ("сделал", 2.5, 3.0, 0.4), ("DimaTorzok", 3.0, 4.0, 0.4)]),
        seg(4.0, 5.0, "Thanks for watching!", [("Thanks", 4.0, 4.5, 0.3)]),
    ])
    assert [s["text"] for s in doc["segments"]] == ["Реальная речь"]
    assert [w["w"] for w in doc["words"]] == ["Реальная", "речь"]


def test_hallucination_phrase_inside_real_speech_is_kept():
    doc = T._build_words_doc("ru", "m", [
        seg(0.0, 2.0, "Он сказал спасибо за просмотр друзьям",
            [("спасибо", 0.5, 1.0, 0.9)]),
    ])
    assert len(doc["segments"]) == 1 and len(doc["words"]) == 1


def test_empty_and_untimed_words_are_skipped():
    doc = T._build_words_doc("ru", "m", [
        seg(0.0, 1.0, "a b", [("  ", 0.0, 0.1, 0.9), ("a", None, 0.5, 0.9), ("b", 0.5, 1.0, None)]),
    ])
    assert doc["words"] == [{"w": "b", "start": 0.5, "end": 1.0, "p": None}]


def test_mlx_json_segments():
    data = {"language": "ru", "segments": [
        {"start": 0.0, "end": 1.0, "text": " Привет",
         "words": [{"word": " Привет", "start": 0.0, "end": 0.9, "probability": 0.9}]}]}
    doc = T._build_words_doc("ru", "mlx-community/whisper-tiny", T._segments_from_mlx_json(data))
    assert doc["words"][0]["w"] == "Привет"


def test_faster_whisper_backend_writes_words_next_to_txt_and_srt(tmp_path):
    word = lambda w, s, e: SimpleNamespace(word=w, start=s, end=e, probability=0.9)  # noqa: E731
    segments = [
        SimpleNamespace(start=0.0, end=1.0, text=" Привет мир",
                        words=[word(" Привет", 0.0, 0.5), word(" мир", 0.5, 1.0)]),
        SimpleNamespace(start=1.0, end=2.0, text="Спасибо за просмотр",
                        words=[word("Спасибо", 1.0, 1.5)]),
    ]
    backend = T.FasterWhisperBackend("tiny")
    backend._model = SimpleNamespace(
        transcribe=lambda *a, **k: (iter(segments), SimpleNamespace(language="ru")))
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"")
    backend.transcribe_file(audio, tmp_path, "ru", srt=True)

    assert (tmp_path / "clip.txt").read_text(encoding="utf-8") == "Привет мир\n"
    assert "Спасибо" not in (tmp_path / "clip.srt").read_text(encoding="utf-8")
    doc = json.loads((tmp_path / "clip.words.json").read_text(encoding="utf-8"))
    assert doc["model"] == "tiny" and doc["language"] == "ru"
    assert [w["w"] for w in doc["words"]] == ["Привет", "мир"]


def test_chunk_merge_shifts_by_real_chunk_length(tmp_path, monkeypatch):
    chunks = [tmp_path / "chunk_000.mp4", tmp_path / "chunk_001.mp4"]
    for i, c in enumerate(chunks):
        T._write_words_json(tmp_path / (c.stem + ".words.json"), {
            "language": "ru", "model": "m",
            "words": [{"w": "x", "start": 1.0, "end": 2.0, "p": 0.5}],
            "segments": [{"start": 0.0, "end": 3.0, "text": "x"}]})
    monkeypatch.setattr(T, "_probe_seconds", lambda c: 598.5)
    out = tmp_path / "all.words.json"
    T._merge_chunk_words(chunks, tmp_path, out)
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert [w["start"] for w in doc["words"]] == [1.0, 599.5]
    assert [s["start"] for s in doc["segments"]] == [0.0, 598.5]
    assert doc["language"] == "ru"


def _parts(tmp_path, with_words):
    chunks = [tmp_path / f"chunk_00{i}.mp4" for i in range(3)]
    for i in with_words:
        T._write_words_json(tmp_path / (chunks[i].stem + ".words.json"), {
            "language": "ru", "model": "m",
            "words": [{"w": "x", "start": 1.0, "end": 2.0, "p": 0.5}],
            "segments": [{"start": 0.0, "end": 3.0, "text": "x"}]})
    return chunks


def test_chunk_merge_without_any_words_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "_probe_seconds", lambda c: 10.0)
    out = tmp_path / "all.words.json"
    assert T._merge_chunk_words(_parts(tmp_path, []), tmp_path, out) == 0
    assert not out.exists()


def test_chunk_merge_with_partial_words_writes_those_parts(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "_probe_seconds", lambda c: 10.0)
    out = tmp_path / "all.words.json"
    assert T._merge_chunk_words(_parts(tmp_path, [1]), tmp_path, out) == 1
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert [w["start"] for w in doc["words"]] == [11.0] and doc["model"] == "m"
