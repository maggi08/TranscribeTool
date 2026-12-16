#!/usr/bin/env python3
"""Developer tool: how much of the speech a transcript covers, and where it has holes or loops.

Two modes (run with the app venv; not bundled into the .app):

  .venv/bin/python tools/measure_transcript.py report AUDIO WORDS_JSON
      Prints duration, VAD speech seconds, the share of that speech covered by words, the gaps
      longer than 3 s inside speech, the longest run of identical words and the segments whose
      compression_ratio is above 2.4 (when the file carries it).

  .venv/bin/python tools/measure_transcript.py matrix --samples A.m4a B.m4a \
        --configs A,B,C,D,E,F,G --backends mlx,fw --out DIR
      Runs the engines itself (mlx_whisper CLI / faster_whisper in process) with the decoding flags
      of each configuration, under the global whisper lock, writes DIR/<cfg>-<backend>-<sample>.words.json
      and prints one table row per configuration x backend x sample. F and G reuse the A / C result
      of the same run (or of --resume) as their first pass.

Definitions:
  coverage  share of the VAD speech seconds that fall within +-0.5 s of at least one word
  coverage, gaps and the word count are computed with loops collapsed (a word 4+ times in a row or
            a phrase of 2-5 words 3+ times in a row keeps one occurrence), so a loop is not speech;
            the longest run / phrase repeat are computed on the raw words and stay visible
  outside   words lying entirely outside VAD speech (no overlap with speech widened by +-0.5 s):
            text on silence
  gap       a stretch with no word (after the +-0.5 s tolerance) that holds more than 3 s of VAD speech
  run       the longest series of consecutive identical words (case and punctuation folded)
  second-pass note  in F, G, H, I the first pass stays in the document raw: its loops lie next to the
            words of the refill, so the word count can be overstated and the run (computed on the
            raw words) can be understated against a document without them

Configurations:
  A  today's flags (mlx and fw)                      B  fw with vad_filter=True (n/a for mlx)
  C  A without hallucination_silence_threshold       D  VAD windows up to 20 s as clip_timestamps
  E  temperature fallback 0..1.0 step 0.2, compression_ratio_threshold 2.4
  F  A, then a second pass only over the gaps through clip_timestamps
  G  C, then the same second pass (also with C's flags) over the gaps of C
  H  A, then up to 3 refill rounds while gaps > 3 s remain; the windows are the VAD speech inside
     each gap (vad_windows, 20 s max, under 1 s dropped); stops early when a round adds no words
  I  as H, but at most 2 rounds, and every round's segments are first cut by squash_flat_words:
     from the first series of 3+ words of <= 0.02 s to the end of the segment (words the model
     invented get a zero duration from DTW). The first pass is kept raw

Times: the elapsed_s of a two-pass configuration (F, G, H, I) is the base plus its second pass(es). On
mlx every round is a separate CLI call with its own model load, on faster-whisper the model is
loaded once per sample, so compare times within one engine, not across engines.

transcribe.py is imported, never edited: the lock, the disk check and the model choice are its own.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import re
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # for `import transcribe`; sys.path[0] is already tools/ when run as a script

import transcribe as T  # noqa: E402

TOLERANCE_S = 0.5
MIN_GAP_S = 3.0
MAX_WINDOW_S = 20.0
CR_LIMIT = 2.4
CONFIGS = "ABCDEFGHI"
# Two-pass configurations: config -> the single-pass config whose result is the first pass.
TWO_PASS_BASE = {"F": "A", "G": "C", "H": "A", "I": "A"}
REFILL_ROUNDS = {"F": 1, "G": 1, "H": 3, "I": 2}  # H: windows are the VAD speech inside each gap
MIN_REFILL_WINDOW_S = 1.0
REFILL_BY_SPEECH = ("H", "I")  # these configs refill the VAD speech inside each gap, not the whole gap
SQUASH_MAX_WORD_S = 0.02  # DTW gives a word the model invented (a repeat) a zero duration
SQUASH_MIN_SERIES = 3     # one or two such words happen in real speech, three in a row do not
LOOP_WORD_REPS = 4    # a word 4+ times in a row is a loop (stage 3 thresholds)
LOOP_PHRASE_REPS = 3  # a phrase of 2-5 words 3+ times in a row is a loop
SAMPLE_RATE = 16000
FRAME_S = 0.01
EDGE_S = 0.011  # tolerance on a window boundary (the joined file's frame rounding)
BACKENDS = {"mlx": "mlx", "fw": "faster-whisper"}
NA = "н/п"

Span = tuple[float, float]


# ---------------------------------------------------------------------------
# Metrics (pure functions: spans and words in seconds)
# ---------------------------------------------------------------------------

def merge_spans(spans: list[Span]) -> list[Span]:
    out: list[Span] = []
    for start, end in sorted(spans):
        if end < start:
            continue
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))

    return out


def subtract_spans(base: list[Span], cut: list[Span]) -> list[Span]:
    """`base` minus `cut`; both are merged first."""
    result: list[Span] = []
    cut = merge_spans(cut)
    for start, end in merge_spans(base):
        cursor = start
        for c_start, c_end in cut:
            if c_end <= cursor:
                continue
            if c_start >= end:
                break
            if c_start > cursor:
                result.append((cursor, c_start))
            cursor = max(cursor, c_end)
        if cursor < end:
            result.append((cursor, end))

    return result


def overlap_seconds(spans: list[Span], window: Span) -> float:
    return sum(max(0.0, min(end, window[1]) - max(start, window[0])) for start, end in spans)


def span_total(spans: list[Span]) -> float:
    return sum(end - start for start, end in spans)


def word_spans(words: list[dict], tolerance: float = TOLERANCE_S) -> list[Span]:
    return merge_spans([(max(0.0, w["start"] - tolerance), w["end"] + tolerance) for w in words])


def coverage(speech: list[Span], words: list[dict], tolerance: float = TOLERANCE_S) -> float:
    """Share (0..1) of the speech seconds that have a word within `tolerance`. No speech -> 1.0."""
    total = span_total(merge_spans(speech))
    if total <= 0:
        return 1.0
    uncovered = span_total(subtract_spans(speech, word_spans(words, tolerance)))

    return (total - uncovered) / total


def find_gaps(speech: list[Span], words: list[dict], duration: float,
              min_gap: float = MIN_GAP_S, tolerance: float = TOLERANCE_S) -> list[Span]:
    """Stretches without words that hold more than `min_gap` s of speech.

    Reported from the end of the last word before the stretch to the start of the next word
    (the file edges stay as they are), i.e. the span the transcript is silent about.
    """
    speech = merge_spans(speech)
    covered = word_spans(words, tolerance)
    total = max(duration, speech[-1][1] if speech else 0.0)
    empty = subtract_spans([(0.0, total)], covered)
    gaps: list[Span] = []
    for window in empty:
        inside = [(max(s, window[0]), min(e, window[1])) for s, e in speech
                  if min(e, window[1]) > max(s, window[0])]
        if inside and span_total(inside) > min_gap:
            start = 0.0 if window[0] <= 0 else window[0] - tolerance
            end = total if window[1] >= total else window[1] + tolerance
            gaps.append((round(start, 2), round(end, 2)))

    return gaps


_PUNCT = re.compile(r"[^\w]+", re.UNICODE)


def normalize_word(text: str) -> str:
    return _PUNCT.sub("", text).casefold()


def longest_run(words: list[dict]) -> tuple[str, int, float]:
    """(word, length, start second) of the longest series of identical consecutive words."""
    best = ("", 0, 0.0)
    cur_word, cur_len, cur_start = "", 0, 0.0
    for w in words:
        norm = normalize_word(w["w"])
        if not norm:
            continue
        if norm == cur_word:
            cur_len += 1
        else:
            cur_word, cur_len, cur_start = norm, 1, w["start"]
        if cur_len > best[1]:
            best = (cur_word, cur_len, cur_start)

    return best


def high_compression(segments: list[dict], limit: float = CR_LIMIT) -> list[dict]:
    return [s for s in segments if (s.get("compression_ratio") or 0) > limit]


def words_outside_speech(speech: list[Span], words: list[dict],
                         tolerance: float = TOLERANCE_S) -> int:
    """Words with no overlap with the speech widened by `tolerance`: text on silence."""
    widened = merge_spans([(s - tolerance, e + tolerance) for s, e in speech])

    return sum(1 for w in words
               if not any(w["start"] < e and w["end"] > s for s, e in widened))


def longest_phrase_repeat(words: list[dict], min_len: int = 2,
                          max_len: int = 5) -> tuple[str, int, float]:
    """(phrase, repetitions, start second) of the longest run of one phrase repeated back to back.

    The phrase has `min_len`..`max_len` words (case and punctuation folded). A phrase that is
    itself a shorter phrase repeated (period 1 included) is skipped, so a one-word run is not
    reported here; the smallest period wins. Needs at least two repetitions.
    """
    toks = [(normalize_word(x["w"]), x["start"]) for x in words]
    toks = [t for t in toks if t[0]]
    norm = [t[0] for t in toks]
    best = ("", 0, 0.0)
    for i in range(len(norm)):
        for p in range(min_len, max_len + 1):
            unit = norm[i:i + p]
            if len(unit) < p:
                break
            if any(p % d == 0 and unit == unit[:d] * (p // d) for d in range(1, p)):
                continue
            reps = 1
            while norm[i + reps * p:i + (reps + 1) * p] == unit:
                reps += 1
            if reps >= 2 and reps > best[1]:
                best = (" ".join(unit), reps, toks[i][1])

    return best


def collapse_loops(words: list[dict]) -> tuple[list[dict], list[tuple]]:
    """Words with loops cut to one occurrence, and the loops found as (unit, reps, start, end).

    A loop: one word 4+ times in a row, or a phrase of 2-5 words 3+ times in a row (case and
    punctuation folded; the smallest period wins). Words that are only punctuation are dropped.
    Lives here until stage 3 puts the shared filter rule in transcribe.py.
    """
    ws = [w for w in words if normalize_word(w["w"])]
    norm = [normalize_word(w["w"]) for w in ws]
    out: list[dict] = []
    loops: list[tuple] = []
    i = 0
    while i < len(norm):
        hit = None
        for p in range(1, 6):
            unit = norm[i:i + p]
            if len(unit) < p:
                break
            reps = 1
            while norm[i + reps * p:i + (reps + 1) * p] == unit:
                reps += 1
            if reps >= (LOOP_WORD_REPS if p == 1 else LOOP_PHRASE_REPS):
                hit = (p, reps)
                break
        if hit:
            p, reps = hit
            out.extend(ws[i:i + p])
            loops.append((" ".join(norm[i:i + p]), reps, ws[i]["start"], ws[i + p * reps - 1]["end"]))
            i += p * reps
        else:
            out.append(ws[i])
            i += 1

    return out, loops


def flat_words(segments: list[dict]) -> list[dict]:
    return sorted((w for s in segments for w in s["words"]), key=lambda w: w["start"])


def effective_words(segments: list[dict]) -> list[dict]:
    """Words of `segments` as the metric sees them: no hallucinated segment, loops collapsed.

    Used for the gaps and the progress of a refill round; the segments themselves stay raw.
    """
    shipped = [s for s in segments if not T.is_hallucination(s.get("text", ""))]

    return collapse_loops(flat_words(shipped))[0]


@dataclass
class Metrics:
    duration: float
    speech_s: float
    coverage: float
    gaps: list[Span]
    run_word: str
    run_len: int
    run_start: float
    words: int
    bad_segments: list[dict]
    has_cr: bool
    outside: int = 0
    phrase: str = ""
    phrase_reps: int = 0
    phrase_start: float = 0.0
    raw_coverage: float = 0.0


def compute_metrics(speech: list[Span], doc: dict, duration: float) -> Metrics:
    words = doc.get("words") or []
    segments = doc.get("segments") or []
    run_word, run_len, run_start = longest_run(words)
    phrase, phrase_reps, phrase_start = longest_phrase_repeat(words)
    eff, _loops = collapse_loops(words)  # coverage and gaps must not count a loop as speech

    return Metrics(
        duration=duration, speech_s=span_total(merge_spans(speech)),
        coverage=coverage(speech, eff), gaps=find_gaps(speech, eff, duration),
        raw_coverage=coverage(speech, words),
        run_word=run_word, run_len=run_len, run_start=run_start, words=len(eff),
        bad_segments=high_compression(segments),
        has_cr=any("compression_ratio" in s for s in segments),
        outside=words_outside_speech(speech, words),
        phrase=phrase, phrase_reps=phrase_reps, phrase_start=phrase_start,
    )


# ---------------------------------------------------------------------------
# Audio, VAD, windows
# ---------------------------------------------------------------------------

def load_audio(path: Path):
    from faster_whisper.audio import decode_audio
    return decode_audio(str(path), sampling_rate=SAMPLE_RATE)


def vad_speech(audio) -> list[Span]:
    from faster_whisper.vad import get_speech_timestamps
    return [(s["start"] / SAMPLE_RATE, s["end"] / SAMPLE_RATE) for s in get_speech_timestamps(audio)]


def vad_windows(speech: list[Span], max_len: float = MAX_WINDOW_S) -> list[Span]:
    """Speech spans glued into windows of at most `max_len` s, cut at the longest pause.

    A single span longer than `max_len` has no pause to cut at: it is cut every `max_len` s.
    """
    spans = merge_spans(speech)
    if not spans:
        return []
    if spans[-1][1] - spans[0][0] <= max_len:
        return [(spans[0][0], spans[-1][1])]
    if len(spans) == 1:
        start, end = spans[0]
        out: list[Span] = []
        while start < end:
            out.append((start, min(start + max_len, end)))
            start += max_len

        return out
    pauses = [spans[i + 1][0] - spans[i][1] for i in range(len(spans) - 1)]
    cut = pauses.index(max(pauses)) + 1

    return vad_windows(spans[:cut], max_len) + vad_windows(spans[cut:], max_len)


def clip_arg(windows: list[Span]) -> list[float]:
    return [round(x, 3) for w in windows for x in w]


# ---------------------------------------------------------------------------
# Engines
# ---------------------------------------------------------------------------

def _seg(start, end, text, cr, words) -> dict:
    return {"start": round(float(start), 3), "end": round(float(end), 3), "text": text.strip(),
            "compression_ratio": None if cr is None else round(float(cr), 3), "words": words}


def _word(text, start, end, prob) -> dict | None:
    text = (text or "").strip()
    if not text or start is None or end is None:
        return None

    return {"w": text, "start": round(float(start), 3), "end": round(float(end), 3),
            "p": None if prob is None else round(float(prob), 3)}


def drop_hallucinations(doc: dict) -> dict:
    """The document as the app would ship it: no segment whose text is a known hallucination
    (T.is_hallucination, as in transcribe.py `_build_words_doc`), and none of its words.

    Idempotent; a document without such segments is returned as it is.
    """
    segments = doc.get("segments") or []
    if not any(T.is_hallucination(s.get("text", "")) for s in segments):
        return doc
    kept = [s for s in segments_with_words(doc) if not T.is_hallucination(s.get("text", ""))]
    words = [w for s in kept for w in s["words"]]
    out_segments = [{k: v for k, v in s.items() if k != "words"} for s in kept]

    return {**doc, "words": words, "segments": out_segments}


def load_doc(path: Path) -> dict:
    return drop_hallucinations(json.loads(path.read_text(encoding="utf-8")))


def doc_from_segments(language: str | None, model: str, segments: list[dict],
                      **extra) -> dict:
    segments = [s for s in segments if not T.is_hallucination(s.get("text", ""))]
    words = [w for s in segments for w in s["words"]]
    out_segments = [{k: v for k, v in s.items() if k != "words"} for s in segments]

    return {"language": language, "model": model, **extra, "words": words, "segments": out_segments}


def segments_from_mlx(data: dict) -> list[dict]:
    out = []
    for seg in data.get("segments") or []:
        words = [w for w in (_word(x.get("word"), x.get("start"), x.get("end"), x.get("probability"))
                             for x in seg.get("words") or []) if w]
        out.append(_seg(seg.get("start", 0.0), seg.get("end", 0.0), seg.get("text", ""),
                        seg.get("compression_ratio"), words))

    return out


def mlx_flags(config: str) -> list[str]:
    """CLI flags of `config` for mlx_whisper, on top of the language/model/output ones."""
    flags = ["--condition-on-previous-text", "False", "--compression-ratio-threshold", "1.8",
             "--temperature", "0", "--word-timestamps", "True"]
    if config != "C":
        flags += ["--hallucination-silence-threshold", "2.0"]

    return flags


Mark = tuple[float, float, float]  # (start in the joined file, end in the joined file, start in the original)


def plan_cut(windows: list[Span]) -> tuple[list[Mark], list[tuple[int, int]]]:
    """Joined-file layout of `windows` cut out back to back, on the 0.01 s frame grid.

    Returns the marks (joined start, joined end, original start) and the sample slices of the
    original audio. Each window starts exactly where the previous one ends.
    """
    step = int(SAMPLE_RATE * FRAME_S)
    marks: list[Mark] = []
    slices: list[tuple[int, int]] = []
    pos = 0
    for start, end in windows:
        a = int(start * SAMPLE_RATE)
        b = a + max(0, int(end * SAMPLE_RATE) - a) // step * step
        marks.append((pos / SAMPLE_RATE, (pos + b - a) / SAMPLE_RATE, a / SAMPLE_RATE))
        slices.append((a, b))
        pos += b - a

    return marks, slices


def cut_clips_arg(marks: list[Mark]) -> str:
    """--clip-timestamps of the joined file: cumulative boundaries, windows adjacent."""
    return ",".join(f"{x:.2f}" for m in marks for x in m[:2])


def _mark_for(t: float, marks: list[Mark]) -> Mark:
    owner = marks[0]
    for m in marks:
        if m[0] - 0.011 <= t:
            owner = m

    return owner


def map_back(segments: list[dict], marks: list[Mark]) -> list[dict]:
    """Segment and word times of the joined file mapped back to the original audio.

    Each segment and word goes to the window it starts in; times are clamped into that window
    (a start a hair before it, which the joined file's 0.011 s tolerance allows, goes to the
    window start; an end that crosses the window end goes to the window end).
    """
    def shift(t: float, m: Mark, clamp: bool) -> float:
        out = t - m[0] + m[2]
        return min(max(out, m[2]), m[2] + m[1] - m[0]) if clamp else out

    out = []
    for seg in segments:
        m = _mark_for(seg["start"], marks)
        words = []
        for w in seg["words"]:
            wm = _mark_for(w["start"], marks)
            words.append({**w, "start": round(shift(w["start"], wm, True), 3),
                          "end": round(shift(w["end"], wm, True), 3)})
        out.append({**seg, "start": round(shift(seg["start"], m, True), 3),
                    "end": round(shift(seg["end"], m, True), 3), "words": words})

    return out


def write_wav(path: Path, samples) -> None:
    import numpy as np
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as h:
        h.setnchannels(1)
        h.setsampwidth(2)
        h.setframerate(SAMPLE_RATE)
        h.writeframes(pcm.tobytes())


def run_mlx(audio: Path, model: str, language: str | None, config: str,
            clips: list[Span] | None) -> list[dict]:
    """One mlx_whisper run under the global lock. `clips` are windows of the original audio.

    mlx_whisper 0.4.3 never moves `seek` to the start of the next clip (mlx_whisper/transcribe.py
    lines 285-286), so with several non-adjacent --clip-timestamps every window after the first
    starts in the wrong place. Workaround: cut the windows out, join them back to back into one
    wav, pass the cumulative boundaries (adjacent windows make the bug harmless) and map the
    times back. Drop this when upstream resets seek per clip. faster-whisper is not affected.
    """
    exe = T._find_mlx_whisper()
    if not exe:
        raise RuntimeError("mlx_whisper CLI not found in .venv")
    with tempfile.TemporaryDirectory(prefix=".measure-") as tmp:
        marks: list[Mark] = []
        source = audio
        if clips and config != "E":
            marks, slices = plan_cut(clips)
            import numpy as np
            full = load_audio(audio)
            source = Path(tmp) / "cut.wav"
            write_wav(source, np.concatenate([full[a:b] for a, b in slices]))
        base = [exe, str(source), "--output-dir", tmp, "--output-name", "run", "--model", model]
        if language:
            base += ["--language", language]
        if config == "E":
            # The CLI takes one float for --temperature, so the fallback ladder needs the Python
            # API: the helper entry below calls mlx_whisper.transcribe with the tuple.
            cmd = [sys.executable, str(Path(__file__).resolve()), "_mlx-run", str(audio), model,
                   language or "", str(Path(tmp) / "run.json")]
        else:
            cmd = base + ["--output-format", "json"] + mlx_flags(config)
            if marks:
                cmd += ["--clip-timestamps", cut_clips_arg(marks)]
        T._require_disk()
        with T.whisper_lock():
            subprocess.run(cmd, check=True)
        data = json.loads((Path(tmp) / "run.json").read_text(encoding="utf-8"))

    segments = segments_from_mlx(data)

    return map_back(segments, marks) if marks else segments


def _mlx_run_main(argv: list[str]) -> None:
    """Hidden entry for config E on mlx: temperature ladder 0..1.0 step 0.2, threshold 2.4."""
    audio, model, language, out = argv
    import mlx_whisper
    result = mlx_whisper.transcribe(
        audio, path_or_hf_repo=model, language=language or None, verbose=None,
        temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), compression_ratio_threshold=CR_LIMIT,
        best_of=5,
        condition_on_previous_text=False, word_timestamps=True,
        hallucination_silence_threshold=2.0)
    Path(out).write_text(json.dumps(result, ensure_ascii=False, default=float), encoding="utf-8")


def fw_kwargs(config: str, clips: list[Span] | None) -> dict:
    kw: dict = dict(condition_on_previous_text=False, compression_ratio_threshold=1.8,
                    temperature=0.0, word_timestamps=True, hallucination_silence_threshold=2.0)
    if config == "B":
        kw["vad_filter"] = True
    if config == "C":
        kw["hallucination_silence_threshold"] = None
    if config == "E":
        kw["temperature"] = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        kw["compression_ratio_threshold"] = CR_LIMIT
    if clips:
        kw["clip_timestamps"] = clip_arg(clips)

    return kw


def run_fw(model, audio_array, language: str | None, config: str,
           clips: list[Span] | None) -> list[dict]:
    segments, _info = model.transcribe(audio_array, language=language, **fw_kwargs(config, clips))
    out = []
    for seg in segments:
        words = [w for w in (_word(x.word, x.start, x.end, x.probability) for x in seg.words or ())
                 if w]
        out.append(_seg(seg.start, seg.end, seg.text, seg.compression_ratio, words))

    return out


def segments_with_words(doc: dict) -> list[dict]:
    """Rebuild segments from a saved document; each word goes to the last segment starting before it."""
    segments = [dict(s, words=[]) for s in doc["segments"]]
    if not segments:
        return segments
    for word in doc["words"]:
        owner = segments[0]
        for seg in segments:
            if seg["start"] - 1e-6 <= word["start"]:
                owner = seg
        owner["words"].append(word)

    return segments


def merge_second_pass(first: list[dict], second: list[dict], windows: list[Span]) -> list[dict]:
    """Segments of the second pass that start inside a gap window join the first pass by time.

    A start on the window boundary counts (EDGE_S): map_back clamps a segment to its window, so a
    start at the window end is a real second-pass segment, not a first-pass one.
    """
    extra = [s for s in second if any(a - EDGE_S <= s["start"] <= b + EDGE_S for a, b in windows)]

    return sorted(first + extra, key=lambda s: (s["start"], s["end"]))


# ---------------------------------------------------------------------------
# Matrix
# ---------------------------------------------------------------------------

def sample_language(path: Path, default: str | None) -> str | None:
    prefix = path.stem.split("-", 1)[0].lower()

    return prefix if prefix in ("kk", "ru", "en") else default


def out_name(config: str, backend: str, sample: Path) -> str:
    return f"{config}-{backend}-{sample.stem}.words.json"


def supported(config: str, backend: str) -> bool:
    return not (config == "B" and backend == "mlx")


def refill_windows(speech: list[Span], gaps: list[Span]) -> list[Span]:
    """Windows for configs H and I: the VAD speech inside each gap, cut to 20 s, windows under 1 s dropped."""
    out: list[Span] = []
    for g_start, g_end in gaps:
        inside = [(max(a, g_start), min(b, g_end)) for a, b in merge_spans(speech)
                  if min(b, g_end) > max(a, g_start)]
        out += [w for w in vad_windows(inside) if w[1] - w[0] >= MIN_REFILL_WINDOW_S]

    return out


def squash_flat_words(segments: list[dict]) -> list[dict]:
    """Config I: in each segment cut the words from the first series of flat words to its end.

    A series is SQUASH_MIN_SERIES+ words in a row of SQUASH_MAX_WORD_S or less. The text is rebuilt
    from the kept words, the end is the end of the last kept word, a segment left empty is removed.
    """
    out: list[dict] = []
    for seg in segments:
        words = seg["words"]
        keep = len(words)
        for i in range(len(words) - SQUASH_MIN_SERIES + 1):
            if all(round(x["end"] - x["start"], 3) <= SQUASH_MAX_WORD_S for x in words[i:i + SQUASH_MIN_SERIES]):
                keep = i
                break
        if keep == len(words):
            out.append(seg)
        elif keep:
            kept = words[:keep]
            out.append(dict(seg, words=kept, end=kept[-1]["end"],
                            text=" ".join(x["w"] for x in kept)))

    return out


def run_cell(backend: str, config: str, sample: Path, language: str | None, model_label: str,
             speech: list[Span], audio_array, fw_model, out_dir: Path, results: dict) -> None:
    """One configuration x backend x sample; fills `results[(config, backend)]` with the document."""
    clips: list[Span] | None = None
    if config == "D":
        clips = vad_windows(speech)
    started = time.monotonic()

    def go(cfg: str, windows: list[Span] | None) -> list[dict]:
        if backend == "mlx":
            return run_mlx(sample, model_label, language, cfg, windows)
        return run_fw(fw_model, audio_array, language, cfg, windows)

    if config in TWO_PASS_BASE:
        base_cfg = TWO_PASS_BASE[config]
        base_doc = results.get((base_cfg, backend))
        if base_doc is None:
            first = go(base_cfg, None)
            base_doc = doc_from_segments(language, model_label, first, config=base_cfg,
                                         backend=backend,
                                         elapsed_s=round(time.monotonic() - started, 1))
            _store(out_dir, results, base_cfg, backend, sample, base_doc)  # others reuse it
        else:
            first = segments_with_words(base_doc)
        duration = len(audio_array) / SAMPLE_RATE
        second_started = time.monotonic()
        segments = list(first)  # raw: the saved document keeps loops visible
        rounds: list[list[Span]] = []
        for _round in range(REFILL_ROUNDS[config]):
            seen = effective_words(segments)
            gaps = find_gaps(speech, seen, duration=duration)
            windows = (refill_windows(speech, gaps) if config in REFILL_BY_SPEECH else list(gaps))
            if not windows:
                break
            rounds.append(windows)
            found = go(base_cfg, windows)
            if config == "I":
                found = squash_flat_words(found)
            segments = merge_second_pass(segments, found, windows)
            if len(effective_words(segments)) <= len(seen):
                break  # the round added no words: another one would ask the same
        elapsed = base_doc.get("elapsed_s", 0.0) + (time.monotonic() - second_started)
        extra = {"config": config, "backend": backend, "elapsed_s": round(elapsed, 1),
                 "second_pass_windows": clip_arg([w for r in rounds for w in r]),
                 "second_pass_rounds": [clip_arg(r) for r in rounds]}
    else:
        segments = go(config, clips)
        extra = {"config": config, "backend": backend,
                 "elapsed_s": round(time.monotonic() - started, 1)}
        if clips:
            extra["clip_windows"] = clip_arg(clips)
    _store(out_dir, results, config, backend, sample,
           doc_from_segments(language, model_label, segments, **extra))


def _store(out_dir: Path, results: dict, config: str, backend: str, sample: Path, doc: dict) -> None:
    (out_dir / out_name(config, backend, sample)).write_text(
        json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    results[(config, backend)] = doc


def format_row(config: str, backend: str, sample: Path, metrics: Metrics | None,
               elapsed: float | None) -> str:
    if metrics is None:
        return f"| {config} | {backend} | {sample.stem} | {NA} | {NA} | {NA} | {NA} | {NA} | {NA} | {NA} | {NA} |"
    gaps = "; ".join(f"{a:g}-{b:g}" for a, b in metrics.gaps) or "—"
    run = f"{metrics.run_word} ×{metrics.run_len}" if metrics.run_len else "—"
    phrase = f"{metrics.phrase} ×{metrics.phrase_reps}" if metrics.phrase_reps else "—"
    t = f"{elapsed:.0f} с" if elapsed is not None else "—"

    return (f"| {config} | {backend} | {sample.stem} | {metrics.coverage * 100:.1f} % | "
            f"{len(metrics.gaps)} ({gaps}) | {run} | {phrase} | {metrics.words} | {len(metrics.bad_segments)} | {metrics.outside} | {t} |")


TABLE_HEAD = ("| Конф. | Движок | Образец | Покрытие | Провалы >3 с | Серия повторов | Повтор фразы | Слов | "
              "Сегм. cr>2.4 | Слов вне речи | Время |\n|---|---|---|---|---|---|---|---|---|---|---|")


def cmd_matrix(args: argparse.Namespace) -> int:
    configs = [c.strip().upper() for c in args.configs.split(",") if c.strip()]
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    for c in configs:
        if c not in CONFIGS:
            raise SystemExit(f"unknown config {c!r}; known: {', '.join(CONFIGS)}")
    for b in backends:
        if b not in BACKENDS:
            raise SystemExit(f"unknown backend {b!r}; known: {', '.join(BACKENDS)}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = [Path(s) for s in args.samples]
    configs = sorted(configs, key=lambda c: (c in TWO_PASS_BASE, c))  # F/G reuse the A/C result of the same run

    prepared = {}
    for sample in samples:
        audio_array = load_audio(sample)
        prepared[sample] = (audio_array, vad_speech(audio_array), len(audio_array) / SAMPLE_RATE)
    rows: dict[tuple, str] = {}
    for backend in backends:
        for sample in samples:
            language = sample_language(sample, args.language)
            audio_array, speech, duration = prepared[sample]
            name, _note = T.resolve_model(language, None, None, BACKENDS[backend])
            model_label = (T._resolve_mlx_model(name) if backend == "mlx"
                           else T._resolve_fw_model(name))
            results: dict = {}
            todo = [c for c in configs if supported(c, backend)
                    and not (args.resume and (out_dir / out_name(c, backend, sample)).exists())]
            # faster-whisper: one lock per sample around the model load and all its cells,
            # taken only when a cell really runs; never nested (a second flock would block).
            lock = T.whisper_lock() if backend == "fw" and todo else contextlib.nullcontext()
            fw_model = None
            with lock:
                try:
                    for config in configs:
                        key = (config, backend, sample)
                        if not supported(config, backend):
                            rows[key] = format_row(config, backend, sample, None, None)
                            continue
                        target = out_dir / out_name(config, backend, sample)
                        if args.resume and target.exists():
                            results[(config, backend)] = load_doc(target)
                        else:
                            if backend == "fw" and fw_model is None:
                                from faster_whisper import WhisperModel
                                T._require_disk()
                                print(f"[measure] loading {model_label} (int8)", flush=True)
                                fw_model = WhisperModel(model_label, compute_type="int8")
                            base_cfg = TWO_PASS_BASE.get(config)
                            base_file = (out_dir / out_name(base_cfg, backend, sample)
                                         if base_cfg else None)
                            if (args.resume and base_file and (base_cfg, backend) not in results
                                    and base_file.exists()):
                                results[(base_cfg, backend)] = load_doc(base_file)
                            print(f"[measure] {config} {backend} {sample.name}", flush=True)
                            if backend == "fw":
                                T._require_disk()
                            run_cell(backend, config, sample, language, model_label, speech,
                                     audio_array, fw_model, out_dir, results)
                        doc = results[(config, backend)]
                        rows[key] = format_row(config, backend, sample,
                                               compute_metrics(speech, doc, duration),
                                               doc.get("elapsed_s"))
                        print(rows[key], flush=True)
                finally:
                    fw_model = None  # released before the lock is
                    gc.collect()
    ordered = [rows[(c, b, s)] for s in samples for c in sorted(configs) for b in backends
               if (c, b, s) in rows]
    table = TABLE_HEAD + "\n" + "\n".join(ordered)
    (out_dir / "summary.md").write_text(table + "\n", encoding="utf-8")
    print("\n" + table)

    return 0


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_report(metrics: Metrics, out=sys.stdout) -> None:
    def p(text: str = "") -> None:
        print(text, file=out)

    p(f"Duration:        {metrics.duration:.1f} s")
    p(f"VAD speech:      {metrics.speech_s:.1f} s ({metrics.speech_s / metrics.duration * 100:.0f} % of the file)"
      if metrics.duration else f"VAD speech:      {metrics.speech_s:.1f} s")
    p(f"Words:           {metrics.words}")
    p(f"Speech covered:  {metrics.coverage * 100:.1f} % (words +-{TOLERANCE_S:g} s, loops collapsed); "
      f"raw {metrics.raw_coverage * 100:.1f} %")
    p(f"Words outside VAD speech: {metrics.outside} (no overlap with speech +-{TOLERANCE_S:g} s)")
    p(f"Gaps > {MIN_GAP_S:g} s inside speech: {len(metrics.gaps)}")
    for start, end in metrics.gaps:
        p(f"  {start:.1f} - {end:.1f}  ({end - start:.1f} s)")
    if metrics.run_len:
        p(f"Longest run:     '{metrics.run_word}' x{metrics.run_len} (from {metrics.run_start:.1f} s)")
    else:
        p("Longest run:     none (no words)")
    if metrics.phrase_reps:
        p(f"Longest phrase repeat: '{metrics.phrase}' x{metrics.phrase_reps} "
          f"(from {metrics.phrase_start:.1f} s)")
    else:
        p("Longest phrase repeat: none")
    if not metrics.has_cr:
        p(f"Segments with compression_ratio > {CR_LIMIT}: n/a (the file has no compression_ratio)")
    else:
        p(f"Segments with compression_ratio > {CR_LIMIT}: {len(metrics.bad_segments)}")
        for s in metrics.bad_segments:
            p(f"  {s['start']:.1f} - {s['end']:.1f}  cr={s['compression_ratio']}  {s['text'][:60]}")


def cmd_report(args: argparse.Namespace) -> int:
    audio = load_audio(Path(args.audio))
    doc = load_doc(Path(args.words_json))
    print_report(compute_metrics(vad_speech(audio), doc, len(audio) / SAMPLE_RATE))

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    rep = sub.add_parser("report", help="metrics of an audio + .words.json pair")
    rep.add_argument("audio")
    rep.add_argument("words_json")
    mat = sub.add_parser("matrix", help="run configurations on samples and tabulate")
    mat.add_argument("--samples", nargs="+", required=True)
    mat.add_argument("--configs", default=",".join(CONFIGS))
    mat.add_argument("--backends", default="mlx,fw")
    mat.add_argument("--out", required=True)
    mat.add_argument("--language", default=None, help="for samples whose name has no kk-/ru- prefix")
    mat.add_argument("--resume", action="store_true", help="reuse outputs already in --out")

    return parser


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "_mlx-run":
        _mlx_run_main(argv[1:])
        return 0
    args = build_parser().parse_args(argv)

    return cmd_report(args) if args.mode == "report" else cmd_matrix(args)


if __name__ == "__main__":
    sys.exit(main())
