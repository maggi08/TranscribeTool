#!/usr/bin/env python3
"""Batch transcription with pluggable Whisper backends (mlx / faster-whisper).

SHARED FILE — kept byte-identical in two repos:
  - pako/.claude/skills/transcribe/scripts/transcribe.py   (the assistant's skill)
  - TranscribeTool/transcribe.py                           (mass transcription)
Fix bugs here and copy across; they were forked once already and drifted.
Must stay Python 3.9-compatible (pako's skill venv is the system 3.9).

Memory safety on an 8 GB Mac — why the guards below exist. Whisper large-v3 is
~2.9 GB of unified memory. Load two at once, OR load one while the disk is nearly
full, and the machine swaps; with no free disk macOS cannot grow swap, the kernel
stalls on VM allocation, watchdogd misses its 90 s check-in and the hardware
watchdog reboots the Mac. That happened three times on 2026-07-13..15, signature
`watchdog timeout: no checkins from watchdogd` + `LOW swap space`.

Two guards, each closing a different hole:
  1. whisper_lock() — a machine-wide inter-process lock, so pako's bot, the agent
     invoking this script directly, and TranscribeTool can never load two models at
     once. An in-process semaphore cannot see the other two.
     Held per mlx_whisper invocation, NOT per batch: a multi-hour mass run must not
     starve the bot's voice messages — they interleave between chunks. See
     MlxBackend.transcribe_file and the `hold_batch_lock` note in main().
  2. _require_disk() — refuses to start when the disk cannot back the swap the model
     will need. Checked before the batch and before every file, because a long run
     fills the disk itself (downloads, chunks, transcripts).
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

# Structured progress events for the GUI's clean progress pane. Optional: this
# file is shared byte-for-byte with pako's skill, whose tree has no run_events —
# there it degrades to a no-op stub so nothing breaks.
try:
    import run_events
except Exception:  # pragma: no cover - fallback for the shared/standalone copy
    class _NoEvents:
        def __getattr__(self, _name):
            return lambda *a, **k: None
    run_events = _NoEvents()

MEDIA_EXTENSIONS = (
    "mp3", "mp4", "m4a", "wav", "flac", "ogg", "opus",
    "aac", "wma", "webm", "mkv", "avi", "mov",
)
CHUNK_SECONDS = 600

# Phrases Whisper invents on silence or music (training-data subtitle credits and
# outros). A segment is dropped only when its WHOLE text is one of them; the same
# words inside real speech stay. Bare "Музыка"/"Субтитры" are not listed: they can
# be a real item of a spoken list.
HALLUCINATION_PHRASES = (
    "Продолжение следует…",
    "Редактор субтитров А.Семкин Корректор А.Егорова",
    "Субтитры сделал DimaTorzok",
    "Субтитры создал DimaTorzok",
    "Субтитры создавал DimaTorzok",
    "Субтитры делал DimaTorzok",
    "Субтитры создавались сообществом Amara.org",
    "Спасибо за просмотр",
    "Thanks for watching!",
)

DEFAULT_MLX_MODEL = "mlx-community/whisper-large-v3-mlx"
DEFAULT_FW_MODEL = "large-v3"

# Short names → mlx repo ids, so `--model tiny` works on Apple Silicon too.
_MLX_ALIASES = {
    "tiny": "mlx-community/whisper-tiny",
    "base": "mlx-community/whisper-base",
    "small": "mlx-community/whisper-small",
    "medium": "mlx-community/whisper-medium",
    "large": DEFAULT_MLX_MODEL,
    "large-v3": DEFAULT_MLX_MODEL,
}

# Kazakh model: local only (converted by tools/convert_kk_model.py in the TranscribeTool
# repo), one folder per backend. `kk-turbo` is the short name for both.
KK_ALIAS = "kk-turbo"
KK_LANGUAGE_NAMES = ("kk", "kazakh")
KK_MLX_DIR_NAME = "kazakh-whisper-large-v3-turbo-mlx"
KK_CT2_DIR_NAME = "kazakh-whisper-large-v3-turbo-ct2"
KK_CONVERT_HINT = ".venv/bin/python tools/convert_kk_model.py  (in the TranscribeTool repo)"
# A converted folder counts as present only when all of these files exist and are not empty.
KK_MLX_REQUIRED_FILES = ("config.json", "weights.safetensors")
KK_CT2_REQUIRED_FILES = ("model.bin", "config.json", "tokenizer.json", "preprocessor_config.json")
OPENAI_PREFIX = "openai/whisper-"
MLX_COMMUNITY_PREFIX = "mlx-community/"


class ModelFolderMissing(Exception):
    """A local model folder that an alias points to does not exist."""


def _models_dir() -> Path:
    """Parent of the converted model folders (override: WHISPER_MODELS_DIR)."""
    raw = os.environ.get("WHISPER_MODELS_DIR")
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".cache" / "whisper" / "models"


def kk_model_dir(backend_name: str) -> Path:
    """Folder of the Kazakh model for a backend: "mlx" or "faster-whisper"."""
    name = KK_MLX_DIR_NAME if backend_name == "mlx" else KK_CT2_DIR_NAME
    return _models_dir() / name


def _kk_folder(backend_name: str) -> str:
    folder = kk_model_dir(backend_name)
    if not folder.is_dir():
        raise ModelFolderMissing(
            f"Kazakh model folder not found: {folder}\n"
            f"  Create it with: {KK_CONVERT_HINT}"
        )
    required = KK_MLX_REQUIRED_FILES if backend_name == "mlx" else KK_CT2_REQUIRED_FILES
    absent = [
        name for name in required
        if not (folder / name).is_file() or (folder / name).stat().st_size == 0
    ]
    if absent:
        raise ModelFolderMissing(
            f"Kazakh model folder is incomplete: {folder} (missing or empty: {', '.join(absent)})\n"
            f"  Re-create it with: {KK_CONVERT_HINT}"
        )
    return str(folder)


def normalize_language(language: str | None) -> str | None:
    """Trim the value; any spelling of Kazakh (KK, ' kk ', Kazakh) becomes the code `kk`.

    Other languages only lose surrounding whitespace: mlx_whisper accepts both codes and
    Title-case names (`Russian`), so their case is left as the user typed it.
    """
    value = (language or "").strip()
    if value.lower() in KK_LANGUAGE_NAMES:
        return "kk"
    return value or None


def choose_model(language: str | None, cli_model: str | None = None,
                 env_model: str | None = None) -> tuple[str | None, bool]:
    """The one rule for the model name: --model > WHISPER_MODEL > kk-turbo for kk > default.

    Returns (name, explicit). name None = the backend default (large-v3).
    explicit False only for the implicit kk-turbo, which may fall back to large-v3.
    No argparse, no environment reads: callers pass the values in.
    """
    if cli_model:
        return cli_model, True
    if env_model:
        return env_model, True
    if normalize_language(language) == "kk":
        return KK_ALIAS, False
    return None, False


def resolve_model(language: str | None, cli_model: str | None, env_model: str | None,
                  backend_name: str) -> tuple[str | None, str]:
    """(model to run on `backend_name`, note) — `choose_model` plus the kk fallback.

    name None = the backend default (large-v3). note is empty unless the implicit
    kk-turbo fell back to large-v3 because its folder is missing; it is then the reason.
    An explicit kk-turbo without its folder raises ModelFolderMissing.
    """
    name, explicit = choose_model(language, cli_model, env_model)
    if name == KK_ALIAS:
        try:
            _kk_folder(backend_name)
        except ModelFolderMissing as e:
            if explicit:
                raise
            return None, str(e)
    return name, ""


def _is_local_path(name: str) -> bool:
    return "/" in name and Path(name).expanduser().exists()


def _resolve_mlx_model(name: str | None) -> str:
    if not name:
        return DEFAULT_MLX_MODEL
    if name == KK_ALIAS:
        return _kk_folder("mlx")
    if "/" in name:            # local folder or full repo id — pass through
        return str(Path(name).expanduser()) if _is_local_path(name) else name
    return _MLX_ALIASES.get(name, name)


def _resolve_fw_model(name: str | None) -> str:
    if not name:
        return DEFAULT_FW_MODEL
    if name == KK_ALIAS:
        return _kk_folder("faster-whisper")
    if _is_local_path(name):   # a converted CT2 folder
        return str(Path(name).expanduser())
    if name.startswith(OPENAI_PREFIX):          # openai/whisper-small → small
        return name[len(OPENAI_PREFIX):]
    if name.startswith(MLX_COMMUNITY_PREFIX):   # an mlx repo id — take the tail
        return name.rsplit("/", 1)[-1].replace("whisper-", "").replace("-mlx", "")
    return name                # short name or another org/repo (faster-whisper downloads it)


# ---------------------------------------------------------------------------
# Disk guard — the panics were a full disk, not just a big model
# ---------------------------------------------------------------------------

# Gate on DISK, not free RAM: macOS always reports little free RAM (this machine
# idles at memory pressure "warn"), so a RAM check would refuse everything. What
# actually killed it was swap having nowhere to grow.
MIN_DISK_GB = float(os.environ.get("WHISPER_MIN_DISK_GB", "8"))
DATA_VOLUME = os.environ.get("WHISPER_DATA_VOLUME", "/System/Volumes/Data")


def _disk_free_gb() -> float:
    for target in (DATA_VOLUME, "/"):
        try:
            return shutil.disk_usage(target).free / 1024 ** 3
        except OSError:
            continue
    return float("inf")  # can't tell → don't block the user


def _resource_line() -> str:
    """One-line resource snapshot for the run log."""
    parts = ["disk_free=%.1fG" % _disk_free_gb()]
    try:
        raw = subprocess.check_output(
            ["sysctl", "-n", "vm.swapusage"], stderr=subprocess.DEVNULL,
        ).decode()
        m = re.search(r"used\s*=\s*([\d.]+)M.*?free\s*=\s*([\d.]+)M", raw)
        if m:
            parts.append("swap_used=%sM swap_free=%sM" % (m.group(1), m.group(2)))
    except Exception:
        pass  # non-macOS or sysctl missing — disk figure is the one that matters
    return "  ".join(parts)


def _require_disk() -> None:
    """Refuse to load a ~3 GB model when the disk cannot back the swap it needs."""
    free = _disk_free_gb()
    if free >= MIN_DISK_GB:
        return
    print("", file=sys.stderr)
    print(f"Error: only {free:.1f} GB free on disk (need >= {MIN_DISK_GB:.0f} GB).",
          file=sys.stderr)
    print("  Whisper needs ~3 GB of memory. With a full disk macOS cannot grow swap,",
          file=sys.stderr)
    print("  the kernel stalls and the watchdog reboots the Mac (this already happened",
          file=sys.stderr)
    print("  three times on 2026-07-13..15). Free some space, then re-run.", file=sys.stderr)
    print("  Override at your own risk: WHISPER_MIN_DISK_GB=0", file=sys.stderr)
    sys.exit(3)


# ---------------------------------------------------------------------------
# Global inter-process lock — only ONE whisper process at a time, machine-wide
# ---------------------------------------------------------------------------

LOCK_TIMEOUT = int(os.environ.get("WHISPER_LOCK_TIMEOUT", "3600"))
# The mlx second pass waits this long at most (the finished first pass is not written until it
# stops waiting; pako's bot kills the process an hour after the start): then the first pass is kept.
SECOND_PASS_LOCK_TIMEOUT = 120


def _lock_path() -> Path:
    raw = os.environ.get("WHISPER_LOCK")
    if raw:
        return Path(raw).expanduser()
    # Machine-wide, deliberately NOT under a repo name: pako's bot, the agent and
    # TranscribeTool must all contend for the SAME file or the lock protects nothing.
    return Path.home() / ".cache" / "whisper" / "transcribe.lock"


@contextmanager
def whisper_lock(timeout: int = LOCK_TIMEOUT):
    """Block until no other transcription is running (advisory flock).

    flock is released automatically when the process dies, so a crash can never
    leave a stale lock behind.
    """
    path = _lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = path.open("w")
    waited = 0
    while True:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError:
            if waited == 0:
                print("  Another transcription is running — waiting for the global lock...")
            if waited >= timeout:
                fh.close()
                print(
                    f"Error: another transcription is still running after {timeout}s. "
                    "Refusing to load a second model (8 GB machine).",
                    file=sys.stderr,
                )
                sys.exit(2)
            time.sleep(2)
            waited += 2
    try:
        fh.write(str(os.getpid()))
        fh.flush()
        yield
    finally:
        with contextlib.suppress(Exception):
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()


# ---------------------------------------------------------------------------
# Hallucination filter
# ---------------------------------------------------------------------------

def _normalize_phrase(text: str) -> str:
    """Case, punctuation, ellipsis and whitespace folded away: compare words only."""
    return re.sub(r"[\W_]+", "", text.lower().replace("ё", "е"))


_HALLUCINATIONS_NORMALIZED = frozenset(_normalize_phrase(p) for p in HALLUCINATION_PHRASES)


def is_hallucination(text: str) -> bool:
    """True when the whole segment text is a known Whisper hallucination."""
    return _normalize_phrase(text) in _HALLUCINATIONS_NORMALIZED


# ---------------------------------------------------------------------------
# Loop filter — a word or a phrase the model repeats until the window ends
# ---------------------------------------------------------------------------

LOOP_WORD_REPS = 4        # one word 4+ times in a row is a loop ("да да да" is speech)
LOOP_PHRASE_REPS = 3      # a phrase of 2-5 words 3+ times in a row is a loop (twice is speech)
LOOP_PHRASE_MAX_WORDS = 5
LOOP_CHUNK_REPS = 4       # inside one word: a chunk of 2+ letters 4+ times in a row
LOOP_CHUNK_MIN_LETTERS = 2
LOOP_CHUNK_SHARE = 0.6    # the repeated stretch must be at least this share of the word
# ... and the stretch is letters only and at least this long: shorter ones are real speech
# ("хахахаха", "ха-ха-ха-ха-ха", "мамамамама") or numbers ("2020202020", "1000000000"); the
# model's loop inside one word ("деріңіз" x25) runs to dozens of letters
LOOP_CHUNK_MIN_STRETCH = 20

_CHUNK_LOOP = re.compile(r"(.{%d,}?)\1{%d,}" % (LOOP_CHUNK_MIN_LETTERS, LOOP_CHUNK_REPS - 1))


def _chunk_loop(norm: str) -> tuple[str, int] | None:
    """(chunk, repetitions) when `norm` is mostly one chunk repeated, e.g. the model's
    "өзіңіз" + "деріңіз" x25 + "ріңіз"; the head and the cut tail are not required to repeat.
    The repeated stretch must be letters only and LOOP_CHUNK_MIN_STRETCH long."""
    m = _CHUNK_LOOP.search(norm)
    if not m or len(m.group(0)) < LOOP_CHUNK_SHARE * len(norm):
        return None
    if len(m.group(0)) < LOOP_CHUNK_MIN_STRETCH or not m.group(0).isalpha():
        return None
    return m.group(1), len(m.group(0)) // len(m.group(1))


def _loop_fragment(toks: list[str], end: int, unit: list[str]) -> int:
    """How many tokens from `end` on are the start of the repeated unit cut by the window
    ("қ" after "қазақстан" x27): q-1 whole unit words and then the beginning of the next one.
    Only when it reaches the end of the segment: a window cuts the unit at the segment's end,
    so "вот вот вот вот в доме" loses nothing after the series."""
    q = len(toks) - end
    if not 1 <= q <= len(unit):
        return 0
    part = toks[end:]
    if part[:-1] == unit[:q - 1] and unit[q - 1].startswith(part[-1]):
        return q
    return 0


def find_loops(words: list[str]) -> tuple[list[int], list[tuple[str, int, int, int]]]:
    """The one loop rule for both engines and tools/measure_transcript.py.

    `words`: the word strings of one stretch of speech, compared by `_normalize_phrase`
    (case, punctuation and "ё" folded away; a word that is only punctuation is transparent).
    Returns (indices of the words to keep, loops found as (unit, repetitions, first index,
    last index of the series)). The rules:
      - one word 4+ times in a row, or a phrase of 2-5 words 3+ times (the smallest period
        wins) -> one occurrence stays;
      - the beginning of the repeated unit right after the series is dropped with it, only
        when it runs to the end of the words (nothing follows it);
      - a word that is mostly one chunk of 2+ letters repeated 4+ times is dropped, when
        the repeated stretch is letters only and 20+ letters long.
    """
    norm = [_normalize_phrase(w) for w in words]
    pos = [i for i, n in enumerate(norm) if n]
    toks = [norm[i] for i in pos]
    drop: set[int] = set()
    loops: list[tuple[str, int, int, int]] = []

    def drop_range(first: int, last: int) -> None:
        drop.update(range(first, last + 1))  # punctuation-only words in between go too

    k = 0
    while k < len(toks):
        chunk = _chunk_loop(toks[k])
        if chunk:
            drop_range(pos[k], pos[k])
            loops.append((chunk[0], chunk[1], pos[k], pos[k]))
            k += 1
            continue
        hit = None
        for p in range(1, LOOP_PHRASE_MAX_WORDS + 1):
            unit = toks[k:k + p]
            if len(unit) < p:
                break
            reps = 1
            while toks[k + reps * p:k + (reps + 1) * p] == unit:
                reps += 1
            if reps >= (LOOP_WORD_REPS if p == 1 else LOOP_PHRASE_REPS):
                hit = (p, reps, unit)
                break
        if not hit:
            k += 1
            continue
        p, reps, unit = hit
        end = k + p * reps
        frag = _loop_fragment(toks, end, unit)
        drop_range(pos[k + p], pos[end + frag - 1])
        loops.append((" ".join(unit), reps, pos[k], pos[end - 1]))
        k = end + frag
    return [i for i in range(len(words)) if i not in drop], loops


def _log_line(line: str) -> None:
    """print(line) that survives a console without the letters of the line (cp1251 and Kazakh
    letters): the unencodable ones become \\u escapes. sys.stdout may be a GUI writer without
    .encoding; then the line goes out as it is."""
    try:
        print(line)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(line.encode(enc, "backslashreplace").decode(enc))


def _trim_segment(seg, stem: str, quiet: bool = False):
    """One segment (start, end, text, words) without its loops: the same tuple when there is
    none (bytes untouched), None when nothing is left. A trimmed segment ends where its last
    remaining word ends; its text is rebuilt from the remaining words. A segment without
    words is judged by the words of its text and keeps its marks. `quiet`: no "Loop trimmed"
    lines (a look at what will be written, not the writing)."""
    start, end, text, seg_words = seg
    seg_words = list(seg_words or ())
    texts = [str(w[0] or "") for w in seg_words] if seg_words else text.split()
    kept, loops = find_loops(texts)
    if not loops:
        return seg
    for unit, reps, first, last in (() if quiet else loops):
        at = seg_words[first][1] if seg_words else start
        # first == last: a chunk repeated inside one word; a series always spans 2+ words
        what = f'word made of "{unit}" x{reps}' if first == last else f'"{unit}" x{reps}'
        _log_line(f"  Loop trimmed ({stem}): {what} from {float(at):.1f}s")
    if not kept:
        return None
    if seg_words:
        new_words = [seg_words[i] for i in kept]
        lead = text[:len(text) - len(text.lstrip())]
        return (start, float(new_words[-1][2]), lead + "".join(texts[i] for i in kept).lstrip(),
                new_words)
    return (start, end, " ".join(texts[i] for i in kept), [])


def _shippable(segments, stem: str, quiet: bool = False) -> list:
    """The segments as they are written: no hallucination, loops trimmed, and no segment that
    the trim turned into a hallucination. The one rule of the written files, of the neighbours a
    second-pass segment is clamped against and of a round's result."""
    kept = [_trim_segment(s, stem, quiet=quiet) for s in segments if not is_hallucination(s[2])]

    return [t for t in kept if t is not None and not is_hallucination(t[2])]


# ---------------------------------------------------------------------------
# Second pass — the speech the first pass left without words
# ---------------------------------------------------------------------------
# A Whisper window that starts inside a gap is decoded fine; the gaps come from the model
# skipping ahead (up to half of a news recording was lost). So after the first pass the speech
# found by VAD inside every gap longer than MIN_GAP_S is decoded again, in windows of at most
# MAX_WINDOW_S, at most SECOND_PASS_ROUNDS times. Chosen by tools/measure_transcript.py
# (configuration I); one function for both engines, the engines only decode the windows.

SAMPLE_RATE = 16000
TOLERANCE_S = 0.5          # a word covers the speech within this distance
MIN_GAP_S = 3.0            # a stretch without words that holds more speech than this is a gap
WORD_HOLD_MAX_S = 2.0      # a word holds speech for at most this long (see `_held_end`)
MAX_WINDOW_S = 20.0
MIN_REFILL_WINDOW_S = 1.0  # a window shorter than this is not decoded again
SECOND_PASS_ROUNDS = 2     # a round that adds no words is the last one
FRAME_S = 0.01
EDGE_S = 0.011             # tolerance on a window edge (the joined file's frame rounding)
# DTW gives a word the model invented (a repeat) a zero duration; one or two such words happen
# in real speech, three in a row do not
SQUASH_MAX_WORD_S = 0.02
SQUASH_MIN_SERIES = 3

Span = tuple[float, float]
Mark = tuple[float, float, float]  # (start in the joined file, end in the joined file, start in the original)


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


def span_total(spans: list[Span]) -> float:
    return sum(end - start for start, end in spans)


def _held_end(start: float, end: float) -> float:
    """How far a word from `start` to `end` holds the speech: at most WORD_HOLD_MAX_S.

    Whisper sometimes skips a stretch it cannot make out and stretches the word before it over
    the whole stretch (13 s for one word on a 30-s window), so a word that long is not taken as
    speech covered: the stretch behind it is a gap and is decoded again. Real words in the
    measured recordings are at most 2 s long."""
    return min(end, start + WORD_HOLD_MAX_S)


def word_spans(words: list[dict], tolerance: float = TOLERANCE_S) -> list[Span]:
    """`words`: dicts with "start" and "end" in seconds; each word holds at most WORD_HOLD_MAX_S."""
    return merge_spans([(max(0.0, w["start"] - tolerance), _held_end(w["start"], w["end"]) + tolerance)
                        for w in words])


def _hold_words(seg):
    """`seg` (start, end, text, words) with each word cut to what it holds (`_held_end`); `seg`
    itself when no word is longer than that."""
    words = list(seg[3] or ())
    held = [w if w[1] is None or w[2] is None or float(w[2]) <= _held_end(float(w[1]), float(w[2]))
            else (w[0], w[1], _held_end(float(w[1]), float(w[2])), *w[3:]) for w in words]
    if held == words:
        return seg

    return (seg[0], seg[1], seg[2], held)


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


def effective_words(segments) -> list[dict]:
    """Words ({"w", "start", "end"}) that the written files will hold for `segments` (start, end,
    text, words), in time order: the words of `_shippable(segments)`, so no hallucinated segment
    and the loops cut by the same rule as when writing (inside one segment), and no word without
    times. The gaps are looked for in exactly this, so what is called a gap is what is missing
    from the files.

    Limit: a loop whose repeats come one per segment is not cut by that rule, so its words count
    as speech and the speech under such a loop is not decoded again."""
    words = []
    for _start, _end, _text, seg_words in _shippable(segments, "", quiet=True):
        for word, w_start, w_end, _prob in seg_words or ():
            if w_start is not None and w_end is not None and str(word or "").strip():
                words.append({"w": str(word).strip(), "start": float(w_start), "end": float(w_end)})
    words.sort(key=lambda w: w["start"])

    return words


def load_audio(path: Path):
    """The whole file as mono float32 at 16 kHz (faster-whisper's decoder)."""
    from faster_whisper.audio import decode_audio
    return decode_audio(str(path), sampling_rate=SAMPLE_RATE)


def load_audio_ffmpeg(path: Path):
    """The whole file as mono float32 at 16 kHz, decoded by ffmpeg with the command of
    mlx_whisper/audio.py (the same choice of the audio track as its first pass); RuntimeError
    when ffmpeg fails."""
    import numpy as np
    cmd = ["ffmpeg", "-nostdin", "-i", str(path), "-threads", "0", "-f", "s16le", "-ac", "1",
           "-acodec", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-"]
    try:
        out = subprocess.run(cmd, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as exc:
        tail = (exc.stderr or b"").decode("utf-8", "replace").strip()[-200:]
        raise RuntimeError(f"ffmpeg could not decode the audio: {tail}") from exc

    return np.frombuffer(out, np.int16).astype(np.float32) / 32768.0


def vad_speech(audio) -> list[Span]:
    """Speech spans in seconds by the Silero VAD that ships with faster-whisper."""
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


def refill_windows(speech: list[Span], gaps: list[Span]) -> list[Span]:
    """The VAD speech inside each gap, cut to windows of MAX_WINDOW_S; windows under 1 s dropped."""
    out: list[Span] = []
    for g_start, g_end in gaps:
        inside = [(max(a, g_start), min(b, g_end)) for a, b in merge_spans(speech)
                  if min(b, g_end) > max(a, g_start)]
        out += [w for w in vad_windows(inside) if w[1] - w[0] >= MIN_REFILL_WINDOW_S]

    return out


def clip_arg(windows: list[Span]) -> list[float]:
    """faster-whisper `clip_timestamps`: start, end, start, end ... in seconds."""
    return [round(x, 3) for w in windows for x in w]


# mlx_whisper 0.4.3 never moves `seek` to the start of the next clip (mlx_whisper/transcribe.py
# lines 285-286), so with several non-adjacent --clip-timestamps every window after the first
# starts in the wrong place. Workaround: cut the windows out, join them back to back into one
# wav, pass the cumulative boundaries (adjacent windows make the bug harmless) and map the times
# back. Drop plan_cut / map_back when upstream resets seek per clip. faster-whisper is not affected.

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


def write_wav(path: Path, samples) -> None:
    """Mono 16 kHz 16-bit wav of float samples in -1..1."""
    import numpy as np
    import wave
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as h:
        h.setnchannels(1)
        h.setsampwidth(2)
        h.setframerate(SAMPLE_RATE)
        h.writeframes(pcm.tobytes())


def _mark_for(t: float, marks: list[Mark]) -> Mark:
    owner = marks[0]
    for m in marks:
        if m[0] - EDGE_S <= t:
            owner = m

    return owner


def map_back(segments, marks: list[Mark]) -> list:
    """Segment and word times of the joined file mapped back to the original audio.

    Each segment and word goes to the window it starts in; times are clamped into that window
    (a start a hair before it, which the joined file's 0.011 s tolerance allows, goes to the
    window start; an end that crosses the window end goes to the window end).
    """
    def shift(t: float, m: Mark) -> float:
        return min(max(t - m[0] + m[2], m[2]), m[2] + m[1] - m[0])

    out = []
    for start, end, text, seg_words in segments:
        m = _mark_for(start, marks)
        words = []
        for word, w_start, w_end, prob in seg_words or ():
            if w_start is None or w_end is None:
                words.append((word, w_start, w_end, prob))
                continue
            wm = _mark_for(w_start, marks)
            words.append((word, round(shift(w_start, wm), 3), round(shift(w_end, wm), 3), prob))
        out.append((round(shift(start, m), 3), round(shift(end, m), 3), text, words))

    return out


def squash_flat_words(segments) -> list:
    """In each segment cut the words from the first series of flat words to its end.

    A series is SQUASH_MIN_SERIES+ words in a row of SQUASH_MAX_WORD_S or less. The text is
    rebuilt from the kept words, the end is the end of the last kept word, a segment left empty
    is removed; a segment without such a series is the same tuple.
    """
    def flat(w) -> bool:
        return w[1] is not None and w[2] is not None and round(w[2] - w[1], 3) <= SQUASH_MAX_WORD_S

    out = []
    for seg in segments:
        start, _end, text, seg_words = seg
        words = list(seg_words or ())
        keep = len(words)
        for i in range(len(words) - SQUASH_MIN_SERIES + 1):
            if all(flat(w) for w in words[i:i + SQUASH_MIN_SERIES]):
                keep = i
                break
        if keep == len(words):
            out.append(seg)
        elif keep:
            kept = words[:keep]
            lead = text[:len(text) - len(text.lstrip())]
            out.append((start, float(kept[-1][2]),
                        lead + "".join(str(w[0] or "") for w in kept).lstrip(), kept))

    return out


def _fit_segment(seg, low: float, high: float):
    """`seg` with its marks (and its words') clamped into [low, high]; None when the segment is
    left with no length (a start on the right edge). A zero-length word inside a segment that
    has length stays."""
    if high <= low:
        return None
    start, end, text, seg_words = seg

    def clamp(t):
        return t if t is None else round(min(max(float(t), low), high), 3)

    if clamp(end) - clamp(start) <= 0:
        return None
    words = [(word, clamp(w_start), clamp(w_end), prob) for word, w_start, w_end, prob in seg_words or ()]

    return clamp(start), clamp(end), text, words


def _timed_words(words) -> list:
    return [w for w in words if w[1] is not None and w[2] is not None]


def _occupied(seg) -> list[Span]:
    """What the first-pass segment holds in time: its timed words, or its marks when it has none
    (or when every word has no length: the cue is then all it holds)."""
    words = _timed_words(seg[3] or ())
    if not any(float(w[2]) > float(w[1]) for w in words):
        return [(float(seg[0]), float(seg[1]))]

    return [(float(w[1]), float(w[2])) for w in words]


def _part(words, text: str, start=None, end=None):
    """A segment made of `words`: the text from them, the marks from the first and last timed word
    (or `start`/`end` when given)."""
    timed = _timed_words(words)
    lead = text[:len(text) - len(text.lstrip())]

    return (float(timed[0][1]) if start is None else start,
            float(timed[-1][2]) if end is None else end,
            lead + "".join(str(w[0] or "") for w in words).lstrip(), list(words))


def _span(words) -> float:
    """Seconds from the first timed word to the end of the last (0 without timed words)."""
    timed = _timed_words(words)

    return float(timed[-1][2]) - float(timed[0][1]) if timed else 0.0


def _make_room(seg, a: float, b: float) -> list:
    """`seg` of the first pass made ready for a segment added into the window (a, b): a segment
    with words before and after the window splits in two by words; a mark that reaches into the
    window past the last word before it (the first word after it) is pulled to that word. A
    segment without words, or one that does not touch the window, is returned as it is."""
    start, end, text, seg_words = seg
    words = list(seg_words or ())
    timed = [i for i, w in enumerate(words) if w[1] is not None and w[2] is not None]
    if not timed:
        return [seg]
    cut = next((i for i in timed if float(words[i][1]) > a + EDGE_S), None)
    before = [i for i in timed if cut is None or i < cut]
    if before and cut is not None:
        left, right = words[:cut], words[cut:]
        flat_left, flat_right = _span(left) <= 0, _span(right) <= 0
        if flat_left and flat_right:
            return [seg]
        if flat_left:  # a part of no length is not a cue: its words ride with the part that has one
            return [_part(words, text, start=float(_timed_words(right)[0][1]))]
        if flat_right:
            return [_part(words, text, end=float(_timed_words(left)[-1][2]))]
        return [_part(left, text), _part(right, text)]
    if before:
        last = float(words[before[-1]][2])
        if end > a and end > last > start:
            return [(start, last, text, words)]
    elif start < b and start < float(words[cut][1]) < end:
        return [(float(words[cut][1]), end, text, words)]

    return [seg]


def merge_second_pass(first, second, windows: list[Span], duration: float | None = None,
                      stem: str | None = None) -> list:
    """Segments of the second pass that start inside a window join the first pass by time.

    A start on the window edge counts (EDGE_S): map_back clamps a segment to its window, so a
    start at the window end is a real second-pass segment, not a first-pass one. An added
    segment is clamped into its window, and between the end of the word written before it and
    the start of the word written after it (and into the file's duration), so the cues of the
    .srt and the words of the .words.json do not overlap their neighbours; a segment left
    with no length is dropped. The gap is judged by words, so a first-pass segment that has words
    on both sides of an added one is split in two by words (nothing lost, text and marks from
    the words of each part) and a mark reaching into the window past its word is pulled back
    to the word. A first pass that gets nothing added is returned untouched. A segment with a loop
    that is split or pulled here is written as its parts, which the writing no longer sees as a
    loop, so its "Loop trimmed" lines are printed here (`stem`; None: none); one that is kept as
    it is is trimmed, and logged, by the writing.
    """
    shown_of = {}  # id of a first-pass segment -> the same as it is written (absent: not written)
    for seg in first:
        shipped = _shippable([seg], "", quiet=True)
        if shipped:
            # a stretched word yields to what is added behind it (`_hold_words`); a segment no
            # added one touches is written as it was, stretched word included
            shown_of[id(seg)] = _hold_words(shipped[0])
    occupied = [span for shown in shown_of.values() for span in _occupied(shown)]
    extra = []
    hit = []
    for seg in second:
        # the window it starts in; a start on the edge of two adjacent windows is the later one's
        window = (next(((a, b) for a, b in windows if a - EDGE_S <= seg[0] < b), None)
                  or next(((a, b) for a, b in windows if seg[0] <= b + EDGE_S and seg[0] >= a - EDGE_S), None))
        if window is None:
            continue
        a, b = window
        low = max([a] + [e for s, e in occupied if s <= a + EDGE_S])
        high = min([b if duration is None else min(b, duration)]
                   + [s for s, _e in occupied if s > a + EDGE_S])
        fitted = _fit_segment(seg, low, high)
        if fitted is not None:
            extra.append(fitted)
            if window not in hit:
                hit.append(window)
    if not extra:
        return list(first)
    kept = []
    for seg in first:
        shown = shown_of.get(id(seg))
        parts = [shown] if shown is not None else []
        for a, b in hit:
            parts = [q for p in parts for q in _make_room(p, a, b)]
        if shown is None or parts == [shown]:
            kept.append(seg)
        else:
            if stem is not None and shown is not seg:
                _trim_segment(seg, stem)
            kept.extend(parts)

    return sorted(kept + extra, key=lambda s: (s[0], s[1]))


def _round_filter(segments, stem: str) -> list:
    """The result of a second-pass round before it is merged: from the first series of flat
    words on, a segment is cut off; hallucinations and loops go as in the written files."""
    return _shippable(squash_flat_words(segments), stem)


class _SecondPassSkipped(Exception):
    """The second pass cannot start (the reason is the message); the first pass is kept."""


def _second_pass_reason(exc: BaseException) -> str:
    if isinstance(exc, ImportError):
        reason = f"speech detection needs faster-whisper and onnxruntime: {exc}"
    elif isinstance(exc, subprocess.CalledProcessError):
        reason = f"mlx_whisper exited with code {exc.returncode}"
    elif isinstance(exc, SystemExit):
        reason = "no global lock or no disk space for another model load"
    elif isinstance(exc, _SecondPassSkipped):
        reason = str(exc)
    else:
        reason = f"{type(exc).__name__}: {exc}"

    return " ".join(reason.split())[:200]


def second_pass(segments, audio: Path, decode_windows, stem: str, load=None) -> list:
    """First-pass `segments` (start, end, text, words) plus the speech the first pass skipped.

    One function for both engines. `decode_windows(windows, samples)` is the engine: it decodes
    the windows (original-audio seconds; `samples` is the whole file at 16 kHz) and returns
    segments in the same format with times of the original audio. The file is decoded and VAD
    run once; without a gap nothing is decoded again. Gaps are looked for in the words that will
    be written (`effective_words`: no hallucination, loops cut as when writing). A round
    result is cut and filtered before it is merged and before the "added words" check.

    A failure (no faster-whisper or onnxruntime, a decode error, mlx_whisper failing, a low disk,
    the lock timing out) costs only the second pass: one line is printed and the segments so far
    are returned. `load(audio)` decodes the file (default `load_audio`, PyAV; mlx passes the ffmpeg
    decoder its first pass listens with). A cancel from the GUI (BaseException) and Ctrl-C go through.
    """
    current = list(segments)
    try:
        free = _disk_free_gb()
        if free < MIN_DISK_GB:
            raise _SecondPassSkipped(f"only {free:.1f} GB free on disk")
        samples = (load or load_audio)(audio)
        duration = len(samples) / SAMPLE_RATE
        speech = vad_speech(samples)
        for number in range(1, SECOND_PASS_ROUNDS + 1):
            seen = effective_words(current)
            gaps = find_gaps(speech, seen, duration)
            windows = refill_windows(speech, gaps)
            if not windows:
                break
            print(f"  Second pass, round {number}: {len(gaps)} gap(s) over {MIN_GAP_S:g} s, "
                  f"{span_total(windows):.0f} s of speech to decode again")
            found = _round_filter(decode_windows(windows, samples), stem)
            current = merge_second_pass(current, found, windows, duration, stem)
            if len(effective_words(current)) <= len(seen):
                break  # the round added no words: another one would ask the same
    except (Exception, SystemExit) as exc:  # not BaseException: the GUI's cancel must go through
        print(f"  Second pass stopped ({_second_pass_reason(exc)}); "
              "the transcript keeps the first pass and what was added before.")

    return current


# ---------------------------------------------------------------------------
# Word timings — <name>.words.json
# ---------------------------------------------------------------------------

def _word_entry(word, start, end, prob) -> dict | None:
    """One `{"w","start","end","p"}` record; None for an empty or untimed word."""
    text = str(word or "").strip()
    if not text or start is None or end is None:
        return None
    return {"w": text, "start": round(float(start), 3), "end": round(float(end), 3),
            "p": None if prob is None else round(float(prob), 3)}


def _build_words_doc(language: str | None, model: str, segments) -> dict:
    """`segments`: iterable of (start, end, text, [(word, start, end, prob), ...]).

    A hallucinated segment (is_hallucination) contributes neither its text nor its
    words — the same rule that keeps it out of .txt and .srt.
    """
    out_segments: list[dict] = []
    words: list[dict] = []
    for start, end, text, seg_words in segments:
        text = text.strip()
        if not text or is_hallucination(text):
            continue
        out_segments.append({"start": round(float(start), 3), "end": round(float(end), 3),
                             "text": text})
        for w in seg_words or ():
            entry = _word_entry(*w)
            if entry is not None:
                words.append(entry)
    return {"language": language, "model": model, "words": words, "segments": out_segments}


def _write_words_json(path: Path, doc: dict) -> None:
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")


def _segments_from_mlx_json(data: dict):
    for seg in data.get("segments") or []:
        yield (seg.get("start", 0.0), seg.get("end", 0.0), seg.get("text", ""),
               [(w.get("word"), w.get("start"), w.get("end"), w.get("probability"))
                for w in seg.get("words") or []])


def _mlx_cli_cues(segments) -> list[tuple[float, float, str]]:
    """Cues exactly as the mlx_whisper CLI's WriteSRT builds them (word-timestamps mode,
    default options): a cue is one segment, timed by its first and last WORD, text is the
    words joined as they are (leading space kept inside the cue, no `-->` replacement),
    a segment without words gives no cue, a cue over 1000 characters wraps its line.
    """
    cues: list[tuple[float, float, str]] = []
    subtitle: list[tuple[str, float, float]] = []
    line_len = 0
    for _start, _end, _text, seg_words in segments:
        for i, (word, w_start, w_end, _prob) in enumerate(seg_words or ()):
            word = "" if word is None else str(word)
            seg_break = i == 0 and len(subtitle) > 0
            if line_len > 0 and line_len + len(word) <= 1000 and not seg_break:
                line_len += len(word)
            else:
                word = word.strip()
                if seg_break:
                    cues.append(_cue_of(subtitle))
                    subtitle = []
                elif line_len > 0:
                    word = "\n" + word
                line_len = len(word.strip())
            subtitle.append((word, float(w_start), float(w_end)))
    if subtitle:
        cues.append(_cue_of(subtitle))
    return cues


def _cue_of(subtitle) -> tuple[float, float, str]:
    return subtitle[0][1], subtitle[-1][2], "".join(w for w, _s, _e in subtitle)


def _write_transcript_files(out_dir: Path, stem: str, segments, language: str | None,
                            model: str, srt: bool = False, mlx_cli_rules: bool = False) -> Path:
    """Write <stem>.txt, <stem>.srt (when `srt`) and <stem>.words.json from ONE list of
    segments (start, end, text, [(word, start, end, prob), ...]); both engines come here.

    A hallucinated segment (is_hallucination) is absent from all three files, judged before
    and after the trim (a trimmed "Спасибо за просмотр" x3 becomes one); a segment with a
    loop (find_loops) is trimmed inside itself before any file is written.
    `mlx_cli_rules` keeps the files byte-identical to what the mlx_whisper CLI wrote
    before: an empty segment is an empty line in .txt, and .srt cues are timed by words.
    """
    kept = _shippable(segments, stem)
    txt_path = out_dir / (stem + ".txt")
    with txt_path.open("w", encoding="utf-8") as f:
        for _start, _end, text, _words in kept:
            text = text.strip()
            if text or mlx_cli_rules:
                f.write(text + "\n")
    if srt:
        if mlx_cli_rules:
            cues = _mlx_cli_cues(kept)
        else:
            # faster-whisper: one cue per non-empty segment, timed by the segment
            cues = [(st, en, tx.strip()) for st, en, tx, _w in kept if tx.strip()]
        _write_srt(out_dir / (stem + ".srt"), cues)
    _write_words_json(out_dir / (stem + ".words.json"),
                      _build_words_doc(language, model, kept))
    return txt_path


def _read_words_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _merge_chunk_words(chunks: list[Path], chunk_dir: Path, out: Path,
                       fallback_language: str | None = None) -> int:
    """Concatenate per-chunk .words.json, shifted like _merge_chunk_srts.

    Returns how many chunks had words. With none, nothing is written: an empty
    .words.json (model "") would look like a real transcript with no speech.
    """
    have = 0
    words: list[dict] = []
    segments: list[dict] = []
    language, model = fallback_language, ""
    offset = 0.0
    for chunk in chunks:
        part = chunk_dir / (chunk.stem + ".words.json")
        if part.exists():
            have += 1
            doc = _read_words_json(part)
            language = language or doc.get("language")
            model = model or doc.get("model", "")
            for w in doc["words"]:
                words.append(dict(w, start=round(w["start"] + offset, 3),
                                  end=round(w["end"] + offset, 3)))
            for s in doc["segments"]:
                segments.append(dict(s, start=round(s["start"] + offset, 3),
                                     end=round(s["end"] + offset, 3)))
        length = _probe_seconds(chunk)
        offset += length if length is not None else CHUNK_SECONDS
    if have:
        _write_words_json(out, {"language": language, "model": model,
                                "words": words, "segments": segments})
    return have


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

class WhisperBackend:
    name: str = "base"
    # Optional vocabulary hint (--initial-prompt) — names/terms Whisper tends to mangle.
    # Set once in main(); BOTH backends below pass it on (a flag applied to one backend
    # only is silently ignored on the other — see the --model note in main()).
    # Reach: condition_on_previous_text=False resets the prompt after the first 30 s decoding
    # window of every call. faster-whisper additionally gets it as `hotwords`, which it adds
    # to every window; mlx_whisper 0.4.3 has no such parameter, so for MLX the hint covers
    # only the first ~30 s of each file or chunk.
    initial_prompt: str | None = None

    @property
    def model_label(self) -> str:
        """The final model (repo id, short name or folder) this backend will load."""
        return ""

    def transcribe_file(self, audio: Path, out_dir: Path, language: str | None,
                        srt: bool = False) -> Path:
        """Write `<stem>.txt` (and `<stem>.srt` when srt=True) into out_dir."""
        raise NotImplementedError


class MlxBackend(WhisperBackend):
    name = "mlx-whisper (fast)"

    def __init__(self, mlx_whisper_exe: str, model: str | None = None):
        self.exe = mlx_whisper_exe
        self.model = _resolve_mlx_model(model)

    @property
    def model_label(self) -> str:
        return self.model

    @staticmethod
    def _buggy_output_path(audio: Path, out_dir: Path, ext: str) -> Path:
        """mlx_whisper uses `pathlib.Path(stem).with_suffix('.json')` which
        wrongly treats text after any `.` in the stem as an extension.
        Predict where it will actually write its .json so we can find it.
        """
        return (out_dir / audio.stem).with_suffix("." + ext)

    def _command(self, source: Path, out_dir: Path, language: str | None) -> list[str]:
        """The mlx_whisper call of one file: the same flags for the first pass and the second."""
        cmd = [
            self.exe, str(source),
            "--output-dir", str(out_dir),
            "--output-format", "json",
            "--model", self.model,
            "--condition-on-previous-text", "False",
            "--compression-ratio-threshold", "1.8",
            "--temperature", "0",
            "--word-timestamps", "True",
            "--hallucination-silence-threshold", "2.0",
        ]
        if language:
            cmd += ["--language", language]
        if self.initial_prompt:
            cmd += ["--initial-prompt", self.initial_prompt]
        return cmd

    def transcribe_file(self, audio: Path, out_dir: Path, language: str | None,
                        srt: bool = False) -> Path:
        # The CLI writes only its .json (segments + word timings) into a private temp dir;
        # .txt, .srt and .words.json are then built from those segments by the same
        # function faster-whisper uses. The CLI's own .txt/.srt are never produced, and a
        # user's `<name>.vtt` next to the media is never hit.
        work_dir = Path(tempfile.mkdtemp(prefix=".whisper-", dir=str(out_dir)))
        cmd = self._command(audio, work_dir, language)
        # Lock scope = exactly the window where the 2.9 GB model is resident, i.e. this
        # subprocess. Deliberately NOT the whole batch: a multi-hour mass run would then
        # starve pako's bot, and a voice message would hang until the lock timeout instead
        # of slipping in between chunks. Per-invocation keeps the one-model-at-a-time
        # guarantee while letting the two callers interleave. The second pass below takes
        # the lock the same way, once per call.
        try:
            with whisper_lock():
                subprocess.run(cmd, check=True)
            self._write_files(audio, work_dir, out_dir, language, srt)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
        return out_dir / (audio.stem + ".txt")

    def _write_files(self, audio: Path, work_dir: Path, out_dir: Path,
                     language: str | None, srt: bool) -> None:
        raw = self._buggy_output_path(audio, work_dir, "json")
        written = work_dir / (audio.stem + ".json")
        src = written if written.exists() else raw
        if not src.exists():
            return
        data = json.loads(src.read_text(encoding="utf-8"))
        language = data.get("language") or language  # the second pass decodes in this language
        segments = second_pass(
            list(_segments_from_mlx_json(data)), audio,
            lambda windows, samples: self._decode_windows(windows, samples, work_dir, language),
            audio.stem, load=load_audio_ffmpeg)
        _write_transcript_files(out_dir, audio.stem, segments, language, self.model,
                                srt=srt, mlx_cli_rules=True)

    def _decode_windows(self, windows, samples, work_dir: Path, language: str | None) -> list:
        """One more mlx_whisper call over `windows` (see plan_cut for why they are joined into
        one wav): own disk check and own lock, like the first call."""
        import numpy as np
        sub = work_dir / "second-pass"
        sub.mkdir(exist_ok=True)
        marks, slices = plan_cut(windows)
        wav = sub / "windows.wav"
        write_wav(wav, np.concatenate([samples[a:b] for a, b in slices]))
        result = sub / "windows.json"
        result.unlink(missing_ok=True)
        cmd = self._command(wav, sub, language) + ["--clip-timestamps", cut_clips_arg(marks)]
        _require_disk()
        with whisper_lock(min(LOCK_TIMEOUT, SECOND_PASS_LOCK_TIMEOUT)):
            subprocess.run(cmd, check=True)
        data = json.loads(result.read_text(encoding="utf-8"))
        return map_back(list(_segments_from_mlx_json(data)), marks)


class FasterWhisperBackend(WhisperBackend):
    name = "faster-whisper (low power)"

    def __init__(self, model_name: str | None = None, compute_type: str = "int8"):
        self.model_name = _resolve_fw_model(model_name)
        self.compute_type = compute_type
        self._model = None

    @property
    def model_label(self) -> str:
        return self.model_name

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            print(f"  Loading faster-whisper model: {self.model_name} ({self.compute_type})...")
            self._model = WhisperModel(self.model_name, compute_type=self.compute_type)
        return self._model

    def _decode_kwargs(self) -> dict:
        """The decoding settings of the first pass and of the second."""
        return dict(
            initial_prompt=self.initial_prompt or None,
            hotwords=self.initial_prompt or None,   # every window, not only the first (mlx has no equivalent)
            condition_on_previous_text=False,
            compression_ratio_threshold=1.8,
            temperature=0.0,
            word_timestamps=True,
            hallucination_silence_threshold=2.0,
        )

    @staticmethod
    def _as_tuples(segments) -> list:
        return [(seg.start, seg.end, seg.text,
                 [(w.word, w.start, w.end, w.probability) for w in seg.words or ()])
                for seg in segments]

    def transcribe_file(self, audio: Path, out_dir: Path, language: str | None,
                        srt: bool = False) -> Path:
        model = self._load()
        segments, info = model.transcribe(str(audio), language=language, **self._decode_kwargs())
        raw_segments = self._as_tuples(segments)
        language = getattr(info, "language", None) or language  # the second pass decodes in it

        def decode_windows(windows, samples) -> list:
            # the model is loaded and the batch holds the lock already; the segments are
            # a lazy generator, so a decode error shows up in `_as_tuples`, inside second_pass
            found, _info = model.transcribe(samples, language=language,
                                            clip_timestamps=clip_arg(windows),
                                            **self._decode_kwargs())
            return self._as_tuples(found)

        raw_segments = second_pass(raw_segments, audio, decode_windows, audio.stem)
        return _write_transcript_files(
            out_dir, audio.stem, raw_segments, language, self.model_name, srt=srt)


def _is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def _find_mlx_whisper() -> str | None:
    project_dir = Path(__file__).resolve().parent
    candidate = project_dir / ".venv" / "bin" / "mlx_whisper"
    if candidate.exists():
        return str(candidate)
    return shutil.which("mlx_whisper")


def pick_backend_name(preference: str = "auto") -> str:
    """The backend `select_backend` will build: "mlx" or "faster-whisper".

    Raises RuntimeError for an explicit "mlx" when the CLI is not installed.
    """
    if preference == "mlx":
        if not _find_mlx_whisper():
            raise RuntimeError(
                "mlx-whisper not available. "
                "Switch to Low power mode (faster-whisper) or run ./install.sh on an Apple Silicon Mac."
            )
        return "mlx"
    if preference == "faster-whisper":
        return "faster-whisper"
    # auto
    if _is_apple_silicon() and _find_mlx_whisper():
        return "mlx"
    return "faster-whisper"


def select_backend(preference: str = "auto", model: str | None = None) -> WhisperBackend:
    """Choose a backend based on preference and available hardware/installs.

    preference: "auto" | "mlx" | "faster-whisper"
    model: short name ("tiny", "medium") or full repo id; None = backend default.
    """
    if pick_backend_name(preference) == "mlx":
        return MlxBackend(_find_mlx_whisper(), model)
    return FasterWhisperBackend(model)


# ---------------------------------------------------------------------------
# Progress log (matches transcribe.sh .transcribe_done.log format)
# ---------------------------------------------------------------------------

class ProgressLog:
    def __init__(self, path: Path):
        self.path = path
        self.path.touch(exist_ok=True)
        self._done: set[str] = set()
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if line:
                    self._done.add(line)

    def is_done(self, audio: Path) -> bool:
        return str(audio) in self._done

    def mark_done(self, audio: Path) -> None:
        s = str(audio)
        if s in self._done:
            return
        self._done.add(s)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(s + "\n")


# ---------------------------------------------------------------------------
# ffmpeg helpers
# ---------------------------------------------------------------------------

def _probe_duration(audio: Path) -> int | None:
    """Duration in seconds, or None if ffprobe could not tell.

    None (not 0!) matters: a 0 used to satisfy `duration <= CHUNK_SECONDS`, which
    silently disabled chunking and fed the whole file to whisper — a 3h file is
    ~690 MB of PCM plus ~550 MB of mel spectrogram ON TOP of the 2.9 GB model.
    Unknown duration must mean "chunk it", never "swallow it whole".
    """
    seconds = _probe_seconds(audio)
    return int(seconds) if seconds is not None else None


def _lacks_audio(media: Path) -> bool:
    """True only when ffprobe read the file fine and found no audio stream at all
    (a silent Instagram reel, a screen recording without a mic). Whisper would
    crash on it with an unhelpful IndexError. An unreadable file returns False, so
    it still fails loudly instead of being skipped quietly."""
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=index", "-of", "csv=p=0", str(media)],
        capture_output=True, text=True,
    )
    return proc.returncode == 0 and not proc.stdout.strip()


def _probe_seconds(media: Path) -> float | None:
    """Exact duration in seconds, or None if ffprobe could not tell."""
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(media)],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        return float(out)
    except Exception:
        return None


def _split_into_chunks(audio: Path, chunk_dir: Path, ext: str) -> list[Path]:
    chunk_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(chunk_dir.glob(f"chunk_*.{ext}"))
    if existing:
        print("  Chunks already exist, resuming...")
        return existing
    print(f"  Splitting into {CHUNK_SECONDS}s chunks...")
    # check=False: a split failure must return [] so the caller can fall back to the
    # whole file, rather than aborting the run with CalledProcessError.
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(audio),
         "-f", "segment", "-segment_time", str(CHUNK_SECONDS),
         "-c", "copy", "-reset_timestamps", "1",
         str(chunk_dir / f"chunk_%03d.{ext}")],
        check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return sorted(chunk_dir.glob(f"chunk_*.{ext}"))


# ---------------------------------------------------------------------------
# Timed transcript (.srt) — opt-in via --srt; TranscribeTool's frames.py lines
# key frames up against it
# ---------------------------------------------------------------------------

_SRT_TIME = re.compile(r"(\d+):(\d{2}):(\d{2})[,.](\d{3})")


def _srt_stamp(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return "%02d:%02d:%02d,%03d" % (h, m, s, ms)


def _read_srt(path: Path) -> list[tuple[float, float, str]]:
    cues: list[tuple[float, float, str]] = []
    raw = path.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
    for block in re.split(r"\n\s*\n", raw):
        lines = block.splitlines()
        for i, line in enumerate(lines):
            if "-->" not in line:
                continue
            stamps = _SRT_TIME.findall(line)
            text = "\n".join(lines[i + 1:]).strip()
            if len(stamps) == 2 and text:
                start, end = (int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000
                              for h, m, s, ms in stamps)
                cues.append((start, end, text))
            break
    return cues


def _write_srt(path: Path, cues) -> None:
    with path.open("w", encoding="utf-8") as f:
        for i, (start, end, text) in enumerate(cues, 1):
            f.write("%d\n%s --> %s\n%s\n\n" % (i, _srt_stamp(start), _srt_stamp(end), text))


def _merge_chunk_srts(chunks: list[Path], chunk_dir: Path, out: Path) -> None:
    """Concatenate per-chunk .srt files, shifting each by the chunks before it.

    The shift is the chunks' REAL length from ffprobe, not CHUNK_SECONDS: `-c copy`
    segmenting cuts on packet/keyframe boundaries, so on a video a chunk can run a few
    seconds long or short, and those errors would add up over a long file.
    """
    cues: list[tuple[float, float, str]] = []
    offset = 0.0
    for chunk in chunks:
        part = chunk_dir / (chunk.stem + ".srt")
        if part.exists():
            cues.extend((s + offset, e + offset, t) for s, e, t in _read_srt(part))
        length = _probe_seconds(chunk)
        offset += length if length is not None else CHUNK_SECONDS
    _write_srt(out, cues)


# ---------------------------------------------------------------------------
# Core flow (same output format as transcribe.sh so existing log parsers work)
# ---------------------------------------------------------------------------

def _transcribe_one(backend: WhisperBackend, audio: Path, out_dir: Path,
                    language: str | None, srt: bool = False) -> Path:
    txt = out_dir / (audio.stem + ".txt")
    if txt.exists() and (not srt or (out_dir / (audio.stem + ".srt")).exists()):
        print(f"  Skipping (already done): {audio.name}")
        return txt
    print(f"  Transcribing: {audio.name}")
    return backend.transcribe_file(audio, out_dir, language, srt=srt)


def _transcribe_file(backend: WhisperBackend, audio: Path, language: str | None,
                     progress: ProgressLog, delete_after: bool = False,
                     srt: bool = False) -> str:
    """Transcribe one file. Returns "done" or "skipped"; raises on failure."""
    out_dir = audio.parent
    txt = out_dir / (audio.stem + ".txt")
    srt_path = out_dir / (audio.stem + ".srt")
    # With --srt a file is finished only once its timed transcript exists too, so a
    # folder transcribed earlier without --srt gets redone rather than skipped.
    missing = ".txt" if not txt.exists() else (".srt" if srt and not srt_path.exists() else "")

    def _cleanup_media():
        if not delete_after:
            return
        try:
            audio.unlink()
            print(f"  Deleted media: {audio.name}")
        except OSError as e:
            print(f"  Warning: could not delete {audio.name}: {e}")

    if progress.is_done(audio):
        if not missing:
            print(f"Skipping (done in previous run): {audio.name}")
            _cleanup_media()
            return "skipped"
        # Stale log entry — log claims done but no .txt (or wanted .srt) on disk.
        # Fall through and re-transcribe.
        print(f"Note: log says done but no {missing} found — re-transcribing {audio.name}")
    if not missing:
        print(f"Skipping (already transcribed): {audio.name}")
        progress.mark_done(audio)
        _cleanup_media()
        return "skipped"

    if _lacks_audio(audio):
        print(f"Skipping (no audio track): {audio.name}")
        return "skipped"

    # Re-check per file: a long batch fills the disk itself (downloads, chunks, .txt),
    # so a run that was safe at the start can walk into the danger zone by file 200.
    _require_disk()

    duration = _probe_duration(audio)
    print("")
    print(f"=== {audio.name} ({duration if duration is not None else '?'}s) ===")
    print(f"  [resources] {_resource_line()}")

    # Unknown duration → chunk (memory-safe default). See _probe_duration.
    single = duration is not None and duration <= CHUNK_SECONDS
    chunks: list[Path] = []
    chunk_dir = out_dir / f".{audio.stem}_chunks"

    if not single:
        chunks = _split_into_chunks(audio, chunk_dir, audio.suffix.lstrip("."))
        if not chunks:
            # ffmpeg couldn't segment (typically a short voice note whose probe failed).
            # Falling back to the whole file is safe here precisely because it's short —
            # and it beats returning an empty transcript.
            print("  Could not split — falling back to the whole file.")
            shutil.rmtree(chunk_dir, ignore_errors=True)
            single = True

    if single:
        _transcribe_one(backend, audio, out_dir, language, srt=srt)
    else:
        total = len(chunks)
        for i, chunk in enumerate(chunks, 1):
            print(f"  [{i}/{total}]")
            run_events.chunk("transcribe", i, total, audio.name)
            _transcribe_one(backend, chunk, chunk_dir, language, srt=srt)

        print("  Merging chunks...")
        with txt.open("w", encoding="utf-8") as out:
            for t in sorted(chunk_dir.glob("chunk_*.txt")):
                out.write(t.read_text(encoding="utf-8"))
        if srt:
            _merge_chunk_srts(chunks, chunk_dir, srt_path)
        have = _merge_chunk_words(chunks, chunk_dir,
                                  out_dir / (audio.stem + ".words.json"), language)
        if have < total:
            print(f"  words.json: слова есть для {have} из {total} частей")
        shutil.rmtree(chunk_dir, ignore_errors=True)
        print("  Chunks cleaned up.")

    progress.mark_done(audio)
    print("")
    print(f"=== Transcription: {audio.name} ===")
    try:
        print(txt.read_text(encoding="utf-8"))
    except Exception:
        pass
    print("")
    print(f"Output saved to: {txt}")
    if srt:
        print(f"Timed transcript: {srt_path}")
    _cleanup_media()
    return "done"


def _collect_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    files: list[Path] = []
    for ext in MEDIA_EXTENSIONS:
        files.extend(target.rglob(f"*.{ext}"))
        files.extend(target.rglob(f"*.{ext.upper()}"))
    # Skip files inside hidden directories (.duplicates, .chunks_*, .git, etc.)
    target_parts = len(target.parts)
    files = [
        f for f in files
        if not any(p.startswith(".") for p in f.parts[target_parts:-1])
    ]
    # Dedupe case-insensitive matches on case-insensitive filesystems
    seen = set()
    unique: list[Path] = []
    for f in files:
        key = str(f.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(f)
    unique.sort()
    return unique


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch transcribe audio/video files with mlx-whisper or faster-whisper.",
    )
    parser.add_argument("inputs", nargs="+", help="One or more audio/video files OR folders (folders processed recursively)")
    parser.add_argument("--language", default=None, help="Language code (e.g. en, ru). Auto-detect if omitted.")
    parser.add_argument(
        "--initial-prompt", default=None,
        help="Vocabulary hint for Whisper (names and terms it tends to get wrong, e.g. "
             "'Notion, Obsidian, PLI'). Passed to EITHER backend for every file or chunk, but "
             "it steers only the first ~30 s of each call on MLX (faster-whisper also gets it "
             "as hotwords for every window).",
    )
    parser.add_argument(
        "--backend", default="auto", choices=["auto", "mlx", "faster-whisper"],
        help="Whisper backend: auto (default), mlx (fast, Apple Silicon), "
             "faster-whisper (low power, cross-platform).",
    )
    parser.add_argument(
        "--model", default=None,
        help="Model for EITHER backend: short name (tiny, base, small, medium, large-v3, "
             "kk-turbo) or a full repo id / local folder. kk-turbo is the local Kazakh model "
             "(create it with tools/convert_kk_model.py). Default: kk-turbo with --language kk "
             "(large-v3 if the folder is missing), large-v3 otherwise. "
             "Env: WHISPER_MODEL (explicit, like --model).",
    )
    parser.add_argument("--compute-type", default=None, help="faster-whisper compute type (int8, float16, ...).")
    parser.add_argument(
        "--delete-after",
        action="store_true",
        help="Delete the media file after a successful transcription (saves disk space). "
             "Also cleans up already-transcribed files when found.",
    )
    parser.add_argument(
        "--srt",
        action="store_true",
        help="Also write a timed transcript <name>.srt next to the .txt. A file whose "
             ".txt exists but .srt does not is transcribed again.",
    )
    parser.add_argument(
        "--cleanup-only",
        action="store_true",
        help="Don't transcribe anything. Only delete media files whose .txt transcript already exists. "
             "Safe to run on any folder — leaves untranscribed media untouched.",
    )
    args = parser.parse_args()

    targets: list[Path] = []
    for inp in args.inputs:
        t = Path(inp).expanduser().resolve()
        if not t.exists():
            print(f"Error: not found: {t}", file=sys.stderr)
            sys.exit(1)
        targets.append(t)

    # Check ffmpeg presence early — we need it for probing + chunking
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        print("Error: ffmpeg and ffprobe are required.", file=sys.stderr)
        print("  macOS: brew install ffmpeg   Linux: apt-get install ffmpeg", file=sys.stderr)
        sys.exit(1)

    if args.cleanup_only:
        total_removed = 0
        total_kept = 0
        for target in targets:
            files = _collect_files(target)
            log_dir = target if target.is_dir() else target.parent
            progress = ProgressLog(log_dir / ".transcribe_done.log")
            for audio in files:
                txt = audio.with_suffix(".txt")
                if txt.exists():
                    try:
                        audio.unlink()
                        print(f"  removed: {audio}")
                        progress.mark_done(audio)
                        total_removed += 1
                    except OSError as e:
                        print(f"  could not remove {audio}: {e}")
                else:
                    print(f"  kept (no transcript): {audio}")
                    total_kept += 1
        print(f"\nCleanup done — removed {total_removed} media file(s), "
              f"kept {total_kept} (no transcript yet).")
        return

    # One normalised value for the model choice and for both engines.
    args.language = normalize_language(args.language)

    # Precedence: --model > WHISPER_MODEL env > kk-turbo for --language kk > large-v3.
    # Previously --model was applied ONLY to faster-whisper, so on Apple Silicon
    # (which always picks MlxBackend) it was silently ignored.
    backend_name = pick_backend_name(args.backend)
    try:
        model, note = resolve_model(
            args.language, args.model, os.environ.get("WHISPER_MODEL"), backend_name)
    except ModelFolderMissing as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(2)
    if note:
        print(f"Note: {note}", file=sys.stderr)
        print("  Falling back to large-v3 for this run.", file=sys.stderr)
    backend = select_backend(args.backend, model)
    backend.initial_prompt = args.initial_prompt or None
    if args.compute_type and isinstance(backend, FasterWhisperBackend):
        backend.compute_type = args.compute_type
    print(f"Using backend: {backend.name}")
    print(f"Using model: {backend.model_label}")
    print(f"Resources: {_resource_line()}")

    _require_disk()  # fail fast, before loading anything

    # Where the lock lives depends on how long the model stays resident:
    #   MlxBackend    — fresh mlx_whisper subprocess per file/chunk, nothing resident in
    #                   between, so it locks per invocation (see MlxBackend.transcribe_file)
    #                   and a long batch never blocks the other caller for more than a chunk.
    #   FasterWhisper — caches the model in-process until exit (transcribe.py `_load`), so
    #                   it has no choice but to hold the lock for the whole batch.
    # Gather every file up front so the progress view knows the true total
    # across all targets, not just the current folder.
    plan: list[tuple[Path, ProgressLog]] = []
    for target in targets:
        log_dir = target if target.is_dir() else target.parent
        progress = ProgressLog(log_dir / ".transcribe_done.log")
        files = _collect_files(target)
        if not files:
            if target.is_dir():
                print(f"No audio/video files found in: {target}")
            continue
        if target.is_dir():
            print(f"Found {len(files)} file(s) to transcribe in: {target}")
        for audio in files:
            plan.append((audio, progress))

    total = len(plan)
    run_events.batch_start("transcribe", total)
    ok = failed = skipped = 0

    hold_batch_lock = isinstance(backend, FasterWhisperBackend)
    with (whisper_lock() if hold_batch_lock else contextlib.nullcontext()):
        for index, (audio, progress) in enumerate(plan, 1):
            run_events.item_start("transcribe", index, total, audio.name)
            # One bad file must not abort the whole batch — count it and move on.
            try:
                status = _transcribe_file(
                    backend, audio, args.language, progress,
                    delete_after=args.delete_after, srt=args.srt,
                )
            except Exception as e:
                failed += 1
                print(f"Error transcribing {audio.name}: {e}", file=sys.stderr)
                run_events.item_fail("transcribe", index, total, audio.name, str(e))
                continue
            if status == "skipped":
                skipped += 1
                run_events.item_skip("transcribe", index, total, audio.name)
            else:
                ok += 1
                run_events.item_done("transcribe", index, total, audio.name)

    run_events.summary("transcribe", ok, failed, skipped, total)
    print("")
    print(f"=== All done — {ok} ok, {failed} failed, {skipped} skipped "
          f"(of {total}) ===")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
