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


def _trim_segment(seg, stem: str):
    """One segment (start, end, text, words) without its loops: the same tuple when there is
    none (bytes untouched), None when nothing is left. A trimmed segment ends where its last
    remaining word ends; its text is rebuilt from the remaining words. A segment without
    words is judged by the words of its text and keeps its marks."""
    start, end, text, seg_words = seg
    seg_words = list(seg_words or ())
    texts = [str(w[0] or "") for w in seg_words] if seg_words else text.split()
    kept, loops = find_loops(texts)
    if not loops:
        return seg
    for unit, reps, first, last in loops:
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


# ---------------------------------------------------------------------------
# Word timings — <name>.words.json
# ---------------------------------------------------------------------------

def _word_entry(word, start, end, prob) -> dict | None:
    """One `{"w","start","end","p"}` record; None for an empty or untimed word."""
    text = str(word).strip()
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
    segments = list(segments)
    kept = [t for t in (_trim_segment(seg, stem) for seg in segments
                        if not is_hallucination(seg[2]))
            if t is not None and not is_hallucination(t[2])]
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

    def transcribe_file(self, audio: Path, out_dir: Path, language: str | None,
                        srt: bool = False) -> Path:
        # The CLI writes only its .json (segments + word timings) into a private temp dir;
        # .txt, .srt and .words.json are then built from those segments by the same
        # function faster-whisper uses. The CLI's own .txt/.srt are never produced, and a
        # user's `<name>.vtt` next to the media is never hit.
        work_dir = Path(tempfile.mkdtemp(prefix=".whisper-", dir=str(out_dir)))
        cmd = [
            self.exe, str(audio),
            "--output-dir", str(work_dir),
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
        # Lock scope = exactly the window where the 2.9 GB model is resident, i.e. this
        # subprocess. Deliberately NOT the whole batch: a multi-hour mass run would then
        # starve pako's bot, and a voice message would hang until the lock timeout instead
        # of slipping in between chunks. Per-invocation keeps the one-model-at-a-time
        # guarantee while letting the two callers interleave.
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
        _write_transcript_files(out_dir, audio.stem, _segments_from_mlx_json(data),
                                data.get("language") or language, self.model,
                                srt=srt, mlx_cli_rules=True)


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

    def transcribe_file(self, audio: Path, out_dir: Path, language: str | None,
                        srt: bool = False) -> Path:
        model = self._load()
        segments, info = model.transcribe(
            str(audio),
            language=language,
            initial_prompt=self.initial_prompt or None,
            hotwords=self.initial_prompt or None,   # every window, not only the first (mlx has no equivalent)
            condition_on_previous_text=False,
            compression_ratio_threshold=1.8,
            temperature=0.0,
            word_timestamps=True,
            hallucination_silence_threshold=2.0,
        )
        raw_segments = [(seg.start, seg.end, seg.text,
                         [(w.word, w.start, w.end, w.probability) for w in seg.words or ()])
                        for seg in segments]
        return _write_transcript_files(
            out_dir, audio.stem, raw_segments,
            getattr(info, "language", None) or language, self.model_name, srt=srt)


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
