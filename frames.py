#!/usr/bin/env python3
"""Key frames + on-screen text (OCR) from videos, lined up with the timed transcript.

For every video `<dir>/<name>.mp4` this writes:
  <dir>/<name>_frames/HH-MM-SS.jpg   a frame per scene change, plus at least one every
                                     --interval seconds so a slow scroll or a slide that
                                     builds up bullet by bullet is still caught
  <dir>/<name>_frames/index.json     per frame: time, file, OCR lines (machine-readable)
  <dir>/<name>.frames.md             timeline: each frame, the text on screen and — when
                                     <name>.srt exists — what was said until the next frame

The speech column comes from `transcribe.py --srt`. Order doesn't matter: once the .srt
appears, re-running frames.py only re-renders the .md and reuses the frames and OCR.

OCR is the macOS Vision framework (pyobjc-framework-Vision): offline, ~250 MB peak, no
model download. That is why it does NOT take Whisper's global lock — it is nowhere near
the 2.9 GB that makes two concurrent models dangerous on an 8 GB Mac. On other systems,
or without the package, frames are still extracted, just without text.
"""
from __future__ import annotations

import argparse
import bisect
import difflib
import json
import math
import re
import select
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

import numpy as np

# The GUI runs this file in-process (runpy) and the .app ships it as a data file, so
# the sibling transcribe.py is only importable once this folder is on sys.path.
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from transcribe import _probe_seconds, _read_srt  # noqa: E402 — shared .srt reader

try:
    import run_events
except Exception:  # pragma: no cover - same fallback as transcribe.py
    class _NoEvents:
        def __getattr__(self, _name):
            return lambda *a, **k: None
    run_events = _NoEvents()

VIDEO_EXTENSIONS = ("mp4", "m4v", "mkv", "webm", "mov", "avi")
MAX_WIDTH = 1920          # downscale 4K frames — OCR gains nothing past this
MIN_CONFIDENCE = 0.3      # Vision's per-line confidence; below this it is mostly noise
PERSISTENT_SHARE = 0.6    # a line on >= 60% of frames is chrome (logo, URL bar, footer)
INDEX_VERSION = 2
MIN_FLOOR_FRAMES = 6      # short videos (reels) get a tighter floor: at least ~6 picks

# Repeat detection asks WHERE the picture changed and whether the TEXT there changed.
# Neither signal works alone (measured on real screen recordings): a coarse image hash
# sees no difference between two tabs of the same popup, and OCR of small text jitters
# so much that an unchanged slide scored lower word overlap (0.55) than two genuinely
# different screens (0.65). Text confined to the changed area is stable enough.
# At 64x36 a typed-in form field or a different dialog title changed no cell at all.
GRID_W, GRID_H = 128, 72  # grayscale thumbnail the pictures are compared on
PIXEL_DELTA = 12          # gray-level change (of 255) that marks a thumbnail cell as changed
MAX_CHANGED = 0.25        # more than this share of cells changed → a different screen
NO_TEXT_MAX_CHANGED = 0.02  # without OCR nothing tells a new popup from a cursor — be strict
LINE_MATCH = 0.6          # a line this alike to one in the other frame is the same line, re-read
MIN_LETTERS = 4           # shorter lines ("«0G%", "TO 80") are mostly OCR noise from toolbars

# transcribe.py language codes → Vision recognition languages. Kazakh has no Vision
# model; its Cyrillic reads well enough through Russian.
_VISION_LANGS = {
    "ru": "ru-RU", "en": "en-US", "uk": "uk-UA", "kk": "ru-RU", "tr": "tr-TR",
    "ar": "ar-SA", "de": "de-DE", "fr": "fr-FR", "es": "es-ES", "it": "it-IT",
    "pt": "pt-BR", "zh": "zh-Hans", "ja": "ja-JP", "ko": "ko-KR",
}


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------

def _has_video_stream(path: Path) -> bool:
    """True for real video; False for audio, including audio with cover art.

    `V` (capital) selects video streams that are NOT attached pictures, so an .m4a
    with album art does not count as a video.
    """
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "V",
         "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    return bool(out.stdout.strip())


def _collect_videos(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    files: list[Path] = []
    for ext in VIDEO_EXTENSIONS:
        files.extend(target.rglob(f"*.{ext}"))
        files.extend(target.rglob(f"*.{ext.upper()}"))
    target_parts = len(target.parts)
    # Same rule as transcribe.py: skip hidden dirs (chunks, partial frame dirs, .git).
    files = [f for f in files if not any(p.startswith(".") for p in f.parts[target_parts:-1])]
    return sorted({str(f.resolve()): f for f in files}.values())


# ---------------------------------------------------------------------------
# Extraction (ffmpeg)
# ---------------------------------------------------------------------------

def _hms(seconds: float, sep: str = ":") -> str:
    s = int(seconds)
    return f"{s // 3600:02d}{sep}{s % 3600 // 60:02d}{sep}{s % 60:02d}"


def _thumbnails(out_dir: Path) -> np.ndarray | None:
    """GRID_H x GRID_W grayscale of every f_NNNNN.jpg in order — one ffmpeg call for all."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(out_dir / "f_%05d.jpg"),
         "-vf", f"scale={GRID_W}:{GRID_H}:flags=area,format=gray", "-f", "rawvideo", "-"],
        capture_output=True,
    ).stdout
    count = len(raw) // (GRID_W * GRID_H)
    if not count:
        return None
    grid = np.frombuffer(raw[:count * GRID_W * GRID_H], np.uint8)
    return grid.reshape(count, GRID_H, GRID_W).astype(np.int16)


def _extract_frames(video: Path, out_dir: Path, interval: float, scene: float,
                    min_gap: float, max_frames: int) -> tuple[list[tuple[float, Path]], np.ndarray | None]:
    """Write key frames into out_dir; return ((time, path) in time order, thumbnails).

    select keeps: the first frame; a scene change at least min_gap after the last
    pick; and, as a floor, a frame interval seconds after the last pick. mpdecimate
    then drops picks that look the same as the previous kept one, so a static slide
    yields one frame, not one per interval.
    """
    expr = f"isnan(prev_selected_t)+gt(scene\\,{scene})*gte(t-prev_selected_t\\,{min_gap})"
    if interval > 0:
        expr += f"+gte(t-prev_selected_t\\,{interval})"
    vf = f"select='{expr}',mpdecimate,scale='min({MAX_WIDTH},iw)':-2,showinfo"
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-nostdin", "-y", "-i", str(video),
         "-map", "0:V:0", "-an", "-sn", "-dn", "-vf", vf, "-fps_mode", "vfr",
         "-q:v", "3", "-frames:v", str(max_frames), str(out_dir / "f_%05d.jpg")],
        capture_output=True, text=True, errors="replace",
    )
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-3:])
        raise RuntimeError(f"ffmpeg failed: {tail}")

    times = [float(m) for m in re.findall(
        r"Parsed_showinfo.*?pts_time:\s*([0-9.]+)", proc.stderr)]
    files = sorted(out_dir.glob("f_*.jpg"))
    if len(times) != len(files):
        print(f"  Warning: {len(files)} frames but {len(times)} timestamps — "
              "pairing the shorter list.")
    thumbs = _thumbnails(out_dir)
    if thumbs is not None and len(thumbs) != len(files):
        thumbs = None
    if thumbs is None:
        print("  Warning: could not read the frames back — repeats will not be removed.")
    frames: list[tuple[float, Path]] = []
    for t, f in zip(times, files):
        name = _hms(t, "-")
        dest = out_dir / f"{name}.jpg"
        n = 2
        while dest.exists():  # two picks in one second (min_gap < 1)
            dest = out_dir / f"{name}_{n}.jpg"
            n += 1
        f.rename(dest)
        frames.append((t, dest))
    for leftover in out_dir.glob("f_*.jpg"):
        leftover.unlink()
    if thumbs is not None:
        thumbs = thumbs[:len(frames)]
    return frames, thumbs


# ---------------------------------------------------------------------------
# OCR (macOS Vision)
# ---------------------------------------------------------------------------

def _vision_languages(language: str | None, override: str | None) -> list[str]:
    if override:
        return [code.strip() for code in override.split(",") if code.strip()]
    langs = [_VISION_LANGS.get(language or "", "ru-RU"), "en-US"]
    return list(dict.fromkeys(langs))


def _top_left_box(x: float, y: float, width: float, height: float
                  ) -> tuple[float, float, float, float]:
    """Vision's (x, y, w, h) with the origin at the BOTTOM-left → (x0, y0, x1, y1)
    with the origin at the top-left, all as shares of the frame."""
    return x, 1 - (y + height), x + width, 1 - y


def _make_ocr(languages: list[str], auto_detect: bool):
    """Return ocr(path) -> [(line, (x0, y0, x1, y1))] in reading order, or None if
    unavailable. Boxes are 0..1 with the origin top-left, like the thumbnails."""
    try:
        import objc
        import Vision
        from Foundation import NSURL
    except Exception:
        return None

    probe = Vision.VNRecognizeTextRequest.alloc().init()
    probe.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    supported, _err = probe.supportedRecognitionLanguagesAndReturnError_(None)
    supported = set(supported or [])
    unknown = [code for code in languages if code not in supported]
    if unknown:
        print(f"  OCR: Vision has no model for {', '.join(unknown)} — ignoring "
              f"(available: {', '.join(sorted(supported))})")
    languages = [code for code in languages if code in supported] or ["en-US"]

    def ocr(path: Path) -> list[tuple[str, tuple[float, float, float, float]]]:
        with objc.autorelease_pool():
            req = Vision.VNRecognizeTextRequest.alloc().init()
            req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
            req.setUsesLanguageCorrection_(True)
            req.setRecognitionLanguages_(languages)
            if auto_detect and hasattr(req, "setAutomaticallyDetectsLanguage_"):
                req.setAutomaticallyDetectsLanguage_(True)
            handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(
                NSURL.fileURLWithPath_(str(path)), None)  # {} raises "key does not exist" on macOS 27
            ok, err = handler.performRequests_error_([req], None)
            if not ok:
                raise RuntimeError(str(err))
            rows = []
            for obs in req.results() or []:
                candidates = obs.topCandidates_(1)
                if not candidates or candidates[0].confidence() < MIN_CONFIDENCE:
                    continue
                text = " ".join(str(candidates[0].string()).split())
                if not text:
                    continue
                box = obs.boundingBox()  # normalised, origin bottom-left
                x0, y0, x1, y1 = _top_left_box(box.origin.x, box.origin.y,
                                               box.size.width, box.size.height)
                # Band by 1% of height so words on one visual line sort left-to-right.
                rows.append((round(y0, 2), x0, text, (x0, y0, x1, y1)))
            rows.sort()
            return [(row[2], row[3]) for row in rows]

    ocr.languages = languages
    return ocr


OCR_TIMEOUT = 30  # seconds for one frame; a deadlocked Vision call never returns


class _OcrWorker:
    """ocr(path) run in a child process that is killed and replaced when a call hangs.

    On macOS 27 VNRecognizeTextRequest sometimes never returns — a semaphore inside
    TextRecognition waits forever, after a hundred or so frames in one process. The
    same frame reads fine in a fresh process, and a hung call can only be stopped by
    killing its process.
    """

    def __init__(self, languages: list[str], auto_detect: bool):
        self.languages = languages
        self._cmd = [sys.executable, str(Path(__file__).resolve()), "--ocr-worker",
                     ",".join(languages)] + (["--ocr-auto"] if auto_detect else [])
        self._proc: subprocess.Popen | None = None

    def close(self) -> None:
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait()
            self._proc = None

    def _ask(self, path: Path) -> list:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                self._cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1)
        self._proc.stdin.write(f"{path}\n")
        self._proc.stdin.flush()
        # One request, one reply line: nothing is left in the pipe's read buffer, so
        # select on the raw fd sees exactly whether the reply has arrived.
        ready, _, _ = select.select([self._proc.stdout], [], [], OCR_TIMEOUT)
        line = self._proc.stdout.readline() if ready else ""
        if not line:
            self.close()
            raise TimeoutError(f"no answer in {OCR_TIMEOUT} s" if not ready else "worker exited")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return [(text, tuple(box)) for text, box in reply["rows"]]

    def __call__(self, path: Path) -> list:
        try:
            return self._ask(path)
        except TimeoutError:
            return self._ask(path)  # a fresh process reads the same frame fine


def _ocr_worker_main(argv: list[str]) -> None:
    """Child side of _OcrWorker: a frame path per stdin line → one JSON line on stdout."""
    out, sys.stdout = sys.stdout, sys.stderr  # keep stray prints off the reply channel
    ocr = _make_ocr(argv[0].split(","), auto_detect="--ocr-auto" in argv[1:])
    for line in sys.stdin:
        try:
            if ocr is None:
                raise RuntimeError("OCR unavailable")
            reply = {"rows": [[text, list(box)] for text, box in ocr(Path(line.rstrip("\n")))]}
        except Exception as e:
            reply = {"error": str(e)}
        out.write(json.dumps(reply, ensure_ascii=False) + "\n")
        out.flush()


# ---------------------------------------------------------------------------
# Index + timeline
# ---------------------------------------------------------------------------

def _persistent_lines(frames: list[dict]) -> list[str]:
    """Lines on most frames — browser chrome, channel logo, slide footer."""
    if len(frames) < 5:
        return []
    counts: dict[str, int] = {}
    for frame in frames:
        for line in set(frame["lines"]):
            counts[line] = counts.get(line, 0) + 1
    need = PERSISTENT_SHARE * len(frames)
    return sorted(line for line, n in counts.items() if n >= need)


def _text_in(frame: dict, mask: np.ndarray) -> list[str]:
    """The frame's OCR lines whose box touches a True cell of mask."""
    hit = []
    for line, (x0, y0, x1, y1) in zip(frame["lines"], frame["boxes"]):
        r0, c0 = int(y0 * GRID_H), int(x0 * GRID_W)
        r1 = max(r0 + 1, math.ceil(y1 * GRID_H))
        c1 = max(c0 + 1, math.ceil(x1 * GRID_W))
        if mask[r0:r1, c0:c1].any():
            hit.append(line)
    return hit


def _has_new_line(lines: list[str], other: list[str]) -> bool:
    """Does any of lines (real words, not toolbar noise) appear nowhere in other?

    Matched against ALL of the other frame's lines, not just its changed area: OCR
    boxes wobble, and the same line read a few pixels off is still the same line.
    """
    for line in lines:
        if sum(ch.isalpha() for ch in line) < MIN_LETTERS:
            continue
        if not any(difflib.SequenceMatcher(None, line, seen).ratio() >= LINE_MATCH
                   for seen in other):
            return True
    return False


def _same_screen(a: dict, b: dict, grid_a: np.ndarray, grid_b: np.ndarray,
                 have_text: bool) -> bool:
    changed = np.abs(grid_a - grid_b) > PIXEL_DELTA
    share = changed.mean()
    if share > MAX_CHANGED:
        return False
    # A frame whose OCR failed has no lines, which would read as "no text changed".
    if not have_text or not (a.get("read", True) and b.get("read", True)):
        return share <= NO_TEXT_MAX_CHANGED
    if share == 0:
        return True
    # Grow the changed area by one cell: a line sitting right at its edge counts.
    near = changed.copy()
    near[1:] |= changed[:-1]
    near[:-1] |= changed[1:]
    near[:, 1:] |= changed[:, :-1]
    near[:, :-1] |= changed[:, 1:]
    # A cursor, a presenter's camera or a spinner changes pixels but brings no new
    # text; a new popup tab, a typed-in field or an error toast does.
    return not (_has_new_line(_text_in(a, near), b["lines"])
                or _has_new_line(_text_in(b, near), a["lines"]))


def _drop_repeats(frames: list[dict], thumbs: np.ndarray | None, have_text: bool,
                  frames_dir: Path) -> list[dict]:
    """Remove frames that show a screen already kept, so nothing reads it twice.

    mpdecimate only drops pixel-identical neighbours; a moving cursor, a presenter's
    camera or going back to an earlier slide all survive it. Here every frame is
    compared with ALL kept frames, newest first (see _same_screen):
      - the screen that is still up → folded into its section, which takes the NEWER
        picture: a slide that built up or a page that finished loading shows its
        final state; an unread picture (no OCR) never replaces or swallows a
        read one, and a read picture is never reduced to a reference to an
        unread one;
      - a screen from earlier → an entry {"t", "same_as": file}, so the speech at
        that time keeps its place, but there is no second image.
    """
    if thumbs is None:
        return frames
    entries: list[dict] = []
    kept: list[int] = []  # index into frames of each screen's current picture
    for i, frame in enumerate(frames):
        match = next((k for k in reversed(kept)
                      if _same_screen(frame, frames[k], thumbs[i], thumbs[k], have_text)), None)
        if match is None:
            entries.append(frame)
            kept.append(i)
            continue
        last = entries[-1]
        if last is frames[match]:
            if last.get("read", True) and not frame.get("read", True):
                # An unread frame has no OCR text; folding it in would lose the
                # text the previous frame already has, so keep that one.
                (frames_dir / frame["file"]).unlink(missing_ok=True)
                continue
            (frames_dir / last["file"]).unlink(missing_ok=True)
            frames[i] = entries[-1] = dict(frame, t=last["t"])
            kept[kept.index(match)] = i
            continue
        if frame.get("read", True) and not frames[match].get("read", True):
            # A read frame must not become `same_as` of an unread screen: that
            # would lose its OCR text. Keep it as its own entry.
            entries.append(frame)
            kept.append(i)
            continue
        (frames_dir / frame["file"]).unlink(missing_ok=True)
        if last.get("same_as") != frames[match]["file"]:
            entries.append({"t": frame["t"], "same_as": frames[match]["file"]})
    return entries


def _write_timeline(video: Path, index: dict, frames_dir: Path, md_path: Path,
                    srt_path: Path) -> None:
    frames = index["frames"]
    persistent = set(index.get("persistent", []))
    cues = _read_srt(srt_path) if srt_path.exists() else []
    starts = [frame["t"] for frame in frames]
    speech: list[list[str]] = [[] for _ in frames]
    for start, _end, text in cues:
        slot = max(bisect.bisect_right(starts, start) - 1, 0)
        speech[slot].append(" ".join(text.split()))

    def fence(lines: list[str]) -> str:
        mark = "~~~~" if any("```" in line for line in lines) else "```"
        return "\n".join([mark + "text", *lines, mark])

    p = index["params"]
    interval = index.get("interval", p["interval"])
    floor = f", at least one every {interval:g} s" if interval > 0 else ""
    ocr = ", ".join(p["ocr_languages"]) + " (macOS Vision)" if p["ocr_languages"] else "off"
    images = [frame for frame in frames if "file" in frame]
    shown_at = {frame["file"]: frame["t"] for frame in images}
    repeats = index["picked"] - len(images)
    out = [
        f"# {video.stem} — frames",
        "",
        f"- Video: `{video.name}` ({_hms(index['duration'])})",
        f"- Frames: {len(images)} in `{frames_dir.name}/` — {index['picked']} picked "
        f"(scene change > {p['scene']:g}{floor}), {repeats} repeat(s) of an earlier screen left out",
        f"- OCR: {ocr}",
        f"- Speech: `{srt_path.name}`" if cues else
        f"- Speech: none yet — run `transcribe.py --srt` on the video, then frames.py again",
        "",
    ]
    if persistent:
        out += ["**On most frames** (left out below):", "", fence(sorted(persistent)), ""]

    for i, frame in enumerate(frames):
        until = frames[i + 1]["t"] if i + 1 < len(frames) else index["duration"]
        out += [f"## {_hms(frame['t'])} – {_hms(until)}", ""]
        if "same_as" in frame:
            out += [f"*Same screen as {_hms(shown_at[frame['same_as']])}.*", ""]
        else:
            image = quote(f"{frames_dir.name}/{frame['file']}")
            out += [f"![{_hms(frame['t'])}]({image})", ""]
            own = [line for line in frame["lines"] if line not in persistent]
            if own:
                out += [fence(own), ""]
        if speech[i]:
            out += ["> " + " ".join(speech[i]), ""]
    md_path.write_text("\n".join(out), encoding="utf-8")


# ---------------------------------------------------------------------------
# <name>.frames.json — machine-readable twin of .frames.md
# ---------------------------------------------------------------------------

FRAMES_JSON_VERSION = 1


def _build_frames_json(index: dict) -> dict | None:
    """Per kept screen: time, OCR lines and their boxes.

    Boxes are [x0, y0, x1, y1] as shares of the frame, 0..1, origin top-left (Vision's
    bottom-left origin is flipped in _make_ocr). A `same_as` entry (a screen shown
    before) carries the lines of the picture it points to. None when the index was
    written by an older version that dropped the boxes.
    """
    frames = index.get("frames", [])
    if any("file" in f and "boxes" not in f for f in frames):
        return None
    by_file = {f["file"]: f for f in frames if "file" in f}

    def lines_of(frame: dict) -> list[dict]:
        return [{"text": text, "box": [round(float(v), 4) for v in box]}
                for text, box in zip(frame.get("lines", []), frame.get("boxes", []))]

    out = []
    for f in frames:
        entry = {"t": f["t"]}
        if "file" in f:
            entry["file"] = f["file"]
            entry["lines"] = lines_of(f)
        else:
            entry["same_as"] = f.get("same_as")
            entry["lines"] = lines_of(by_file.get(f.get("same_as"), {}))
        out.append(entry)
    return {"version": FRAMES_JSON_VERSION, "source": index.get("source"),
            "duration": index.get("duration"),
            "ocr": bool(index.get("params", {}).get("ocr_languages")),
            "frames": out}


def _write_frames_json(index: dict, path: Path) -> bool:
    doc = _build_frames_json(index)
    if doc is None:
        return False
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return True


# ---------------------------------------------------------------------------
# Per-video flow
# ---------------------------------------------------------------------------

def _process(video: Path, params: dict, ocr, force: bool) -> tuple[str, str]:
    """Return (status, note); status is "done" | "skipped". Raises on failure."""
    frames_dir = video.parent / f"{video.stem}_frames"
    index_path = frames_dir / "index.json"
    md_path = video.parent / f"{video.stem}.frames.md"
    json_path = video.parent / f"{video.stem}.frames.json"
    srt_path = video.parent / f"{video.stem}.srt"

    index = None
    if index_path.exists() and not force:
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            index = None
        if index and (index.get("version") != INDEX_VERSION or index.get("params") != params):
            print("  Settings changed since the last run — extracting again.")
            index = None

    if index is not None:
        stale = (not md_path.exists()
                 or (not json_path.exists() and _build_frames_json(index) is not None)
                 or (srt_path.exists() and srt_path.stat().st_mtime > md_path.stat().st_mtime))
        if not stale:
            print(f"Skipping (frames already done): {video.name}")
            if not json_path.exists():
                print("  .frames.json нет: индекс старый, нужен --force")
            return "skipped", "кадры уже есть"
        _write_timeline(video, index, frames_dir, md_path, srt_path)
        _write_frames_json(index, json_path)
        print(f"  Re-rendered timeline with the current transcript: {md_path}")
        return "done", "таймлайн обновлён"

    if not _has_video_stream(video):
        print(f"Skipping (no video stream): {video.name}")
        return "skipped", "нет видео"

    duration = _probe_seconds(video) or 0.0
    print("")
    print(f"=== {video.name} ({_hms(duration)}) ===")
    # Work in a hidden dir and swap it in at the end, so an interrupted run never
    # leaves a half-filled <name>_frames/ that the next run would mistake for done.
    partial = video.parent / f".{video.stem}_frames.partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir()
    try:
        print("  Picking key frames...")
        # A 20-second reel never reaches a 30 s floor and would get one frame.
        interval = params["interval"]
        if interval > 0 and duration > 0:
            interval = round(min(interval, max(1.0, duration / MIN_FLOOR_FRAMES)), 1)
        picked, thumbs = _extract_frames(video, partial, interval, params["scene"],
                                         params["min_gap"], params["max_frames"])
        print(f"  {len(picked)} frame(s)")
        if len(picked) >= params["max_frames"]:
            print(f"  Hit --max-frames {params['max_frames']} — the rest of the video "
                  "has no frames. Raise it or the --scene threshold.")

        frames: list[dict] = []
        for n, (t, path) in enumerate(picked, 1):
            found: list = []
            read = ocr is None
            if ocr is not None:
                try:
                    found = ocr(path)
                    read = True
                except Exception as e:
                    print(f"  OCR failed on {path.name}: {e}")
            frames.append({"t": round(t, 3), "file": path.name,
                           "lines": [line for line, _box in found],
                           "boxes": [box for _line, box in found], "read": read})
            if ocr is not None and (n % 25 == 0 or n == len(picked)):
                print(f"  OCR {n}/{len(picked)}")

        frames = _drop_repeats(frames, thumbs, ocr is not None, partial)
        for frame in frames:
            frame.pop("read", None)  # boxes stay: .frames.json is written from the index
        images = [frame for frame in frames if "file" in frame]
        print(f"  {len(images)} distinct screen(s), {len(picked) - len(images)} repeat(s) removed")
        persistent = _persistent_lines(images)
        index = {
            "version": INDEX_VERSION,
            "source": video.name,
            "duration": round(duration, 3),
            "params": params,
            "interval": interval,
            "picked": len(picked),
            "persistent": persistent,
            "frames": frames,
        }
        (partial / "index.json").write_text(
            json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise

    shutil.rmtree(frames_dir, ignore_errors=True)
    partial.rename(frames_dir)
    _write_timeline(video, index, frames_dir, md_path, srt_path)
    _write_frames_json(index, json_path)
    print(f"  Frames: {frames_dir}")
    print(f"  Timeline: {md_path}")
    return "done", f"кадров: {len(images)} (повторов убрано: {index['picked'] - len(images)})"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract key frames from videos, OCR the text on them, and line "
                    "them up with the timed transcript (<name>.srt from transcribe.py --srt).",
    )
    parser.add_argument("inputs", nargs="+", help="Video files or folders (folders processed recursively)")
    parser.add_argument("--interval", type=float, default=30,
                        help="At least one frame every N seconds even without a scene change "
                             "(default 30; 0 = scene changes only)")
    parser.add_argument("--scene", type=float, default=0.25,
                        help="Scene-change threshold 0..1 — lower catches smaller changes "
                             "(default 0.25)")
    parser.add_argument("--min-gap", type=float, default=2,
                        help="Minimum seconds between scene-change frames (default 2) — "
                             "keeps transitions and animations from spawning bursts")
    parser.add_argument("--max-frames", type=int, default=400, help="Cap per video (default 400)")
    parser.add_argument("--language", default=None,
                        help="Language of the on-screen text, same codes as transcribe.py "
                             "(ru, en, ar, ...). Default: Russian + English.")
    parser.add_argument("--ocr-langs", default=None,
                        help="Explicit Vision languages, comma-separated, in priority order "
                             "(e.g. ar-SA,ru-RU). Overrides --language.")
    parser.add_argument("--no-ocr", action="store_true", help="Only extract frames")
    parser.add_argument("--force", action="store_true", help="Extract again even if frames exist")
    args = parser.parse_args()

    if args.interval and args.interval < 1:
        parser.error("--interval must be 0 or at least 1 second")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        print("Error: ffmpeg and ffprobe are required.", file=sys.stderr)
        print("  macOS: brew install ffmpeg   Linux: apt-get install ffmpeg", file=sys.stderr)
        sys.exit(1)

    ocr = None
    if not args.no_ocr:
        languages = _vision_languages(args.language, args.ocr_langs)
        auto_detect = not (args.language or args.ocr_langs)
        ocr = _make_ocr(languages, auto_detect)
        # The frozen .app has no standalone python to run the worker with, and spawning
        # its binary adds a second Dock icon (see the transcribe_tool/jobs/job_runner.py
        # docstring), so OCR stays in-process there: NO timeout, a hung Vision call hangs the job.
        if ocr is not None and not getattr(sys, "frozen", False):
            ocr = _OcrWorker(ocr.languages, auto_detect)
        if ocr is None:
            print("OCR unavailable (needs macOS + pyobjc-framework-Vision: "
                  ".venv/bin/pip install pyobjc-framework-Vision) — extracting frames only.")
        else:
            print(f"OCR: {', '.join(ocr.languages)} (macOS Vision)")
    params = {
        "interval": args.interval, "scene": args.scene, "min_gap": args.min_gap,
        "max_frames": args.max_frames,
        "ocr_languages": ocr.languages if ocr is not None else [],
    }

    plan: list[Path] = []
    for inp in args.inputs:
        target = Path(inp).expanduser().resolve()
        if not target.exists():
            print(f"Error: not found: {target}", file=sys.stderr)
            sys.exit(1)
        videos = _collect_videos(target)
        if target.is_dir():
            print(f"Found {len(videos)} video(s) in: {target}")
        plan.extend(videos)

    total = len(plan)
    run_events.batch_start("frames", total)
    ok = failed = skipped = 0
    try:
        for index, video in enumerate(plan, 1):
            run_events.item_start("frames", index, total, video.name)
            try:
                status, note = _process(video, params, ocr, args.force)
            except Exception as e:
                failed += 1
                print(f"Error on {video.name}: {e}", file=sys.stderr)
                run_events.item_fail("frames", index, total, video.name, str(e))
                continue
            if status == "skipped":
                skipped += 1
                run_events.item_skip("frames", index, total, video.name, note)
            else:
                ok += 1
                run_events.item_done("frames", index, total, video.name, note)
    finally:
        if isinstance(ocr, _OcrWorker):
            ocr.close()

    run_events.summary("frames", ok, failed, skipped, total)
    print("")
    print(f"=== All done — {ok} ok, {failed} failed, {skipped} skipped (of {total}) ===")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--ocr-worker"]:
        _ocr_worker_main(sys.argv[2:])
    else:
        main()
