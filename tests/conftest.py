"""Shared paths and helpers. Slow tests run Whisper / Vision on real media."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PYTHON = REPO / ".venv" / "bin" / "python"
BASELINE_COMMIT = "8e51522"  # transcribe.py before .words.json existed (AC-2.3)

FIXTURES = Path(os.environ.get(
    "HARNESS_FIXTURES",
    Path.home() / "programming" / "video-harness" / "tests" / "fixtures" / "out"))


def run_tool(script: str | Path, *args: str | Path, python: Path = PYTHON) -> str:
    proc = subprocess.run([str(python), "-I", str(script), *map(str, args)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    return proc.stdout


@pytest.fixture(scope="session")
def talk_raw() -> Path:
    path = FIXTURES / "talk_raw.mp4"
    if not path.exists():
        pytest.skip(f"{path} missing — run video-harness tests/fixtures/make_fixtures.py")
    return path


@pytest.fixture(scope="session")
def reel_ref() -> Path:
    path = FIXTURES / "reel_ref.mp4"
    if not path.exists():
        pytest.skip(f"{path} missing — run video-harness tests/fixtures/make_fixtures.py")
    return path


@pytest.fixture(scope="session")
def titled_reel(reel_ref, tmp_path_factory):
    """reel_ref.mp4 with two caption lines burned in at known places (AC-2.4).

    The system ffmpeg has no drawtext, so the lines are drawn into a transparent PNG
    with AppKit (JXA) and put on the video with `overlay`. The script prints where
    each line went: [{"text", "box": [x0, y0, x1, y1]}], shares of the frame, origin
    top-left. Returns (video_path, placed_lines).
    """
    if sys.platform != "darwin":
        pytest.skip("needs macOS (AppKit overlay + Vision OCR)")
    work = tmp_path_factory.mktemp("titled")
    png = work / "titles.png"
    placed = json.loads(subprocess.run(
        ["osascript", "-l", "JavaScript", str(Path(__file__).parent / "titled_overlay.jxa.js"),
         str(png)], capture_output=True, text=True, check=True).stdout)
    video = work / "titled.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(reel_ref), "-i", str(png),
         "-filter_complex", "[0:v][1:v]overlay=0:0:format=auto,format=yuv420p[v]",
         "-map", "[v]", "-an", "-c:v", "libx264", "-crf", "18", str(video)], check=True)
    return video, placed


@pytest.fixture
def words_hold_their_span(monkeypatch):
    """For tests whose made-up words stand for whole stretches of speech (a 5 s "word"): the
    limit on how long a word holds speech (`transcribe.WORD_HOLD_MAX_S`) is lifted, so they keep
    testing their own rule. The limit itself is tested on its own, with words of real length."""
    import transcribe
    monkeypatch.setattr(transcribe, "WORD_HOLD_MAX_S", 3600.0)
