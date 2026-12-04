"""Slow tests: real Whisper (both backends) and Vision OCR on the stage-1 fixtures.

    .venv/bin/python -m pytest -m slow        # these
    .venv/bin/python -m pytest -m "not slow"  # the fast ones only
"""
from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from conftest import BASELINE_COMMIT, PYTHON, REPO, run_tool

pytestmark = pytest.mark.slow
BACKENDS = ["mlx", "faster-whisper"]


def transcribe(script, media, backend):
    return run_tool(script, "--backend", backend, "--srt", "--language", "ru", media)


@pytest.mark.parametrize("backend", BACKENDS)
def test_words_json_on_talk_raw(talk_raw, tmp_path, backend):
    """AC-2.1"""
    media = tmp_path / "talk_raw.mp4"
    shutil.copy(talk_raw, media)
    transcribe(REPO / "transcribe.py", media, backend)

    doc = json.loads((tmp_path / "talk_raw.words.json").read_text(encoding="utf-8"))
    words, segments = doc["words"], doc["segments"]
    assert doc["language"] == "ru" and doc["model"] and words and segments
    assert all(w["start"] < w["end"] for w in words)
    assert all(a["start"] <= b["start"] for a, b in zip(words, words[1:]))
    eps = 0.01
    for w in words:
        assert any(s["start"] - eps <= w["start"] and w["end"] <= s["end"] + eps
                   for s in segments), w


@pytest.mark.parametrize("backend", BACKENDS)
def test_txt_and_srt_unchanged_by_the_edit(talk_raw, tmp_path, backend):
    """AC-2.3: the code of BASELINE_COMMIT and the working tree write the same bytes."""
    before = tmp_path / "before_code"
    before.mkdir()
    (before / "transcribe.py").write_text(subprocess.run(
        ["git", "-C", str(REPO), "show", f"{BASELINE_COMMIT}:transcribe.py"],
        capture_output=True, text=True, check=True).stdout, encoding="utf-8")
    (before / ".venv").symlink_to(REPO / ".venv")  # same mlx_whisper executable and packages

    outs = {}
    for label, script in (("before", before / "transcribe.py"), ("after", REPO / "transcribe.py")):
        d = tmp_path / label
        d.mkdir()
        shutil.copy(talk_raw, d / "talk_raw.mp4")
        run_tool(script, "--backend", backend, "--srt", "--language", "ru", d / "talk_raw.mp4",
                 python=PYTHON)
        outs[label] = d
    for ext in ("txt", "srt"):
        a = (outs["before"] / f"talk_raw.{ext}").read_bytes()
        b = (outs["after"] / f"talk_raw.{ext}").read_bytes()
        assert a and a == b, ext
    assert not (outs["before"] / "talk_raw.words.json").exists()
    assert (outs["after"] / "talk_raw.words.json").exists()


def test_title_box_matches_its_place_in_the_frame(titled_reel, tmp_path):
    """AC-2.4: OCR box of each caption within 3% (of the frame) of where it was drawn."""
    video, placed = titled_reel
    media = tmp_path / "titled.mp4"
    shutil.copy(video, media)
    run_tool(REPO / "frames.py", media)

    doc = json.loads((tmp_path / "titled.frames.json").read_text(encoding="utf-8"))
    assert doc["frames"], "no frames"
    tol = 0.03
    for frame in doc["frames"]:
        for want in placed:
            hits = [ln for ln in frame["lines"]
                    if ln["text"].lower().replace(" ", "") == want["text"].lower().replace(" ", "")]
            assert hits, (frame["t"], want["text"], [ln["text"] for ln in frame["lines"]])
            got = hits[0]["box"]
            assert all(0 <= v <= 1 for v in got)
            assert all(abs(g - w) <= tol for g, w in zip(got, want["box"])), (got, want)
