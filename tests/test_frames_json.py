"""Fast tests (no OCR): box orientation and the .frames.json document."""
from __future__ import annotations

import json

import frames as F


def test_vision_box_flips_to_top_left_origin():
    # Vision: a line near the TOP of the frame has a LARGE y (origin bottom-left).
    x0, y0, x1, y1 = F._top_left_box(0.1, 0.8, 0.5, 0.1)
    assert (x0, x1) == (0.1, 0.6)
    assert abs(y0 - 0.1) < 1e-9 and abs(y1 - 0.2) < 1e-9
    assert y0 < y1


def _index():
    return {
        "source": "v.mp4", "duration": 9.0, "params": {"ocr_languages": ["ru-RU"]},
        "frames": [
            {"t": 0.0, "file": "a.jpg", "lines": ["TITLE"], "boxes": [(0.2, 0.1, 0.8, 0.2)]},
            {"t": 4.0, "same_as": "a.jpg"},
            {"t": 6.0, "file": "b.jpg", "lines": [], "boxes": []},
        ],
    }


def test_frames_json_document():
    doc = F._build_frames_json(_index())
    assert doc["version"] == 1 and doc["ocr"] is True and doc["source"] == "v.mp4"
    first, repeat, empty = doc["frames"]
    assert first == {"t": 0.0, "file": "a.jpg",
                     "lines": [{"text": "TITLE", "box": [0.2, 0.1, 0.8, 0.2]}]}
    assert repeat["same_as"] == "a.jpg" and repeat["lines"] == first["lines"]
    assert empty["lines"] == []


def test_old_index_without_boxes_gives_none():
    index = _index()
    del index["frames"][0]["boxes"]
    assert F._build_frames_json(index) is None


def test_write_frames_json(tmp_path):
    path = tmp_path / "v.frames.json"
    assert F._write_frames_json(_index(), path) is True
    assert json.loads(path.read_text(encoding="utf-8"))["frames"][0]["t"] == 0.0


def test_old_index_says_force_needed(tmp_path, capsys):
    video = tmp_path / "v.mp4"
    frames_dir = tmp_path / "v_frames"
    frames_dir.mkdir()
    index = _index()
    del index["frames"][0]["boxes"]
    index.update(version=F.INDEX_VERSION, params={"p": 1})
    (frames_dir / "index.json").write_text(json.dumps(index), encoding="utf-8")
    (tmp_path / "v.frames.md").write_text("x", encoding="utf-8")
    status, note = F._process(video, {"p": 1}, None, False)
    assert (status, note) == ("skipped", "кадры уже есть")
    assert ".frames.json нет: индекс старый, нужен --force" in capsys.readouterr().out
