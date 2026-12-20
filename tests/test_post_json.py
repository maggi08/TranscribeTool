import json

import download


FIELDS = [
    "id", "post_id", "url", "source", "author", "author_name", "title",
    "description", "upload_date", "timestamp", "like_count", "comment_count",
    "view_count", "duration", "media",
]


class FakeYDL:
    def prepare_filename(self, info):
        return f"/out/{info['id']}.mp4"


def _info(**kw):
    base = {
        "id": "ABC", "webpage_url": "https://www.instagram.com/reel/ABC/",
        "extractor_key": "Instagram", "channel": "acc", "uploader": "Acc Name",
        "title": "Video by acc", "description": "line1\nline2 привет",
        "upload_date": "20260607", "like_count": 5,
    }
    base.update(kw)
    return base


def test_fields_and_nulls():
    doc = download._post_doc(_info(), "a.mp4")
    assert list(doc) == FIELDS
    assert doc["source"] == "instagram"
    assert doc["author"] == "acc"
    assert doc["upload_date"] == "2026-06-07"
    assert doc["post_id"] == "ABC"
    assert doc["comment_count"] is None and doc["duration"] is None


def test_author_fallback_and_missing_date():
    doc = download._post_doc({"id": "x", "uploader_id": "u"}, "m")
    assert doc["author"] == "u"
    assert doc["upload_date"] is None and doc["url"] is None


def test_write_keeps_multiline_caption(tmp_path):
    p = tmp_path / "a.post.json"
    assert download._write_post_json(str(p), download._post_doc(_info(), "a.mp4"))
    text = p.read_text(encoding="utf-8")
    assert text.endswith("\n") and "привет" in text
    assert json.loads(text)["description"] == "line1\nline2 привет"


def test_single_uses_requested_download_stem(tmp_path):
    media = tmp_path / "acc 2026-06-07 [ABC].mp4"
    info = _info(requested_downloads=[{"filepath": str(media)}])
    assert download._write_post_files(FakeYDL(), info)
    doc = json.loads((tmp_path / "acc 2026-06-07 [ABC].post.json").read_text(encoding="utf-8"))
    assert doc["media"] == media.name


def test_carousel_file_per_entry(tmp_path):
    entries = [
        {"id": f"E{i}", "requested_downloads": [{"filepath": str(tmp_path / f"acc [E{i}].mp4")}]}
        for i in (1, 2)
    ]
    info = _info(id="POST", _type="playlist", entries=entries)
    assert download._write_post_files(FakeYDL(), info)
    for i in (1, 2):
        doc = json.loads((tmp_path / f"acc [E{i}].post.json").read_text(encoding="utf-8"))
        assert doc["post_id"] == "POST" and doc["id"] == f"E{i}"
        assert doc["media"] == f"acc [E{i}].mp4"
        assert doc["description"].startswith("line1")


def test_oserror_does_not_raise(tmp_path, capsys):
    path = tmp_path / "missing_dir" / "a.post.json"
    assert download._write_post_json(str(path), {"id": "1"}) is False
    assert "could not write" in capsys.readouterr().out


def test_download_returns_unchanged_on_write_error(monkeypatch, tmp_path):
    info = _info(requested_downloads=[{"filepath": str(tmp_path / "a.mp4")}])

    class Y:
        def __init__(self, opts): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def extract_info(self, url, download=True): return info
        def prepare_filename(self, i): return str(tmp_path / "a.mp4")

    monkeypatch.setattr(download.yt_dlp, "YoutubeDL", Y)
    def boom(*a, **k): raise OSError("disk full")
    monkeypatch.setattr("builtins.open", boom)
    title, source, wrote = download.download("https://x/", str(tmp_path))
    assert (title, source, wrote) == ("Video by acc", "media", False)


class PathYDL:
    def __init__(self, path):
        self.path = str(path)

    def prepare_filename(self, info):
        return self.path


def test_playlist_without_entries_or_with_none(tmp_path):
    ydl = PathYDL(tmp_path / "x.mp4")
    assert download._write_post_files(ydl, {"_type": "playlist", "id": "P"}) is False
    assert download._write_post_files(
        ydl, {"_type": "playlist", "id": "P", "entries": [None]}) is False
    assert list(tmp_path.iterdir()) == []


def test_fallback_path_missing_file_is_skipped(tmp_path):
    ydl = PathYDL(tmp_path / "a.mp4")
    assert download._write_post_files(ydl, _info()) is False
    entry = _info(id="E1")
    assert download._write_post_files(
        ydl, {"_type": "playlist", "id": "P", "entries": [entry]}) is False
    assert list(tmp_path.iterdir()) == []


def test_fallback_path_existing_file_is_written(tmp_path):
    (tmp_path / "a.mp4").write_bytes(b"x")
    assert download._write_post_files(PathYDL(tmp_path / "a.mp4"), _info()) is True
    assert (tmp_path / "a.post.json").exists()


def test_replace_failure_leaves_no_temp(monkeypatch, tmp_path):
    def boom(src, dst):
        raise OSError("disk full")
    monkeypatch.setattr(download.os, "replace", boom)
    path = tmp_path / "a.post.json"
    assert download._write_post_json(str(path), {"a": 1}) is False
    assert list(tmp_path.iterdir()) == []


def test_lone_surrogate_in_caption_does_not_raise(tmp_path, capsys):
    path = tmp_path / "a.post.json"
    doc = {"id": "1", "description": "\ud83d broken caption"}
    assert download._write_post_json(str(path), doc) is False
    assert list(tmp_path.iterdir()) == []   # neither the card nor its .tmp
    assert "could not write" in capsys.readouterr().out


def test_download_succeeds_when_caption_cannot_be_encoded(monkeypatch, tmp_path):
    info = _info(description="\ud83d broken caption",
                 requested_downloads=[{"filepath": str(tmp_path / "a.mp4")}])

    class Y:
        def __init__(self, opts): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def extract_info(self, url, download=True): return info
        def prepare_filename(self, i): return str(tmp_path / "a.mp4")

    monkeypatch.setattr(download.yt_dlp, "YoutubeDL", Y)
    title, source, wrote = download.download("https://x/", str(tmp_path))
    assert (title, source, wrote) == ("Video by acc", "media", False)
    assert list(tmp_path.iterdir()) == []


def test_done_note_combinations():
    assert download._done_note("media", True) == "подпись"
    assert download._done_note("subtitle", True) == "субтитры, подпись"
    assert download._done_note("subtitle", False) == "субтитры"
    assert download._done_note("media", False) == ""
