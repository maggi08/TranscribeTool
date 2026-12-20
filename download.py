from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import yt_dlp

# Structured progress events for the GUI's clean progress pane. Optional — see
# the same guarded import in transcribe.py (this file is shared with pako too).
try:
    import run_events
except Exception:  # pragma: no cover
    class _NoEvents:
        def __getattr__(self, _name):
            return lambda *a, **k: None
    run_events = _NoEvents()

# SHARED FILE — kept byte-identical in two repos (like transcribe.py):
#   - pako/.claude/skills/transcribe/scripts/download.py
#   - TranscribeTool/download.py
# The two forks had diverged in opposite directions; this is the merged superset.
# Fix bugs here and copy across.


_YOUTUBE_URL = re.compile(r"^https?://(?:[\w-]+\.)?(?:youtube\.com|youtu\.be)/", re.IGNORECASE)
_INSTAGRAM_URL = re.compile(r"^https?://(?:www\.)?instagram\.com/", re.IGNORECASE)


def _network_opts(output_dir: str, cookies_browser: str | None,
                  cookies_file: str | None = None) -> dict[str, Any]:
    """Shared yt-dlp options for talking to YouTube (JS runtime + cookies +
    output template). Used by inspection, subtitle fetch, and the media
    download so they behave identically."""
    # No `player_client` override: yt-dlp picks YouTube clients itself — one set
    # without cookies, another with cookies, a third without a JS runtime — and
    # retunes them each release as YouTube changes. A pinned list goes stale: by
    # Dec 2026 'ios' was SABR-only and 'android_vr' required a PO token, and
    # downloads failed with HTTP 403. Keep yt-dlp up to date instead.
    opts = {
        "outtmpl": os.path.join(output_dir, "%(title).180B [%(id)s].%(ext)s"),
        # Enable JS runtimes for YouTube's n-challenge. yt-dlp enables only
        # `deno` by default; include `node` (already installed, >=23.5.0) so
        # no extra install is required. deno stays first so it's preferred if
        # present. yt-dlp probes availability and skips runtimes not installed.
        "js_runtimes": {"deno": {}, "node": {}},
    }

    if cookies_browser:
        opts["cookiesfrombrowser"] = (cookies_browser,)

    if cookies_file:
        opts["cookiefile"] = cookies_file

    return opts


def subtitle_to_text(path):
    """Convert a downloaded subtitle file to clean transcript text — one line
    per segment, matching transcribe.py's Whisper output format. Supports
    YouTube's json3 (preferred, discrete segments) and vtt/srt (fallback)."""
    p = Path(path)
    ext = p.suffix.lower()
    lines = []
    if ext == ".json3":
        data = json.loads(p.read_text(encoding="utf-8"))
        for ev in data.get("events") or []:
            segs = ev.get("segs") or []
            text = "".join(s.get("utf8", "") for s in segs).strip()
            if text:
                lines.append(text)
    else:
        # vtt / srt: drop cue metadata and inline tags, keep spoken text.
        tag_re = re.compile(r"<[^>]+>")
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or "-->" in line or line.isdigit():
                continue
            if line.startswith(("WEBVTT", "NOTE", "Kind:", "Language:")):
                continue
            line = tag_re.sub("", line).strip()
            if line:
                lines.append(line)
    # Collapse consecutive duplicate lines (auto-caption rolling repeats).
    out = []
    for line in lines:
        if not out or out[-1] != line:
            out.append(line)
    return "\n".join(out)


def _record_archive(archive, video_id, force):
    """Append a yt-dlp archive entry so future runs skip this video (we only
    grabbed its subtitle, so yt-dlp's own archive wouldn't record it)."""
    if force or not archive or not video_id:
        return
    line = f"youtube {video_id}\n"
    try:
        existing = ""
        if os.path.exists(archive):
            existing = Path(archive).read_text(encoding="utf-8")
        if line not in existing:
            with open(archive, "a", encoding="utf-8") as f:
                f.write(line)
    except OSError:
        pass


def _post_doc(info, media_name, post_id=None):
    """Compact post card for `<stem>.post.json`, built only from the `info`
    yt-dlp already returned (no second request). Missing fields become null."""
    info = info or {}
    date = str(info.get("upload_date") or "")
    if len(date) == 8 and date.isdigit():
        date = f"{date[:4]}-{date[4:6]}-{date[6:]}"
    else:
        date = None
    extractor = info.get("extractor_key") or info.get("extractor")
    return {
        "id": info.get("id"),
        "post_id": post_id or info.get("id"),
        "url": info.get("webpage_url") or info.get("original_url"),
        "source": extractor.lower() if extractor else None,
        "author": info.get("channel") or info.get("uploader_id"),
        "author_name": info.get("uploader"),
        "title": info.get("title"),
        "description": info.get("description"),
        "upload_date": date,
        "timestamp": info.get("timestamp"),
        "like_count": info.get("like_count"),
        "comment_count": info.get("comment_count"),
        "view_count": info.get("view_count"),
        "duration": info.get("duration"),
        "media": media_name,
    }


def _write_post_json(path, doc):
    """Write the post card next to the media. A failed write prints one line and
    never fails the download. Returns True when the file was written."""
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1)
            f.write("\n")
        os.replace(tmp, path)
        return True
    except (OSError, ValueError) as e:
        # ValueError covers UnicodeEncodeError: a lone surrogate in the caption
        # makes json.dump fail; the media is on disk, so the item still counts.
        try:
            os.remove(tmp)
        except OSError:
            pass
        print(f"  (could not write {os.path.basename(path)}: {e})")
        return False


def _post_json_path(media_path):
    return os.path.splitext(media_path)[0] + ".post.json"


def _info_media_path(ydl, info):
    downloads = info.get("requested_downloads") or []
    if downloads and downloads[0].get("filepath"):
        return downloads[0]["filepath"]
    # Fallback only for a file that is really on disk (an archive-skipped entry
    # has no download, so there is nothing to describe).
    guess = ydl.prepare_filename(info)
    return guess if guess and os.path.exists(guess) else None


def _write_post_files(ydl, info):
    """Write `.post.json` for a downloaded post: one file for a single video,
    one per entry (shared post_id) for a carousel. True if all were written."""
    if info.get("_type") == "playlist":
        post = {k: v for k, v in info.items() if k != "entries"}
        ok = False
        for entry in info.get("entries") or []:
            if not entry:
                continue
            merged = dict(post)
            merged.update({k: v for k, v in entry.items() if v is not None})
            media = _info_media_path(ydl, entry)
            if not media:
                continue
            doc = _post_doc(merged, os.path.basename(media), post_id=post.get("id"))
            ok = _write_post_json(_post_json_path(media), doc) or ok
        return ok
    media = _info_media_path(ydl, info)
    if not media:
        return False
    return _write_post_json(_post_json_path(media),
                            _post_doc(info, os.path.basename(media)))


def _done_note(source, wrote):
    parts = (["субтитры"] if source == "subtitle" else []) + (["подпись"] if wrote else [])
    return ", ".join(parts)


def _try_subtitle_first(url, output_dir, language, cookies_browser, cookies_file,
                        archive, force):
    """If the video has *good* subtitles (human/manual, or the original-language
    auto-caption `<lang>-orig`), fetch only the subtitle, convert it to the
    transcript .txt, and return (title, post_json_written). Return None to fall back to a normal
    media download (no good subtitles, or anything went wrong)."""
    try:
        inspect = _network_opts(output_dir, cookies_browser, cookies_file)
        inspect.update({"skip_download": True, "quiet": True, "no_warnings": True})
        with yt_dlp.YoutubeDL(inspect) as ydl:
            info = ydl.extract_info(url, download=False)
            if not info:
                return None
            tl = language or info.get("language")
            if not tl:
                return None
            manual = info.get("subtitles") or {}
            auto = info.get("automatic_captions") or {}
            orig_key = f"{tl}-orig"
            if tl in manual:
                key, want_auto, kind = tl, False, "manual"
            elif orig_key in auto:
                key, want_auto, kind = orig_key, True, "auto-orig"
            else:
                return None  # translated auto-captions deliberately excluded
            txt_path = os.path.splitext(ydl.prepare_filename(info))[0] + ".txt"
            title = info.get("title") or url
            video_id = info.get("id")
            post_doc = _post_doc(info, os.path.basename(txt_path))
            post_path = _post_json_path(txt_path)

        if os.path.exists(txt_path) and not force:
            print(f"  Skipping (transcript exists): {os.path.basename(txt_path)}")
            _record_archive(archive, video_id, force)
            wrote = os.path.exists(post_path) or _write_post_json(post_path, post_doc)
            return title, wrote

        sub_opts = _network_opts(output_dir, cookies_browser, cookies_file)
        sub_opts.update({
            "skip_download": True,
            "quiet": True,
            "no_warnings": True,
            "subtitleslangs": [key],
            "subtitlesformat": "json3/vtt/best",
            "writesubtitles": not want_auto,
            "writeautomaticsub": want_auto,
        })
        with yt_dlp.YoutubeDL(sub_opts) as ydl:
            info2 = ydl.extract_info(url, download=True)
        entry = ((info2 or {}).get("requested_subtitles") or {}).get(key)
        if not entry or not entry.get("filepath"):
            return None
        sub_path = Path(entry["filepath"])
        text = subtitle_to_text(sub_path)
        sub_path.unlink(missing_ok=True)
        if not text.strip():
            return None  # empty subtitle — let Whisper handle it
        Path(txt_path).write_text(text + "\n", encoding="utf-8")
        _record_archive(archive, video_id, force)
        print(f"  ✓ subtitle ({key}, {kind}) → wrote transcript, "
              f"skipped download + transcribe")
        return title, _write_post_json(post_path, post_doc)
    except Exception as e:
        print(f"  (subtitle-first failed: {e} — falling back to download)")
        return None


def download(url, output_dir, audio_only=False, force=False, cookies_browser=None,
             cookies_file=None, language=None, prefer_subtitles=False):
    archive = os.path.join(output_dir, ".yt-dlp-archive.txt")

    # Subtitle-first is a YouTube feature; elsewhere it would only cost an extra
    # request (Instagram rate-limits hard) before the download it falls back to.
    if prefer_subtitles and _YOUTUBE_URL.match(url):
        result = _try_subtitle_first(url, output_dir, language, cookies_browser,
                                     cookies_file, archive, force)
        if result is not None:
            return result[0], "subtitle", result[1]

    opts = _network_opts(output_dir, cookies_browser, cookies_file)
    opts.update({"quiet": False, "no_warnings": False, "overwrites": False})
    if not force:
        opts["download_archive"] = archive
    if _INSTAGRAM_URL.match(url):
        # Instagram titles are all "Video by <user>"; account + date + post id reads
        # better and stays unique. The [id] suffix matches the YouTube naming.
        opts["outtmpl"] = os.path.join(
            output_dir, "%(channel,uploader_id)s %(upload_date>%Y-%m-%d)s [%(id)s].%(ext)s")
    if audio_only:
        # `/best`: some posts (silent Instagram reels) have no separate audio track.
        opts["format"] = "bestaudio[ext=m4a]/bestaudio/best"
    else:
        opts["format"] = "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best"
        opts["merge_output_format"] = "mp4"
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if not info:
            return url, "media", False  # archived / skipped — treated as success
        wrote = _write_post_files(ydl, info)
        return info.get("title") or url, "media", wrote


def read_links_from_file(filepath):
    links = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                links.append(line)
    return links


def parse_args():
    parser = argparse.ArgumentParser(
        prog="download.sh",
        description="Download YouTube / Instagram videos via yt-dlp.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  ./download.sh "https://youtu.be/VIDEO_ID"
  ./download.sh "https://www.instagram.com/reel/POST_ID/"
  ./download.sh "URL1" "URL2" "URL3"
  ./download.sh links.txt
  ./download.sh -o ~/Downloads "URL1" "URL2"
  ./download.sh --output /path/to/folder links.txt
  ./download.sh --audio-only links.txt
""",
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Video URLs (YouTube, Instagram posts/reels, anything yt-dlp supports) "
             "and/or paths to .txt files containing URLs",
    )
    parser.add_argument(
        "-o", "--output",
        help="Folder to save downloads. "
             "Defaults to the folder of the .txt file (if given) or current directory.",
    )
    parser.add_argument(
        "-a", "--audio-only",
        action="store_true",
        help="Download audio only (m4a). ~10x smaller; ideal for transcription.",
    )
    parser.add_argument(
        "-f", "--force",
        action="store_true",
        help="Re-download even if the video is already in the archive "
             "(<output_dir>/.yt-dlp-archive.txt).",
    )
    parser.add_argument(
        "--cookies-from-browser",
        default=None,
        choices=["chrome", "safari", "firefox", "brave", "edge", "chromium", "opera", "vivaldi"],
        help="Use cookies from a browser where you're signed in. "
             "Bypasses YouTube's 'Sign in to confirm you're not a bot' errors, "
             "unlocks age-restricted videos, and Instagram posts that need a login.",
    )
    parser.add_argument(
        "--cookies",
        default=None,
        help="Path to a Netscape cookies.txt file (alternative to --cookies-from-browser). "
             "More reliable than browser cookies under launchd / headless.",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Target language code (e.g. ru, en) for --prefer-subtitles. "
             "If omitted, the video's own detected language is used.",
    )
    parser.add_argument(
        "--prefer-subtitles",
        action="store_true",
        help="If a video has good subtitles (human, or the original-language "
             "auto-caption), download only the subtitle and write it as the "
             "transcript .txt — skipping the media download and transcription.",
    )
    return parser.parse_args()


def resolve_inputs(inputs, output_override):
    links = []
    file_dir = None

    for arg in inputs:
        if os.path.isfile(arg):
            file_dir = os.path.dirname(os.path.abspath(arg))
            links.extend(read_links_from_file(arg))
        else:
            links.append(arg)

    if output_override:
        output_dir = os.path.abspath(os.path.expanduser(output_override))
    elif file_dir:
        output_dir = file_dir
    else:
        output_dir = os.getcwd()

    return links, output_dir


def main():
    args = parse_args()
    links, output_dir = resolve_inputs(args.inputs, args.output)

    if not links:
        print("No links found.")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    total = len(links)
    bar = "=" * 60
    mode = "audio-only (m4a)" if args.audio_only else "video (mp4)"

    print(bar)
    print(f"Downloading {total} item(s) — {mode}")
    if args.prefer_subtitles:
        print("Prefer subtitles: on (skip download + transcribe when good subs exist)")
    print(f"Destination: {output_dir}")
    print(bar + "\n")

    succeeded = []
    failed = []
    subtitle_count = 0

    run_events.batch_start("download", total)

    for i, link in enumerate(links, 1):
        print(f"\n[{i}/{total}] {link}")
        print("-" * 60)
        run_events.item_start("download", i, total, link)
        try:
            title, source, wrote = download(
                link, output_dir, audio_only=args.audio_only,
                force=args.force, cookies_browser=args.cookies_from_browser,
                cookies_file=args.cookies,
                language=args.language, prefer_subtitles=args.prefer_subtitles,
            )
            succeeded.append((link, title))
            if source == "subtitle":
                subtitle_count += 1
            print(f"\n  ✓ [{i}/{total}] Done: {title}")
            note = _done_note(source, wrote)
            run_events.item_done("download", i, total, title or link, note)
        except Exception as e:
            failed.append((link, str(e)))
            print(f"\n  ✗ [{i}/{total}] Failed: {e}")
            run_events.item_fail("download", i, total, link, str(e))

    print("\n" + bar)
    summary = f"Summary: {len(succeeded)} succeeded, {len(failed)} failed (of {total})"
    if subtitle_count:
        summary += f" — {subtitle_count} via subtitles (no download/transcribe)"
    print(summary)
    print(bar)

    run_events.summary("download", len(succeeded), len(failed), 0, total)

    if failed:
        print("\nFailed downloads:")
        for link, err in failed:
            print(f"  - {link}")
            print(f"      {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
