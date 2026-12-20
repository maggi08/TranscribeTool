# TranscribeTool

A small toolkit for scraping, downloading, and transcribing YouTube (and Instagram) content. Ships as:

- A **desktop GUI** (PySide6) — paste a channel / URLs / `.txt`, toggle options, watch live progress. `./run-gui.sh`
- Five **composable shell scripts** that share one `.venv`:

| Script | What it does |
|---|---|
| `parse.sh` | Scrape a channel → list every video URL (videos + shorts + streams) into `links.txt` |
| `download.sh` | Download YouTube or Instagram URLs as MP4 (or `.m4a` with `--audio-only`) via [yt-dlp](https://github.com/yt-dlp/yt-dlp) |
| `transcribe.sh` | Batch transcribe a folder of media — uses [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) on Apple Silicon, [faster-whisper](https://github.com/SYSTRAN/faster-whisper) elsewhere |
| `frames.sh` | Key frames from videos + the text on them (macOS OCR), lined up with the timed transcript |
| `pipeline.sh` | Convenience wrapper that runs parse → download → transcribe back-to-back (`--frames` adds the frames step) |

## Setup

```bash
chmod +x install.sh parse.sh download.sh transcribe.sh pipeline.sh
./install.sh
```

`install.sh` installs system deps (Python 3.10+, ffmpeg — via Homebrew on macOS, apt on Debian/Ubuntu) and creates a local `.venv/` with `yt-dlp`, `mlx-whisper` (on Apple Silicon), and `faster-whisper`.

To use the desktop GUI as well:

```bash
./.venv/bin/pip install -r requirements-gui.txt
./run-gui.sh
```

## Desktop GUI

Launch with `./run-gui.sh` (installs PySide6 on first run if missing). The window has four tabs:

- **Parse channel** — channel handle/URL, tab selection, per-tab limit, output file.
- **Download** — paste URLs or pick a `.txt`, toggle audio-only, pick destination.
- **Transcribe** — pick a file or folder, pick a language, toggle **Low power mode** (forces `faster-whisper` to save battery at the cost of speed). With language **Kazakh** and *Preferences → Model* left at `large-v3`, the Kazakh model (`kk-turbo`) is used once converted; the engine label shows the model that will really run.
- **Pipeline** — parse → download → transcribe chained in one click.

The **Frames + OCR** step adds key frames and on-screen text (see [Frames + OCR](#4-frames--ocr)).
While it is on, *Audio only* and *Prefer subtitles* are greyed out — frames need the video — the
transcribe step also writes a timed `.srt`, and *Delete media* waits until the frames are done.

A shared log pane streams live subprocess output. `Cmd+,` opens Preferences (default save folder, default language, Performance: Fast vs Low power). Settings persist at `~/Library/Application Support/TranscribeTool/config.json` (macOS) or `%APPDATA%\TranscribeTool\config.json` (Windows).

## Usage

### 1. Parse a channel

```bash
# All tabs (videos + shorts + streams), default output ./links.txt
./parse.sh @channelname

# Pick the output file
./parse.sh @channelname -o ~/videos/channel/links.txt

# Specific tabs
./parse.sh @channelname --tabs videos,shorts

# Single tab via URL
./parse.sh https://www.youtube.com/@channelname/videos

# Cap per tab (great for testing on big channels)
./parse.sh @channelname --limit 20
```

Accepts `@handle`, full channel URL, or a tab URL (`/videos`, `/shorts`, `/streams`). Output is one URL per line — exactly what `download.sh` expects. Duplicates across tabs are removed while preserving discovery order.

### 2. Download

```bash
./download.sh links.txt
./download.sh "URL1" "URL2" "URL3"
./download.sh -o ~/Downloads links.txt
./download.sh --audio-only links.txt     # m4a, ~10x smaller — ideal for transcription
./download.sh "https://www.instagram.com/reel/POST_ID/"   # Instagram posts, reels, IGTV
```

**Instagram:** single posts, reels and IGTV links work (the GUI recognises them too); profiles
don't — yt-dlp's Instagram profile extractor is marked broken. Many posts only open when logged
in: pass `--cookies-from-browser chrome` (GUI: *Browser cookies from*) with a browser where you're
signed into Instagram. Files are named `<account> <date> [<post id>]`, since every Instagram title
is just "Video by <account>". Subtitle-first (`--prefer-subtitles`) is skipped for non-YouTube links.

Output folder defaults to the folder of the `.txt` file (or cwd). Files saved as `<video_title>.mp4` (or `.m4a` with `--audio-only`). See the per-video progress + summary at the end; exit code 1 if any download failed.

**Post caption:** next to every downloaded file (and next to the `.txt` when subtitle-first replaces the download) `download.py` writes `<stem>.post.json` — a compact card taken from the same yt-dlp answer, no extra request. Fields: `id`, `post_id`, `url`, `source`, `author`, `author_name`, `title`, `description` (the caption, as is), `upload_date` (`YYYY-MM-DD`), `timestamp`, `like_count`, `comment_count`, `view_count`, `duration`, `media`; anything missing is `null`. An Instagram carousel gets one file per item (named by that item's stem) with a shared `post_id`. A link already in `.yt-dlp-archive.txt` is skipped and gets no card: use `--force` to download it again, or the earlier `meta/` pass for old downloads.

### 3. Transcribe

```bash
./transcribe.sh ~/videos/channel
./transcribe.sh ~/videos/channel/one_file.mp4
./transcribe.sh ~/videos/channel --language en     # flags pass through to mlx_whisper
```

Recursively finds media files, splits anything >10 min into 10-min chunks to keep RAM under control, writes a `.txt` transcript next to each media file. Progress is saved in `.transcribe_done.log` inside the target folder — re-run the same command to resume after a crash.

Add `--srt` to also write a timed transcript `<name>.srt` (the frames step lines frames up
against it). With `--srt`, a file that has a `.txt` but no `.srt` is transcribed again.

Pick a smaller model when quality can suffer: `--model tiny|base|small|medium|large-v3`
(or set `WHISPER_MODEL`); without either, the default is `large-v3`, or the Kazakh model
with `--language kk` (below). `tiny` is 71 MB against 2.9 GB.

**Kazakh.** With `--language kk` the script uses a Kazakh fine-tune of Whisper large-v3-turbo
(`kk-turbo`). It lives only on disk, in `~/.cache/whisper/models/`: the folder
`kazakh-whisper-large-v3-turbo-mlx` for mlx and `kazakh-whisper-large-v3-turbo-ct2` for
faster-whisper. Create both once with `.venv/bin/python tools/convert_kk_model.py`. A folder
counts only when its model files are all there; `WHISPER_MODELS_DIR` points the script (and the
converter) to another parent folder.

Model choice, first match wins:

| `--model` | `WHISPER_MODEL` | `--language` | Model |
|---|---|---|---|
| set | — | any | the `--model` value |
| — | set | any | the `WHISPER_MODEL` value |
| — | — | `kk` | `kk-turbo` |
| — | — | `ru`, `en`, none | `large-v3` |

If `kk-turbo` was picked only by `--language kk` and its folder is missing or incomplete, the run
falls back to `large-v3` and says so in the log. If you asked for it (`--model kk-turbo` or
`WHISPER_MODEL=kk-turbo`) and the folder is missing or incomplete, the script stops with the path and the
command above; it never downloads it. Without `--language` the model is not switched, so
Kazakh speech goes to `large-v3`. The log line `Using model: …` shows what was loaded.

#### How the sound is decoded

Whisper reads a recording in 30-second windows and, after a stretch it cannot make out, may skip
ahead; on a news recording with music and several voices that left up to half of the speech without
a single word. So each file is decoded in two steps, the same on both engines:

1. **First pass** over the whole file (as before).
2. **Gap refill.** The speech (Silero VAD from faster-whisper) is compared with the words. Where a
   stretch of more than 3 s of speech has no words, only that speech is decoded again, in windows of
   up to 20 s, in the language the first pass detected and with the same `--initial-prompt` (faster-whisper
   passes it to every window as `hotwords`; mlx_whisper 0.4.3 has no `hotwords`, so the vocabulary
   reaches only the first window of the joined file of a call). At most
   two rounds; a round that adds no words is the last. Words the model invents there get a zero
   duration, so a segment is cut from the first run of three such words.

Along the way a word repeated 4+ times, or a phrase of 2-5 words repeated 3+ times, is cut down to
one occurrence inside its segment (the model's loops); each cut is logged as `Loop trimmed`. The gaps
are looked for in the words that will be written, so a loop cut inside a segment leaves a gap that is
refilled. A word holds speech for at most 2 s: Whisper sometimes skips a stretch and stretches the
word before it over the whole stretch (13 s for one word), so the speech behind such a word is a gap
too, and the word is cut to 2 s where something is added behind it. One limit: a loop whose repeats come one to a segment is not cut, and the speech under it
is not decoded again. mlx_whisper 0.4.3 mishandles several separate
windows (it starts every window after the first in the wrong place), so for mlx the windows are cut
into one temporary wav, decoded in a separate `mlx_whisper` call (under the same lock and disk check)
and the times are mapped back; the second call waits for the lock for at most 2 minutes, then the
first pass is saved as it is. For mlx the sound of the second pass is decoded by ffmpeg, as the first
pass does, so both listen to the same audio track.

On the 2-minute news sample this took speech coverage from 55 % (mlx) and 66 % (faster-whisper) to
98 %; the run was up to 1.98x slower there, only for files that have gaps (up to two rounds; with a
nearly empty first pass the worst case is up to 3x). A file without gaps costs a decode and a VAD
pass. If the second pass cannot run (no `onnxruntime`, low disk, a failed `mlx_whisper` call, the
lock busy), one line says so and the first pass is saved as it is.

**Old transcripts are not redone.** A file that already has its `<name>.txt` (and `<name>.srt` when
you ask for `--srt`) is skipped, including a file whose second pass failed, and a stale entry in
`.transcribe_done.log` does not skip a file without a `.txt`. To transcribe a file again with the
second pass, delete its `<name>.txt` and run the same command again; the `.srt`, `.words.json` and
the log entry need no care, they are overwritten.

#### Memory safety — read this if the Mac ever reboots on you

`large-v3` holds **~2.9 GB** of unified memory. On an 8 GB Mac that survives on its own,
but **not** alongside a nearly-full disk: macOS swaps, cannot grow swap when the disk is
full, the kernel stalls on memory allocation and the hardware watchdog reboots the machine.
That produced three kernel panics on 2026-07-13..15 (`watchdog timeout` + `LOW swap space`).

Two guards live in `transcribe.py`:

- **Disk preflight** — refuses to start below 8 GB free, re-checked before every file
  (a long run fills the disk itself with downloads, chunks and transcripts). Tune with
  `WHISPER_MIN_DISK_GB`; `0` disables it.
- **Global lock** (`~/.cache/whisper/transcribe.lock`) — one whisper process per machine.
  Shared with the [pako](../pako) assistant, which also transcribes (Telegram voice
  messages): if its bot is mid-transcription your run waits instead of loading a second
  2.9 GB model. Seeing `waiting for the global lock` is normal, not a hang.

> `transcribe.py` is kept **byte-identical** with `pako/.claude/skills/transcribe/scripts/transcribe.py`.
> Fix a bug in one, copy to the other — they were forked once and silently drifted apart.
> It must stay Python 3.9-compatible (pako's skill venv is the system Python).

### 4. Frames + OCR

```bash
./download.sh links.txt -o ~/videos/lectures             # video, not --audio-only
./transcribe.sh ~/videos/lectures --srt                  # .txt + timed .srt
./frames.sh ~/videos/lectures                            # key frames + OCR + timeline
./frames.sh lecture.mp4 --language ar                    # text on screen is Arabic
./frames.sh lecture.mp4 --ocr-langs ar-SA,ru-RU          # several scripts, in priority order
```

For each video `<name>.mp4` it writes:

| Output | What's in it |
|---|---|
| `<name>_frames/HH-MM-SS.jpg` | A frame on every scene change, plus at least one every 30 s (`--interval`; tighter for short videos, so a reel still gets ~6) so slow scrolls and slides that build up bullet by bullet are caught. Repeats are removed — see below. |
| `<name>_frames/index.json` | Time, file and OCR lines per frame — for scripts |
| `<name>.frames.md` | The timeline: each frame, the text on screen, and what was said until the next frame (from `<name>.srt`) |

**Repeats are removed before anything reads the frames.** Each frame is compared with every
screen kept so far: where did the picture change, and is there *new text* in that area? A cursor,
a presenter's camera or a loading spinner changes pixels but no text — a repeat. A new popup tab,
a typed-in field or an error toast brings new text — kept. A repeat of the screen that's still up
is folded into its section (which then shows the newest picture, so a slide that built up appears
complete); going back to an earlier screen keeps its place in the timeline as *"Same screen as
HH:MM:SS"* with its speech, but no second image. On a 17-min screen recording this removed 22 of 90
frames; on slides with a presenter inset, everything but one frame per slide.

Lines that are on most frames (browser chrome, a channel logo, a slide footer) are listed once at
the top of the `.md` instead of under every frame. Order doesn't matter: run frames before the
`.srt` exists and re-run it later — it then only re-renders the `.md`, reusing frames and OCR.

Tuning: `--scene 0.15` catches smaller changes (default `0.25`), `--interval 0` keeps scene changes
only, `--max-frames` caps a video (default 400), `--no-ocr` only extracts frames, `--force` redoes
them. A 17-minute 1080p screen recording takes ~1.5 min: ~25 s to pick frames, ~0.4–0.7 s of OCR per frame.

OCR is the macOS **Vision** framework via `pyobjc-framework-Vision` (installed by `install.sh` on
macOS): offline, free, ~250 MB peak — so it does **not** take the Whisper lock. Languages include
ru, en, uk, ar, tr, de, fr, es (no Kazakh — Cyrillic Kazakh reads through Russian). On other
systems frames are still extracted, just without text.

Videos downloaded earlier with `--audio-only` are already in `.yt-dlp-archive.txt`, so a plain
re-run skips them — use `download.sh --force` (GUI: *Force re-download*) to fetch them as video.

### 5. Full pipeline

```bash
./pipeline.sh @channelname ~/videos/channelname
./pipeline.sh @channelname ~/videos/channelname --limit 3    # smoke test
./pipeline.sh @channelname ~/videos/channelname --frames     # + frames, OCR, timed .srt
```

Writes `links.txt`, downloads audio-only (`.m4a`) by default since the next step transcribes them, then runs mlx-whisper over everything — all under `~/videos/channelname/`. With `--frames` it downloads video instead, adds `--srt` to the transcription and finishes with `frames.sh`.

## Project layout

```
transcribe-tool/
├── app.py                  # GUI entry point
├── run-gui.sh              # launches the desktop GUI from source
├── transcribe_tool/        # PySide6 GUI package
├── install.sh              # One-time setup: system deps + shared .venv
├── requirements.txt        # CLI runtime deps
├── requirements-gui.txt    # + PySide6 for the GUI
├── pyproject.toml          # project metadata, extras, PyInstaller entry
├── parse.sh / parse.py     # channel → links.txt (yt-dlp extract_flat)
├── download.sh / .py       # links → media files (yt-dlp, audio-only supported)
├── transcribe.sh / .py     # media → .txt transcripts (mlx / faster-whisper), --srt for timed
├── tools/                  # developer scripts: Kazakh model conversion, tools/measure_transcript.py (speech coverage)
├── frames.sh / frames.py   # video → key frames + OCR → <name>.frames.md timeline
├── pipeline.sh             # parse + download + transcribe in sequence
├── packaging/              # PyInstaller spec, ffmpeg fetch, DMG builder
├── docs/                   # GitHub Pages landing page
└── .gitignore
```

## Troubleshooting

**`Error: virtual environment not found` / `Error: mlx-whisper not found`** — Run `./install.sh` first.

**`HTTP Error 403: Forbidden` / `Requested format is not available`** — YouTube changed something. Refresh deps: `.venv/bin/pip install --upgrade -r requirements.txt`.

**Empty parser output** — Some channels hide tabs. Try `--tabs videos` alone, or pass a direct tab URL like `https://www.youtube.com/@name/videos`.

**Resuming a crashed transcription** — just re-run `./transcribe.sh <same folder>`. The `.transcribe_done.log` skips finished files; partially-chunked long files resume from the last completed chunk.

**Starting over** — Delete `.venv/` and re-run `./install.sh`.

## Building the desktop installer (macOS)

### 1. Build the `.app` for yourself

For installing on your own machine, you can skip ffmpeg bundling — the GUI's `paths.py` adds `/opt/homebrew/bin` and `/usr/local/bin` to subprocess PATH automatically, so brew's `ffmpeg` is picked up:

```bash
.venv/bin/pip install pyinstaller
.venv/bin/pyinstaller packaging/transcribe-tool.spec --clean --noconfirm
cp -R dist/TranscribeTool.app /Applications/
xattr -dr com.apple.quarantine /Applications/TranscribeTool.app  # bypass Gatekeeper on first launch
open /Applications/TranscribeTool.app
```

Build takes 3–8 minutes; the resulting `.app` is ~900 MB.

### 2. Build a **distributable** `.dmg` for other users

Other users won't have your brew ffmpeg, so you must bundle a static `ffmpeg`/`ffprobe`. This requires internet — run from your **own terminal**, not a sandboxed shell:

```bash
./packaging/fetch_ffmpeg.sh                          # downloads from evermeet.cx into packaging/bin/macos-arm64/
.venv/bin/pyinstaller packaging/transcribe-tool.spec --clean --noconfirm
brew install create-dmg                              # one-time
./packaging/make_dmg.sh                              # writes dist/TranscribeTool-macos-arm64.dmg
```

### 3. Release

```bash
gh repo create TranscribeTool --public --source=. --push   # first time only
gh release create v0.1.0 dist/TranscribeTool-macos-arm64.dmg \
    --title "v0.1.0 — first public build" \
    --notes "Drag the app into Applications. On first launch macOS will block it — see https://maggi08.github.io/TranscribeTool/#first-launch for the 2 ways to bypass (System Settings or a one-line Terminal command)."
```

Users now download the DMG via the landing page download button (which points at `releases/latest/download/TranscribeTool-macos-arm64.dmg`) or by visiting `https://github.com/maggi08/TranscribeTool/releases`.

### v1 caveats
- **No code signing / notarization** — on macOS, the first launch shows a Gatekeeper warning (*"Apple could not verify TranscribeTool is free of malware"*). Recent macOS versions don't offer "Open Anyway" in the dialog itself — see [First launch on macOS](#first-launch-on-macos) below. Cost of fixing: $99/yr Apple Developer account; deferred to v2.
- **macOS build is arm64-only**. Intel Macs fall back to the CLI install (`./install.sh`).
- **Windows** build needs to be done on a Windows machine (PyInstaller can't cross-compile from macOS) — same spec file.
- **Linux** AppImage deferred to v2.

### First launch on macOS

Because we're not code-signed, macOS Gatekeeper blocks the app the first time. Two ways to bypass — pick whichever is easier:

**Option A — System Settings:**
1. Close the warning dialog.
2. Open **System Settings → Privacy & Security**.
3. Scroll to the **Security** section.
4. You'll see *"TranscribeTool was blocked from use…"* → click **Open Anyway**.
5. The warning reappears once with an **Open** button — click it. Done.

**Option B — Terminal (one command, no dialogs):**
```bash
xattr -dr com.apple.quarantine /Applications/TranscribeTool.app
```
Then double-click the app normally — no warning at all.

Either way, you only do this once. Subsequent launches are a normal double-click.

### What stays on disk after uninstall

Drag `TranscribeTool.app` to Trash and **two folders leak**:
- `~/Library/Application Support/TranscribeTool/` — your settings (a few KB).
- `~/.cache/huggingface/hub/models--Systran--faster-whisper-large-v3/` — the Whisper model (~3 GB; shared with any other Hugging Face app on the machine).

Delete those manually for a clean wipe.

## Landing page

A static marketing page lives at [docs/index.html](docs/index.html). To publish it on GitHub Pages:

1. Push the repo to GitHub.
2. Search-replace `YOUR_USERNAME` in [docs/index.html](docs/index.html) with your GitHub handle.
3. GitHub → repo **Settings → Pages → Build and deployment → Source: Deploy from a branch**.
4. Pick branch `main`, folder `/docs`, Save.
5. Wait ~1 minute → site live at `https://maggi08.github.io/TranscribeTool/`.

The download button links to `releases/latest/download/TranscribeTool-macos-arm64.dmg`, so every new release just needs that exact asset name attached — no page edits required.
