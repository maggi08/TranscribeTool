# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
./install.sh                                   # one-time: Python 3.10+, ffmpeg (brew/apt), .venv with yt-dlp, mlx-whisper, faster-whisper
./run-gui.sh                                   # desktop GUI from source (installs PySide6 into .venv on first run)

./transcribe.sh <folder|file> [--language kk] [--model tiny|…|large-v3|<repo id>] [--backend auto|mlx|faster-whisper] [--srt]
./download.sh links.txt [-o DIR] [--audio-only]
./parse.sh @channel [-o links.txt] [--tabs videos,shorts] [--limit N]
./frames.sh <folder|video> [--language ar]
./pipeline.sh @channel ~/videos/channel [--limit 3] [--frames]

.venv/bin/pyinstaller packaging/transcribe-tool.spec --clean --noconfirm   # dist/TranscribeTool.app, 3–8 min, ~900 MB
./packaging/fetch_ffmpeg.sh && ./packaging/make_dmg.sh                     # distributable .dmg (needs bundled ffmpeg + create-dmg)
```

There are no tests and no type checker. Checks that do exist:

```bash
uvx ruff check . --exclude .venv,build,dist --select F,E9        # baseline: 6 findings (unused imports, empty f-strings); ruff's default set is style noise
/usr/bin/python3 -m py_compile transcribe.py download.py          # pako-shared scripts must still compile on Python 3.9
cmp transcribe.py ../pako/.claude/skills/transcribe/scripts/transcribe.py   # must be identical (same for download.py)
```

Smoke-test a transcription change on a short clip with `./transcribe.sh clip.m4a --model tiny` before a full `large-v3` run.

## Architecture

**The CLI scripts are the engine; the GUI is a front-end over them.** `parse.py`, `download.py`, `transcribe.py`, `frames.py` at the repo root are standalone `argparse` programs (the `*.sh` wrappers just call them with `.venv/bin/python`). The GUI never reimplements their logic — it builds an argv and runs the script.

**The GUI runs scripts in-process, not as subprocesses.** `transcribe_tool/jobs/job_runner.py` executes a script with `runpy.run_path(..., run_name="__main__")` inside a `QThread`, swapping `sys.argv`, `cwd` and redirecting stdout/stderr into Qt signals. This was chosen because spawning the frozen `.app` binary adds a second Dock icon per job on macOS. Consequences: a crash in yt-dlp / faster-whisper takes the GUI down; cancellation is cooperative (`_SignalWriter.write` raises on the next print); `os.environ` changes made for a job persist in the GUI process. `PipelineRunner` chains steps (parse → download → transcribe → frames → cleanup); download and transcribe failures continue the chain, frames failures stop it so the cleanup step never deletes media whose frames failed. The argv for each step is assembled in `UnifiedTab._build_steps` (`transcribe_tool/widgets/unified_tab.py`).

**Progress travels as sentinel lines on stdout.** `run_events.py` defines events (`batch_start`, `item_done`, `item_fail`, `summary`, …) written as `\x1etpevt <json>` only when `TRANSCRIBE_UI_EVENTS=1` (set by `JobRunner`). `_SignalWriter` routes those lines to the progress pane and keeps them out of the full log. On a plain terminal it is a no-op. Scripts import it optionally and fall back to a `_NoEvents` stub, because pako's copy of the scripts has no `run_events.py`.

**`app.py` has two jobs.** It is the GUI entry point and the PyInstaller entry, and it dispatches `--cli <script.py> args…` via `runpy` (the frozen bundle has no standalone `python`). `multiprocessing.freeze_support()` must stay first: faster-whisper's helper processes re-exec the bundle binary, and without it they boot a hidden second GUI that never exits. `transcribe_tool/paths.py` resolves scripts and resources in dev vs frozen (`sys._MEIPASS`) mode and prepends the bundled ffmpeg or Homebrew paths to `PATH`, since GUI apps don't inherit the terminal `PATH`.

### transcribe.py

- **Two backends behind `WhisperBackend.transcribe_file`.** `MlxBackend` shells out to the `mlx_whisper` CLI (found in `.venv/bin`, then `PATH`) once per file or chunk. `FasterWhisperBackend` loads the model in-process and keeps it until exit. `select_backend("auto")` picks mlx on Apple Silicon when the CLI is found, otherwise faster-whisper.
- **Model resolution** (`choose_model`): `--model` > `WHISPER_MODEL` env > `kk-turbo` for `--language kk` > `large-v3`. `kk-turbo` is a local folder per backend (`kazakh-whisper-large-v3-turbo-mlx`/`-ct2` under `WHISPER_MODELS_DIR`, default `~/.cache/whisper/models`), made by `tools/convert_kk_model.py`; implicit kk with a missing or incomplete folder falls back to `large-v3`, explicit kk exits 2. Short names map to `mlx-community/*` repos for mlx (`_MLX_ALIASES`) and to faster-whisper names via `_resolve_fw_model`. The GUI's Preferences field is stored as `faster_whisper_model` in config, but it is passed as `--model` (to whichever backend runs) only when it differs from the `large-v3` default, so the language rule still applies. The GUI labels use `resolve_model` through `transcribe_tool/engine.py` (it imports `transcribe.py` once and degrades to a label without the model if that fails).
- **Memory-safety guards (added after kernel panics on an 8 GB Mac):** a disk preflight (`WHISPER_MIN_DISK_GB`, default 8, re-checked before each file) and a machine-wide lock `~/.cache/whisper/transcribe.lock` shared with pako, so only one Whisper model is resident at a time. mlx takes the lock per subprocess invocation; faster-whisper holds it for the whole batch because its model stays loaded. Any new backend or model must take the same lock.
- **Long media** is split into 10-minute chunks with ffmpeg. `.transcribe_done.log` in the target folder records finished files, so a re-run resumes. With `--srt`, the chunk `.srt` files are merged with time offsets, and a file that has a `.txt` but no `.srt` is redone. Media without an audio stream is skipped.

### Other scripts

- `download.py` (yt-dlp): names files `<title> [<id>]`, keeps `.yt-dlp-archive.txt` to skip already-downloaded videos (`--force` bypasses it). Instagram posts are named `<account> <date> [<post id>]`. `migrate_folder.py` converts folders from the old naming without an id.
- `frames.py`: scene-change and interval frames via ffmpeg, OCR via the macOS Vision framework (pyobjc). OCR does not take the Whisper lock. It deduplicates repeated screens by comparing new text in changed regions, then renders `<name>.frames.md` against `<name>.srt`, so frames and transcription can run in either order.
  - Limitation: the OCR timeout/retry worker (`_OcrWorker`) runs only from source; in the frozen `.app` OCR stays in-process with no timeout, because spawning the bundle binary adds a second Dock icon, so a hung Vision call hangs the job.
- Settings: `transcribe_tool/config.py` → `~/Library/Application Support/TranscribeTool/config.json` (`%APPDATA%` on Windows).

## Constraints

- `transcribe.py` and `download.py` are **byte-identical** with `../pako/.claude/skills/transcribe/scripts/`. A change to either is copied to pako in the same change; the two copies forked once and silently drifted. `parse.py` in pako has already diverged and is not synced.
- Those shared scripts must stay **Python 3.9-compatible** (pako's skill venv is the system Python), even though this repo's venv is 3.13. Keep `from __future__ import annotations` and avoid 3.10+ syntax (`match`, runtime `X | Y` unions).
- The macOS build is arm64-only and unsigned. The Windows build uses the same spec but has to be built on Windows.

## Pipeline

`.claude/` is gitignored. `.claude/pipeline.config.md` configures the stage pipeline (task files under `.claude/tasks/<TICKET>/`). The GUI has no browser surface, so runtime checks of UI changes are done by the user, and CLI changes are checked with a real run on a short sample.
