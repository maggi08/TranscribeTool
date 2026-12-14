#!/usr/bin/env python3
"""Developer tool: convert the Kazakh Whisper checkpoint into local MLX and CTranslate2 folders.

Source: shyngys879/kazakh-whisper-large-v3-turbo (Apache-2.0, transformers format only).
Result, under --out-dir (default ~/.cache/whisper/models):
  kazakh-whisper-large-v3-turbo-mlx   config.json + weights.safetensors   (mlx_whisper)
  kazakh-whisper-large-v3-turbo-ct2   model.bin, config.json, tokenizer.json, ...  (faster-whisper)

Run it with the app venv (it needs torch + mlx_whisper, which are already there):
  .venv/bin/python tools/convert_kk_model.py [--out-dir DIR] [--force]

Nothing is installed into the app venv: the CTranslate2 converter needs `transformers`, so it runs
in a throw-away `uv run --with transformers` environment layered on that venv's interpreter.
This script is developer-only and is not bundled into the .app (the PyInstaller spec lists the
bundled scripts explicitly).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from collections.abc import Callable
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # for `import transcribe`; sys.path[0] is already tools/ when run as a script

import const  # noqa: E402  (tools/const.py)

GIB = 1024**3


class StepError(Exception):
    """A conversion step failed; the message names the step and how to retry."""

    def __init__(self, step: str, message: str) -> None:
        super().__init__(f"step '{step}' failed: {message}")
        self.step = step


def log(message: str) -> None:
    print(f"[convert-kk] {message}", flush=True)


def dir_size_mb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())

    return total / 1024**2


def is_complete(folder: Path, required: tuple[str, ...]) -> bool:
    return all((folder / name).is_file() and (folder / name).stat().st_size > 0 for name in required)


def remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def check_resources(out_dir: Path) -> None:
    pages = os.sysconf("SC_PHYS_PAGES")
    page_size = os.sysconf("SC_PAGE_SIZE")
    mem_gb = pages * page_size / GIB
    out_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out_dir).free / GIB
    log(f"physical memory: {mem_gb:.0f} GiB, free disk at {out_dir}: {free_gb:.0f} GiB")

    if mem_gb < const.LOW_MEMORY_GB:
        log("warning: low physical memory; conversions run one after another under the Whisper lock")

    if free_gb < const.MIN_FREE_DISK_GB:
        raise StepError("preflight", f"need {const.MIN_FREE_DISK_GB} GiB free, have {free_gb:.1f} GiB")


def download_snapshot() -> Path:
    from huggingface_hub import snapshot_download

    log(f"download: {const.HF_REPO} (no-op if already in the Hugging Face cache)")
    try:
        path = Path(snapshot_download(repo_id=const.HF_REPO, allow_patterns=const.HF_ALLOW_PATTERNS))
    except Exception as exc:  # network, disk, hub errors all mean the same thing here
        raise StepError("download", f"{exc}") from exc

    if not (path / "model.safetensors").is_file():
        raise StepError("download", f"no model.safetensors in snapshot {path}")

    log(f"snapshot: {path} ({dir_size_mb(path):.0f} MB)")

    return path


def alignment_heads_from(snapshot: Path) -> list[list[int]]:
    config_path = snapshot / "generation_config.json"

    try:
        heads = json.loads(config_path.read_text()).get("alignment_heads")
    except (OSError, ValueError) as exc:
        raise StepError("alignment-heads", f"cannot read {config_path}: {exc}") from exc

    if not heads:
        raise StepError("alignment-heads", f"no alignment_heads in {config_path}")

    try:
        return [[int(layer), int(head)] for layer, head in heads]
    except (TypeError, ValueError) as exc:
        raise StepError("alignment-heads", f"malformed alignment_heads in {config_path}: {exc}") from exc


def fetch_convert_module(work_dir: Path) -> ModuleType:
    """Return mlx-examples whisper/convert.py pinned to a commit, executing exactly the verified bytes."""
    work_dir.mkdir(parents=True, exist_ok=True)
    target = work_dir / f"mlx_examples_whisper_convert_{const.MLX_CONVERT_COMMIT[:8]}.py"

    if target.is_file():
        data = target.read_bytes()
    else:
        log(f"fetch: {const.MLX_CONVERT_URL}")

        try:
            with urllib.request.urlopen(const.MLX_CONVERT_URL, timeout=const.NETWORK_TIMEOUT_S) as resp:
                data = resp.read()
        except (OSError, HTTPException) as exc:  # HTTPException: IncompleteRead and friends
            raise StepError("mlx-fetch-convert", f"{exc}") from exc

    digest = hashlib.sha256(data).hexdigest()

    if digest != const.MLX_CONVERT_SHA256:
        remove(target)
        raise StepError("mlx-fetch-convert", f"sha256 mismatch: got {digest}, expected {const.MLX_CONVERT_SHA256}")

    if not target.is_file():
        target.write_bytes(data)  # cached only after the hash matched

    log(f"convert.py: commit {const.MLX_CONVERT_COMMIT[:8]}, sha256 verified ({target})")
    module = ModuleType("mlx_examples_whisper_convert")
    module.__file__ = str(target)

    try:
        exec(compile(data, str(target), "exec"), module.__dict__)  # the verified bytes, no second read, no .pyc
    except Exception as exc:
        raise StepError("mlx-convert", f"cannot load convert.py: {exc}") from exc

    for cache in work_dir.rglob("__pycache__"):
        remove(cache)

    return module


def convert_mlx(snapshot: Path, tmp_dir: Path, work_dir: Path, heads: list[list[int]]) -> None:
    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_flatten

    convert = fetch_convert_module(work_dir)
    log(f"mlx: converting to float16, alignment_heads from generation_config.json: {heads}")

    try:
        model = convert.convert(str(snapshot), mx.float16)
    except Exception as exc:
        raise StepError("mlx-convert", f"convert.py failed: {exc}") from exc

    # convert.py leaves alignment_heads at the library default for HF checkpoints (last half of
    # the decoder layers); the fine-tune ships its own six heads, set them so they are saved.
    try:
        model.set_alignment_heads(np.array(heads, dtype=np.int64))
    except Exception as exc:
        raise StepError("alignment-heads", f"cannot set alignment_heads {heads}: {exc}") from exc

    weights = dict(tree_flatten(model.parameters()))
    check_no_missing_weights(convert, snapshot, weights)

    tmp_dir.mkdir(parents=True)
    mx.save_safetensors(str(tmp_dir / const.MLX_WEIGHTS_FILE), weights)
    config = dict(vars(model.dims))
    config["model_type"] = "whisper"
    (tmp_dir / "config.json").write_text(json.dumps(config, indent=4))

    del model, weights
    gc.collect()
    verify_mlx(tmp_dir, heads)


def check_no_missing_weights(convert: ModuleType, snapshot: Path, weights: dict) -> None:
    """convert.py loads with strict=False: a checkpoint key it did not map would stay random."""
    import mlx.core as mx

    try:
        source = mx.load(str(snapshot / "model.safetensors"))
        config = json.loads((snapshot / "config.json").read_text())
        remapped, _ = convert.hf_to_pt(source, config)
    except Exception as exc:
        raise StepError("mlx-convert", f"cannot map checkpoint weights: {exc}") from exc

    expected = {k.replace("mlp.0", "mlp1").replace("mlp.2", "mlp2") for k in remapped}
    expected.discard("encoder.positional_embedding")  # sinusoid, rebuilt by the model
    actual = set(weights) - {"alignment_heads"}

    if expected != actual:
        raise StepError(
            "mlx-convert",
            f"weight names differ: missing in result {sorted(expected - actual)[:5]}, "
            f"unexpected {sorted(actual - expected)[:5]}",
        )

    log(f"mlx: all {len(actual)} checkpoint tensors mapped")


def verify_mlx(folder: Path, heads: list[list[int]]) -> None:
    from mlx_whisper.load_models import load_model

    model = load_model(str(folder))
    loaded = sorted(map(tuple, model.alignment_heads.tolist()))

    if loaded != sorted(map(tuple, heads)):
        raise StepError("mlx-verify", f"alignment_heads after load are {loaded}, expected {heads}")

    log(f"mlx: load_model OK, alignment_heads = {loaded}")
    del model
    gc.collect()


def ct2_command(snapshot: Path, tmp_dir: Path) -> list[str]:
    venv_python = Path(sys.executable)
    cmd = ["uv", "run", "--no-project", "--python", str(venv_python)]

    for requirement in const.CT2_EXTRA_REQUIREMENTS:
        cmd += ["--with", requirement]

    cmd += [
        "--",
        "python", "-c", const.CT2_CONVERTER_ENTRY,
        "--model", str(snapshot),
        "--output_dir", str(tmp_dir),
        "--quantization", const.CT2_QUANTIZATION,
        "--copy_files", *const.CT2_COPY_FILES,
    ]  # fmt: skip

    return cmd


def verify_ct2(folder: Path, heads: list[list[int]]) -> None:
    config_path = folder / const.CONFIG_FILE

    try:
        config = json.loads(config_path.read_text())
        loaded = sorted(tuple(pair) for pair in config.get("alignment_heads") or [])
    except (OSError, ValueError, TypeError) as exc:
        raise StepError("ct2-verify", f"cannot read alignment_heads from {config_path}: {exc}") from exc

    if loaded != sorted(map(tuple, heads)):
        raise StepError("ct2-verify", f"alignment_heads in {config_path} are {loaded}, expected {heads}")

    log(f"ct2: config.json OK, alignment_heads = {loaded}")


def convert_ct2(snapshot: Path, tmp_dir: Path, heads: list[list[int]]) -> None:
    if shutil.which("uv") is None:
        raise StepError("ct2-convert", "uv not found on PATH (install: https://docs.astral.sh/uv/)")

    cmd = ct2_command(snapshot, tmp_dir)
    log(f"ct2: running {shlex.join(cmd)}")
    result = subprocess.run(cmd, check=False)

    if result.returncode != 0:
        raise StepError("ct2-convert", f"converter exited with code {result.returncode}")

    if not is_complete(tmp_dir, const.CT2_REQUIRED_FILES):
        raise StepError("ct2-convert", f"output is missing files from {const.CT2_REQUIRED_FILES}")

    verify_ct2(tmp_dir, heads)


@dataclass
class Target:
    name: str
    final_dir: Path
    tmp_dir: Path
    required: tuple[str, ...]
    build: Callable[[Path, Path, list[list[int]]], None]  # (tmp_dir, snapshot, alignment_heads)

    @property
    def old_dir(self) -> Path:
        return self.final_dir.with_name(self.final_dir.name + const.OLD_SUFFIX)


def recover_stale_old(target: Target) -> None:
    """A *.old left by an interrupted swap: drop it only when a working copy is in place, else restore it."""
    if not target.old_dir.exists():
        return

    if is_complete(target.final_dir, target.required):
        remove(target.old_dir)
    else:
        log(f"{target.name}: restoring {target.old_dir} left by an interrupted run")
        remove(target.final_dir)
        target.old_dir.rename(target.final_dir)


def swap_in(target: Target) -> bool:
    """Move the built folder into place, keeping the previous one as *.old; True if there was one."""
    had_old = target.final_dir.exists()

    if had_old:
        target.final_dir.rename(target.old_dir)

    try:
        target.tmp_dir.rename(target.final_dir)
    except OSError:
        if had_old:
            target.old_dir.rename(target.final_dir)

        raise

    return had_old


def commit(targets: list[Target]) -> None:
    """Swap every built folder in; if one swap fails, put the already swapped ones back."""
    swapped: list[tuple[Target, bool]] = []

    try:
        for target in targets:
            swapped.append((target, swap_in(target)))
    except OSError as exc:
        for done, had_old in reversed(swapped):
            try:
                remove(done.final_dir)

                if had_old:
                    done.old_dir.rename(done.final_dir)
            except OSError as rollback_exc:
                log(f"rollback of {done.final_dir} failed: {rollback_exc}; previous copy is in {done.old_dir}")

        raise StepError("install", f"cannot swap the new folders into place: {exc}") from exc

    for done, _ in swapped:
        remove(done.old_dir)


def build_all(targets: list[Target], snapshot: Path, heads: list[list[int]]) -> None:
    import transcribe

    for target in targets:
        remove(target.tmp_dir)
        log(f"{target.name}: build -> {target.tmp_dir}")

        with transcribe.whisper_lock():
            target.build(target.tmp_dir, snapshot, heads)

    commit(targets)

    for target in targets:
        log(f"{target.name}: done, {target.final_dir} ({dir_size_mb(target.final_dir):.0f} MB)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--out-dir", type=Path, default=const.DEFAULT_OUT_DIR, help="parent folder of the two model folders"
    )
    parser.add_argument("--force", action="store_true", help="rebuild even if both folders are complete")

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = args.out_dir.expanduser().resolve()
    mlx_dir = out_dir / const.MLX_DIR_NAME
    ct2_dir = out_dir / const.CT2_DIR_NAME
    work_dir = out_dir / const.WORK_DIR_NAME

    targets = [
        Target(
            "mlx", mlx_dir, mlx_dir.with_name(mlx_dir.name + const.TMP_SUFFIX), const.MLX_REQUIRED_FILES,
            lambda tmp, snapshot, heads: convert_mlx(snapshot, tmp, work_dir, heads),
        ),
        Target(
            "ct2", ct2_dir, ct2_dir.with_name(ct2_dir.name + const.TMP_SUFFIX), const.CT2_REQUIRED_FILES,
            lambda tmp, snapshot, heads: convert_ct2(snapshot, tmp, heads),
        ),
    ]  # fmt: skip
    retry = shlex.join([sys.executable, str(Path(__file__).resolve()), "--out-dir", str(out_dir)])
    retry += " --force" if args.force else ""

    try:
        for target in targets:
            recover_stale_old(target)

        todo = [t for t in targets if args.force or not is_complete(t.final_dir, t.required)]

        if not todo:
            log("both model folders already exist, nothing to download or convert (use --force to rebuild):")

            for target in targets:
                log(f"  {target.final_dir}")

            return 0

        check_resources(out_dir)
        snapshot = download_snapshot()
        heads = alignment_heads_from(snapshot)

        for target in targets:
            if target not in todo:
                log(f"{target.name}: folder is complete, skipped")

        build_all(todo, snapshot, heads)
    except StepError as exc:
        print(f"Error: {exc}\nRetry: {retry}", file=sys.stderr)

        return 1
    finally:
        for target in targets:
            remove(target.tmp_dir)

    log("all done")

    return 0


if __name__ == "__main__":
    sys.exit(main())
