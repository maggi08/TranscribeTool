"""Constants of the developer tools in this folder."""
import sys
from pathlib import Path

HF_REPO = "shyngys879/kazakh-whisper-large-v3-turbo"
HF_ALLOW_PATTERNS = ["*.json", "model.safetensors", "*.txt"]

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # transcribe.py owns the models folder
import transcribe  # noqa: E402

DEFAULT_OUT_DIR = transcribe._models_dir()
MLX_DIR_NAME = transcribe.KK_MLX_DIR_NAME
CT2_DIR_NAME = transcribe.KK_CT2_DIR_NAME

# What makes a converted folder "complete": all of these files exist and are not empty.
MLX_REQUIRED_FILES = transcribe.KK_MLX_REQUIRED_FILES
CT2_REQUIRED_FILES = transcribe.KK_CT2_REQUIRED_FILES
CT2_COPY_FILES = ("tokenizer.json", "preprocessor_config.json")
CT2_QUANTIZATION = "float16"

# ml-explore/mlx-examples is MIT-licensed (Copyright (c) 2023-2024 Apple Inc.).
# convert.py is fetched at run time from this exact commit and refused if the hash differs.
MLX_CONVERT_COMMIT = "e52c128d113f10546f0fa391f87edcc58d3880cb"
MLX_CONVERT_URL = (
    "https://raw.githubusercontent.com/ml-explore/mlx-examples/"
    f"{MLX_CONVERT_COMMIT}/whisper/convert.py"
)
MLX_CONVERT_SHA256 = "1f1de41ac5d3faeb241bcea97a3f99c760b802cd92e02715699c17b5658f5cb2"
MLX_WEIGHTS_FILE = "weights.safetensors"  # the name mlx_whisper.load_models reads

# Temporary environment for ct2-transformers-converter: transformers (and nothing else) is
# added on top of the app venv, so the venv itself never gets it. Pinned to the version the
# conversion was tested with (5.27.1): an unpinned `transformers` can change the converter's input
# handling between runs and silently change the result.
CT2_EXTRA_REQUIREMENTS = ("transformers==5.27.1",)

# The venv's `ct2-transformers-converter` script has the venv interpreter in its shebang, which
# cannot see the temporary transformers; call the same entry point from the layered interpreter.
CT2_CONVERTER_ENTRY = (
    "from ctranslate2.converters.transformers import main; main()"
)

CONFIG_FILE = "config.json"
WORK_DIR_NAME = ".kk-convert-work"
TMP_SUFFIX = ".tmp"
OLD_SUFFIX = ".old"

MIN_FREE_DISK_GB = 8
LOW_MEMORY_GB = 12
NETWORK_TIMEOUT_S = 60
