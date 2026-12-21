from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
CHECKPOINT_DIR = ROOT / "checkpoints"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = ROOT / "report" / "figures"

DATASET_NAME = "allegro/summarization-polish-summaries-corpus"
DATASET_CONFIG = None
DATASET_URL = "https://huggingface.co/datasets/allegro/summarization-polish-summaries-corpus"
MODEL_NAME = "allegro/plt5-small"
SOURCE_PREFIX = "summarize: "

SEED = 42
MAX_SOURCE_LENGTH = 512
MAX_TARGET_LENGTH = 256
MIN_SOURCE_CHARS = 400
MIN_TARGET_CHARS = 80

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "SpeakLeash/bielik-11b-v3.0-instruct:Q4_K_M"
