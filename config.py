"""Central configuration for FASH.io — all thresholds and paths live here."""

import json
import logging
import os
import warnings
from pathlib import Path

# ---------------------------------------------------------------------------
# Warning suppression — must run before any model imports
# ---------------------------------------------------------------------------

# sklearn: LabelEncoder pickled with 1.6.1, running on 1.8.x — safe to ignore
warnings.filterwarnings("ignore", message=".*Trying to unpickle estimator.*")
warnings.filterwarnings("ignore", message=".*InconsistentVersionWarning.*")

# open_clip: QuickGELU config mismatch vs pretrained tag — cosmetic only
warnings.filterwarnings("ignore", message=".*QuickGELU.*")
warnings.filterwarnings("ignore", category=UserWarning, module="open_clip.*")

# Silence all huggingface_hub loggers (unauthenticated rate-limit nag, progress bars)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub.utils._http").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub.utils.tqdm").setLevel(logging.ERROR)
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT_DIR = Path(__file__).parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DATA_DIR = ROOT_DIR / "data"
LOG_DIR = ROOT_DIR / "logs"

DATA_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

# Artifact paths
CLIP_MODEL_PATH = ARTIFACTS_DIR / "best_clip_fashion.pt"
CLASSIFIER_MODEL_PATH = ARTIFACTS_DIR / "category_classifier.pt"
LABEL_ENCODER_PATH = ARTIFACTS_DIR / "label_encoder.pkl"
FAISS_INDEX_PATH = ARTIFACTS_DIR / "catalog_faiss.index"
CATALOG_EMBEDDINGS_PATH = ARTIFACTS_DIR / "catalog_embeddings.npy"
CATALOG_METADATA_PATH = ARTIFACTS_DIR / "catalog_metadata.csv"

# Database
DB_PATH = DATA_DIR / "fash_io.db"

# Log files
REQUEST_LOG_PATH = LOG_DIR / "requests.jsonl"
ALERT_LOG_PATH = LOG_DIR / "alerts.jsonl"

# ---------------------------------------------------------------------------
# Loaded artifact configs
# ---------------------------------------------------------------------------

with open(ARTIFACTS_DIR / "preprocessing_config.json") as _f:
    PREPROCESSING_CONFIG: dict = json.load(_f)

with open(ARTIFACTS_DIR / "baseline_metrics.json") as _f:
    BASELINE_METRICS: dict = json.load(_f)

with open(ARTIFACTS_DIR / "embedding_baseline_distribution.json") as _f:
    EMBEDDING_BASELINE: dict = json.load(_f)

_qwen_metrics_path = ARTIFACTS_DIR / "qwen_metrics.json"
QWEN_METRICS: dict = json.load(open(_qwen_metrics_path)) if _qwen_metrics_path.exists() else {}

# ---------------------------------------------------------------------------
# Model config (mirrors preprocessing_config.json exactly)
# ---------------------------------------------------------------------------

IMAGE_SIZE: int = PREPROCESSING_CONFIG["image_size"]             # 224
MODEL_NAME: str = PREPROCESSING_CONFIG["model_name"]             # ViT-B-32
PRETRAINED: str = PREPROCESSING_CONFIG["pretrained"]             # openai
NORMALIZE_MEAN: list[float] = PREPROCESSING_CONFIG["normalize_mean"]
NORMALIZE_STD: list[float] = PREPROCESSING_CONFIG["normalize_std"]
INTERPOLATION: str = PREPROCESSING_CONFIG["interpolation"]       # bicubic
INPUT_FORMAT: str = PREPROCESSING_CONFIG["input_format"]         # RGB
MAX_TEXT_LENGTH: int = PREPROCESSING_CONFIG["max_text_length"]   # 77
EMBEDDING_DIM: int = PREPROCESSING_CONFIG["embedding_dim"]       # 512
INDEX_METRIC: str = PREPROCESSING_CONFIG["index_metric"]         # inner_product

# ---------------------------------------------------------------------------
# Inference thresholds
# ---------------------------------------------------------------------------

CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.50"))
DUPLICATE_SIMILARITY_THRESHOLD: float = float(os.getenv("DUPLICATE_THRESHOLD", "0.95"))
LOW_CONFIDENCE_FLAG: float = float(os.getenv("LOW_CONFIDENCE_FLAG", "0.40"))

# ---------------------------------------------------------------------------
# Latency budgets (milliseconds)
# ---------------------------------------------------------------------------

LATENCY_BUDGET_MS: int = 500          # end-to-end SLA
P99_LATENCY_WARN_MS: int = 2_000      # warn if p99 > this (first-request zero-shot warmup included)
EMBED_LATENCY_BUDGET_MS: int = 80
CLASSIFY_LATENCY_BUDGET_MS: int = 80
GENERATE_LATENCY_BUDGET_MS: int = 50
SEARCH_LATENCY_BUDGET_MS: int = 30

# ---------------------------------------------------------------------------
# Drift / monitoring
# ---------------------------------------------------------------------------

DRIFT_THRESHOLD: float = float(os.getenv("DRIFT_THRESHOLD", "0.50"))
DRIFT_MIN_SAMPLES: int = 500             # minimum requests before drift alert fires
CONFIDENCE_DROP_THRESHOLD: float = 0.10  # absolute drop from baseline mean
FAILURE_RATE_THRESHOLD: float = 0.01     # 1% pipeline failure rate
DRIFT_WINDOW_SIZE: int = 500             # rolling window (requests)
METRICS_WINDOW_SIZE: int = 1000          # rolling window for latency percentiles

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

BLUR_THRESHOLD: float = float(os.getenv("BLUR_THRESHOLD", "80.0"))
MIN_IMAGE_DIMENSION: int = 64            # pixels
MAX_IMAGE_BYTES: int = 20 * 1024 * 1024  # 20 MB
ALLOWED_IMAGE_FORMATS: set[str] = {"JPEG", "PNG", "WEBP", "BMP"}
NON_PRODUCT_SIMILARITY_THRESHOLD: float = 0.22   # CLIP zero-shot threshold

# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

GENERATION_TIMEOUT_S: int = 10

# ---------------------------------------------------------------------------
# FAISS retrieval
# ---------------------------------------------------------------------------

DEFAULT_SEARCH_K: int = 10
CIRCUIT_BREAKER_THRESHOLD: int = 5    # consecutive FAISS failures before open
CIRCUIT_BREAKER_RESET_S: int = 60

# ---------------------------------------------------------------------------
# W&B (optional)
# ---------------------------------------------------------------------------

WANDB_PROJECT: str = os.getenv("WANDB_PROJECT", "fash-io")
WANDB_ENABLED: bool = os.getenv("WANDB_API_KEY", "") != ""

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

ENV: str = os.getenv("FASH_ENV", "dev")
DEBUG: bool = ENV == "dev"

# ---------------------------------------------------------------------------
# Model versioning (bumped at deployment)
# ---------------------------------------------------------------------------

CLIP_MODEL_VERSION: str = "clip-vit-b32-fashion-v1"
CLASSIFIER_VERSION: str = "classifier-fc256-v1"
GENERATOR_VERSION: str = "clip-zero-shot-v1"
