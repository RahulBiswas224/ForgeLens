"""Settings shared across the project.

Everything that is a "magic number" in more than one place lives here, so
changing it (for example the ELA JPEG quality) is a one-line edit.
"""
from pathlib import Path

# Repository root, worked out from this file's location so the code runs
# the same no matter which folder you launch it from.
ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
FAILURE_DIR = RESULTS_DIR / "failure_cases"

DEFAULT_MODEL_PATH = MODELS_DIR / "best.pt"
FUSION_PATH = MODELS_DIR / "fusion.json"

# Classical forensics work on a capped version of the image. ELA needs the
# JPEG grid to survive, so it gets a bigger cap than the other two modules.
ELA_MAX_SIDE = 1280
CLASSICAL_MAX_SIDE = 512

# JPEG quality used for the ELA re-save. 90 is the usual choice.
ELA_QUALITY = 90

# Input size for the CNN.
CNN_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Fallbacks used until tune_fusion.py writes models/fusion.json.
DEFAULT_THRESHOLD = 0.5
DEFAULT_CLASSICAL_WEIGHT = 0.35

# Upload limits for the dashboard.
MAX_UPLOAD_MB = 10
ALLOWED_EXTENSIONS = ("jpg", "jpeg", "png")
