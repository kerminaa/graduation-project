"""All settings in one place. Every other file reads its paths and numbers from here."""
import json
import os
from pathlib import Path

# Where the models, the cut-off file and the chat database are (each can be changed with an environment variable).
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
CLASSIFIER_PATH = Path(os.environ.get("CLASSIFIER_PATH", MODELS_DIR / "pneumonia_model.keras"))
UNET_PATH = Path(os.environ.get("UNET_PATH", MODELS_DIR / "unet_lungs.keras"))
THRESHOLD_PATH = Path(os.environ.get("THRESHOLD_PATH", MODELS_DIR / "threshold.json"))
CHAT_DB = Path(os.environ.get("CHAT_DB", ROOT / "data" / "lungcare.db"))

# Picture sizes, and the cut-off used only if threshold.json is missing (score above it = pneumonia).
IMG_SIZE = 224
MAX_INPUT_SIDE = 1024
DEFAULT_THRESHOLD = 0.5

# Confidence from 90% up is "high", from 70% up "moderate", below that "low".
HIGH_CONFIDENCE = 0.90
MODERATE_CONFIDENCE = 0.70

# Heatmap: how far past the lung edge colours may reach, what counts as "hot" when naming lung zones,
# the share a zone needs to be named, and the share of heat that must be inside the chest to name any zone.
HEATMAP_LUNG_MARGIN = 0.04
HEATMAP_ZONE_THRESHOLD = 0.5
ZONE_MIN_SHARE = 0.15
MIN_INSIDE_LUNG = 0.5

# Printed at the end of every report.
DISCLAIMER = ("Decision-support tool for educational use only. It is not a medical diagnosis "
              "and does not replace a doctor or radiologist.")


def _setting(key, default):
    """One value from threshold.json, or default if the file or the value is missing."""
    try:
        return json.loads(THRESHOLD_PATH.read_text(encoding="utf-8")).get(key, default)
    except Exception:
        return default


def load_threshold():
    """Decision threshold saved by notebook 01, kept between 0.05 and 0.95. Falls back to 0.5."""
    try:
        return min(max(float(_setting("threshold", DEFAULT_THRESHOLD)), 0.05), 0.95)
    except (TypeError, ValueError):
        return DEFAULT_THRESHOLD


def load_crop():
    """True if the classifier was trained on X-rays cut to the lungs."""
    return bool(_setting("crop", False))


def load_antialias():
    """How the training notebook shrank the X-rays. The app must do it the same way."""
    return bool(_setting("antialias", False))
