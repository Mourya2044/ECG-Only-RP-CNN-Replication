"""Configuration, paths, hyperparameters, and paper benchmark tables."""
from __future__ import annotations

from pathlib import Path

# Directory layout separating input data, source code, and generated outputs.
ROOT_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT_DIR / "input" / "slpdb"
OUTPUT_DIR = ROOT_DIR / "output"
RP_IMAGES_DIR = OUTPUT_DIR / "rp_images"
METADATA_DIR = OUTPUT_DIR / "metadata"
MODELS_DIR = OUTPUT_DIR / "models"
METRICS_DIR = OUTPUT_DIR / "metrics"
FIGURES_DIR = OUTPUT_DIR / "figures"

# All 18 recordings from the MIT-BIH Polysomnographic Database (16 subjects).
RECORDS = [
    "slp01a", "slp01b", "slp02a", "slp02b", "slp03", "slp04",
    "slp14", "slp16", "slp32", "slp37", "slp41", "slp45",
    "slp48", "slp59", "slp60", "slp61", "slp66", "slp67x",
]


def subject_group(record: str) -> str:
    """Map recording IDs to subject IDs (a/b pairs belong to the same patient)."""
    if record in ("slp01a", "slp01b"):
        return "subject01"
    if record in ("slp02a", "slp02b"):
        return "subject02"
    return record


# Signal preprocessing & segmentation parameters (Section 2.2 & Section 3).
TARGET_FS = 128
WINDOW_SEC = 8
EPOCH_SEC = 30
HORIZONS = [30, 60, 90, 120]

# ECG Recurrence Plot parameters (Section 2.3 & Section 3).
EMBEDDING_DIM = 4       # m = 4 for ECG
TIME_DELAY = 5          # tau = 5 for ECG
EPSILON_RATIO = 0.10    # 10% of maximum phase-space diameter
RP_IMAGE_SIZE = 224     # Input resolution for ResNet-18 and ShuffleNet

# CNN fine-tuning hyperparameters (Section 3).
LR = 1e-4
BETAS = (0.9, 0.99)
BATCH_SIZE = 32
DEFAULT_EPOCHS = 20
SEED = 42

# Reported MIT-BIH ECG-only benchmarks from Taghizadegan et al. (2021),
# Tables 2 (RP-ShuffleNet) and 4 (RP-ResNet-18). Values are decimals in [0, 1].
PAPER_ECG_BENCHMARKS = {
    "shufflenet": {
        "10fold": {
            30:  {"accuracy": 0.7950, "sensitivity": 0.7842, "specificity": 0.7825, "precision": 0.7810, "paper_auc": 0.7845},
            60:  {"accuracy": 0.7140, "sensitivity": 0.7125, "specificity": 0.7117, "precision": 0.7119, "paper_auc": 0.7112},
            90:  {"accuracy": 0.6291, "sensitivity": 0.6274, "specificity": 0.6252, "precision": 0.6222, "paper_auc": 0.6239},
            120: {"accuracy": 0.5836, "sensitivity": 0.5813, "specificity": 0.5792, "precision": 0.5772, "paper_auc": 0.5742},
        },
        "tt": {
            30:  {"accuracy": 0.7771, "sensitivity": 0.7759, "specificity": 0.7736, "precision": 0.7725, "paper_auc": 0.7724},
            60:  {"accuracy": 0.6942, "sensitivity": 0.6928, "specificity": 0.6910, "precision": 0.6907, "paper_auc": 0.6893},
            90:  {"accuracy": 0.6042, "sensitivity": 0.6031, "specificity": 0.6019, "precision": 0.6012, "paper_auc": 0.6005},
            120: {"accuracy": 0.5476, "sensitivity": 0.5461, "specificity": 0.5437, "precision": 0.5421, "paper_auc": 0.5432},
        },
        "loso": {
            30:  {"accuracy": 0.7551, "sensitivity": 0.7532, "specificity": 0.7525, "precision": 0.7515, "paper_auc": 0.7513},
            60:  {"accuracy": 0.6739, "sensitivity": 0.6724, "specificity": 0.6720, "precision": 0.6709, "paper_auc": 0.6754},
            90:  {"accuracy": 0.5921, "sensitivity": 0.5932, "specificity": 0.5946, "precision": 0.5921, "paper_auc": 0.5929},
            120: {"accuracy": 0.5342, "sensitivity": 0.5339, "specificity": 0.5324, "precision": 0.5307, "paper_auc": 0.5318},
        },
    },
    "resnet18": {
        "10fold": {
            30:  {"accuracy": 0.7815, "sensitivity": 0.7812, "specificity": 0.7806, "precision": 0.7810, "paper_auc": 0.7815},
            60:  {"accuracy": 0.7125, "sensitivity": 0.7114, "specificity": 0.7111, "precision": 0.7104, "paper_auc": 0.7121},
            90:  {"accuracy": 0.6263, "sensitivity": 0.6255, "specificity": 0.6249, "precision": 0.6235, "paper_auc": 0.6243},
            120: {"accuracy": 0.5832, "sensitivity": 0.5810, "specificity": 0.5787, "precision": 0.5775, "paper_auc": 0.5768},
        },
        "tt": {
            30:  {"accuracy": 0.7753, "sensitivity": 0.7748, "specificity": 0.7736, "precision": 0.7728, "paper_auc": 0.7735},
            60:  {"accuracy": 0.6936, "sensitivity": 0.6927, "specificity": 0.6918, "precision": 0.6912, "paper_auc": 0.6936},
            90:  {"accuracy": 0.6040, "sensitivity": 0.6032, "specificity": 0.6027, "precision": 0.6010, "paper_auc": 0.6023},
            120: {"accuracy": 0.5470, "sensitivity": 0.5453, "specificity": 0.5442, "precision": 0.5433, "paper_auc": 0.5448},
        },
        "loso": {
            30:  {"accuracy": 0.7534, "sensitivity": 0.7525, "specificity": 0.7513, "precision": 0.7519, "paper_auc": 0.7526},
            60:  {"accuracy": 0.6730, "sensitivity": 0.6721, "specificity": 0.6717, "precision": 0.6711, "paper_auc": 0.6726},
            90:  {"accuracy": 0.5919, "sensitivity": 0.5921, "specificity": 0.5912, "precision": 0.5919, "paper_auc": 0.5912},
            120: {"accuracy": 0.5346, "sensitivity": 0.5340, "specificity": 0.5337, "precision": 0.5325, "paper_auc": 0.5325},
        },
    },
}


def ensure_output_dirs() -> None:
    """Create all output subdirectories if they do not exist."""
    for d in (RP_IMAGES_DIR, METADATA_DIR, MODELS_DIR, METRICS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
