import os

# Project root (one level above src/)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Data + output folders (absolute paths)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
ANALYSIS_DIR = os.path.join(PROJECT_ROOT, "analysis")

# Bands and classes (edit if required)
BANDS = [
    "K850_balance",
    "K590_balance",
    "K665_balance",
    "blueIR_balance",
    "K720_balance",
    "hotmirror_balance",
]

CLASSES = [
    "Potato_healthy",
    "Potato_diseased",
    "Papaya_healthy",
    "Papaya_diseased",
    "Tomato_healthy",
    "Tomato_diseased",
]

# Training defaults
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-4
NUM_WORKERS = 4

# Default backbones
DEFAULT_BACKBONE = "resnet50"
VIT_NAME = "vit_base_patch16_224"
