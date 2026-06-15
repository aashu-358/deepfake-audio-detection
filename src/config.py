import os

# Root directories
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "for-norm", "for-norm")
CACHE_DIR = os.path.join(DATA_DIR, "spectrogram_cache")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

# Audio processing settings
SAMPLE_RATE = 16000
DURATION = 4.0  # Duration in seconds for cropping/padding during training
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 128
F_MIN = 0
F_MAX = 8000

# Training settings
BATCH_SIZE = 128
NUM_EPOCHS = 10
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DEVICE = "cuda"  # Will default to cuda if available

# Random seed for reproducibility
SEED = 42

# Ensure directories exist
for d in [CHECKPOINT_DIR, OUTPUT_DIR, FIGURES_DIR, CACHE_DIR]:
    os.makedirs(d, exist_ok=True)
