from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

TRAIN_FILES = [
    DATA_DIR / f"emnist_balanced_train_part{part}.csv"
    for part in range(1, 6)
]

TEST_FILE = DATA_DIR / "emnist_balanced_test.csv"
MAPPING_FILE = DATA_DIR / "emnist_balanced_mapping.csv"

IMAGE_HEIGHT = 28
IMAGE_WIDTH = 28
IMAGE_CHANNELS = 1
NUM_CLASSES = 47

VALIDATION_FRACTION = 0.1
RANDOM_SEED = 42

BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_EPOCHS = 10

MODEL_FILE = MODELS_DIR / "best_character_cnn.pt"
