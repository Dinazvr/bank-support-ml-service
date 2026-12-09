import os

SEED = 42
TEST_SIZE = 0.2

TRAIN_DATA_VERSION = "train_v2"
EVAL_DATA_VERSION = "eval_v2"

LABELS = ["cards", "loans", "transfers", "technical_support"]

C = 1.0
MAX_ITER = 1000

BASELINE_NGRAM_RANGE = (1, 1)
CANDIDATE_NGRAM_RANGE = (1, 2)

MIN_MACRO_F1 = 0.75

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MLFLOW_EXPERIMENT_NAME = "bank-support-classification"

REGISTERED_MODEL_NAME = "bank-support-classifier"

ARTIFACTS_DIR = "artifacts"