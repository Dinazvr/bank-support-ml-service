import hashlib
import subprocess
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
import pandas as pd

from pipeline.config import (
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME,
    SEED,
    TEST_SIZE,
    TRAIN_DATA_VERSION,
    EVAL_DATA_VERSION,
    LABELS
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def setup_mlflow():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

def log_parameters(name, model, train, val):
    mlflow.log_params({
        "model_name": name,
        "ngram_range": model.named_steps["tfidf"].ngram_range,
        "C": model.named_steps["classifier"].C,
        "max_iter": model.named_steps["classifier"].max_iter,
        "random_state": SEED,
        "test_size": TEST_SIZE,
        "train_size": len(train),
        "validation_size": len(val)
    })

def log_metrics(metrics):
    mlflow.log_metrics(metrics)

def get_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def log_versions():
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        text=True
    ).strip()

    git_status = subprocess.check_output(
        ["git", "status", "--porcelain"],
        cwd=PROJECT_ROOT,
        text=True
    ).strip()

    mlflow.set_tags({
        "train_data_version": TRAIN_DATA_VERSION,
        "eval_data_version": EVAL_DATA_VERSION,
        "train_sha256": get_sha256(PROJECT_ROOT / "data" / "train.csv"),
        "eval_sha256": get_sha256(PROJECT_ROOT / "eval" / "eval.csv"),
        "git_commit": git_commit,
        "git_dirty": str(bool(git_status))
    })

def log_artifacts(matrix, errors):
    matrix_df = pd.DataFrame(matrix, index=LABELS, columns=LABELS)
    matrix_df.index.name = "actual_label"
    mlflow.log_text(matrix_df.to_csv(), "confusion_matrix.csv")
    mlflow.log_text(errors.to_csv(index=False), "errors.csv")
    mlflow.log_artifact(str(PROJECT_ROOT / "pipeline" / "config.py"))
    mlflow.log_artifact(str(PROJECT_ROOT / "requirements.txt"))
    mlflow.log_artifact(str(PROJECT_ROOT / "data" / "checksums.sha256"))

def log_model(model, train):
    input_example = train["text"].head(3).tolist()

    signature = infer_signature(
        input_example,
        model.predict(input_example)
    )

    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        signature=signature
    )

    return model_info.model_uri