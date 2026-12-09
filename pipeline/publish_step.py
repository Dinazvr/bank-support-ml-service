from pathlib import Path
import json

import pandas as pd
import joblib
import mlflow

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from pipeline.config import REGISTERED_MODEL_NAME
from pipeline.tracking import get_sha256
from pipeline.register_model import register_model
from pipeline.set_aliases import promote_model

from pipeline.config import (
    ARTIFACTS_DIR,
    TRAIN_DATA_VERSION,
    EVAL_DATA_VERSION
)
from pipeline.evaluate import evaluate_model, get_errors
from pipeline.evaluate_independent import check_quality_gate
from pipeline.tracking import (
    setup_mlflow,
    log_parameters,
    log_metrics,
    log_versions,
    log_artifacts,
    log_model
)


def publish_step():
    artifacts_dir = Path(__file__).resolve().parents[1] / ARTIFACTS_DIR

    with open(
        artifacts_dir / "decision.json",
        encoding="utf-8"
    ) as file:
        decision = json.load(file)

    if (
        decision["quality_gate"] != "PASS"
        or not check_quality_gate(decision["metrics"])
    ):
        raise ValueError("Публикация модели заблокирована")

    name = decision["selected_model"]
    metrics = decision["metrics"]
    model_sha256 = get_sha256(artifacts_dir / f"{name}.joblib")
    model = joblib.load(artifacts_dir / f"{name}.joblib")

    train = pd.read_csv(artifacts_dir / "train.csv")
    val = pd.read_csv(artifacts_dir / "val.csv")

    _, matrix = evaluate_model(model, val)
    errors = get_errors(model, val)

    setup_mlflow()

    with mlflow.start_run(
        run_name=f"pipeline_{name}_{TRAIN_DATA_VERSION}"
    ) as run:
        log_parameters(name, model, train, val)
        log_metrics(metrics)
        log_versions()
        mlflow.set_tag("model_sha256", model_sha256)
        log_artifacts(matrix, errors)

        mlflow.set_tag(f"quality_gate_{EVAL_DATA_VERSION}", "PASS")
        mlflow.log_artifact(str(artifacts_dir / f"{name}_eval.csv"))
        mlflow.log_artifact(str(artifacts_dir / "decision.json"))

        model_uri = log_model(model, train)
        run_id = run.info.run_id

    print("Run ID:", run_id)
    print("Model URI:", model_uri)

    client = MlflowClient()

    try:
        registered_model = client.get_registered_model(
            REGISTERED_MODEL_NAME
        )
        current_version = registered_model.aliases.get("champion")

    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise

        current_version = None

    if current_version is not None:
        current_model = client.get_model_version(
            REGISTERED_MODEL_NAME, current_version
        )

        current_run = mlflow.get_run(current_model.run_id)
        new_run = mlflow.get_run(run_id)

        tags = [
            "model_sha256",
            "train_sha256",
            "eval_sha256"
        ]

        if all(
            new_run.data.tags.get(tag) is not None
            and current_run.data.tags.get(tag)
            == new_run.data.tags.get(tag)
            for tag in tags
        ):
            print("Модель и данные не изменились")
            print("Регистрация новой версии пропущена")

            return run_id

    model_version = register_model(run_id)
    promote_model(model_version.version)

    return run_id

if __name__ == "__main__":
    publish_step()