import mlflow
from mlflow import MlflowClient

from pipeline.config import REGISTERED_MODEL_NAME, EVAL_DATA_VERSION
from pipeline.tracking import setup_mlflow


def register_model(run_id):
    setup_mlflow()

    run = mlflow.get_run(run_id)

    if (
        run.info.status != "FINISHED"
        or run.data.tags.get(
            f"quality_gate_{EVAL_DATA_VERSION}"
        ) != "PASS"
    ):
        raise ValueError("Модель не прошла quality gate")

    client = MlflowClient()

    versions = client.search_model_versions(
        f"name = '{REGISTERED_MODEL_NAME}' "
        f"AND run_id = '{run_id}'"
    )

    if versions:
        model_version = versions[0]
    else:
        model_version = mlflow.register_model(
            model_uri=f"runs:/{run_id}/model",
            name=REGISTERED_MODEL_NAME
        )

    print("Название модели:", model_version.name)
    print("Версия модели:", model_version.version)
    print("Run ID:", run_id)

    return model_version