from mlflow import MlflowClient
from pipeline.config import REGISTERED_MODEL_NAME
from pipeline.tracking import setup_mlflow

def promote_model(version):
    setup_mlflow()
    client = MlflowClient()
    model_version = client.get_model_version(REGISTERED_MODEL_NAME, version)

    if model_version.status != "READY":
        raise ValueError("Модель не готова")

    registered_model = client.get_registered_model(REGISTERED_MODEL_NAME)
    current_version = registered_model.aliases.get("champion")

    if str(current_version) == str(version):
        print("Модель уже является champion")
        return

    if current_version is not None:
        client.set_registered_model_alias(
            REGISTERED_MODEL_NAME,
            "previous",
            current_version
        )

    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME,
        "champion",
        version
    )

    print(f"champion: version {version}")