import mlflow
import mlflow.sklearn

from mlflow import MlflowClient

from app.config import (
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    MODEL_ALIAS
)

def load_model(alias=MODEL_ALIAS):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    model_version = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, alias)
    version = model_version.version
    model_uri = f"models:/{REGISTERED_MODEL_NAME}/{version}"
    model = mlflow.sklearn.load_model(model_uri)
    return model, version