import mlflow

from pipeline.prepare import prepare_data
from pipeline.train import (
    create_baseline,
    create_candidate,
    train_model
)
from pipeline.evaluate import evaluate_model, get_errors
from pipeline.config import LABELS, TRAIN_DATA_VERSION
from pipeline.tracking import (
    setup_mlflow,
    log_parameters,
    log_metrics,
    log_versions,
    log_artifacts,
    log_model
)


def run_experiments():
    setup_mlflow()

    train, val = prepare_data()

    models = {
        "baseline": create_baseline(),
        "candidate": create_candidate()
    }

    for name, model in models.items():
        with mlflow.start_run(run_name=f"{name}_{TRAIN_DATA_VERSION}"):
            model = train_model(model, train)

            metrics, matrix = evaluate_model(model, val)
            errors = get_errors(model, val)

            log_parameters(name, model, train, val)
            log_metrics(metrics)
            log_versions()
            log_artifacts(matrix, errors)

            model_uri = log_model(model, train)

            print(f"\nМодель: {name}")
            print(f"Macro-F1: {metrics['macro_f1']:.4f}")
            print(f"Accuracy: {metrics['accuracy']:.4f}")

            print("Порядок категорий:", LABELS)
            print("Матрица ошибок:")
            print(matrix)

            print("\nКоличество ошибок:", len(errors))
            print("Примеры ошибок:")
            print(errors.head(10).to_string(index=False))

            print("\nАдрес модели:", model_uri)


if __name__ == "__main__":
    run_experiments()