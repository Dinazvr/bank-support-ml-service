import mlflow
import mlflow.sklearn

from pipeline.config import EVAL_DATA_VERSION
from pipeline.tracking import setup_mlflow, get_sha256
from pipeline.evaluate_independent import (
    EVAL_PATH,
    evaluate_independent,
    calculate_eval_metrics,
    check_quality_gate
)

def run_independent_eval():
    setup_mlflow()

    runs = mlflow.search_runs(
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"]
    )

    for version in ["train_v1", "train_v2"]:
        for name in ["baseline", "candidate"]:

            model_runs = runs[
                (runs["params.model_name"] == name)
                & (runs["tags.train_data_version"] == version)
            ]

            run_id = model_runs.iloc[0]["run_id"]
            model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
            results = evaluate_independent(model)
            metrics = calculate_eval_metrics(results)
            passed = check_quality_gate(metrics)

            with mlflow.start_run(run_id=run_id):
                mlflow.log_metrics({
                    f"{EVAL_DATA_VERSION}_{key}": value
                    for key, value in metrics.items()
                })

                mlflow.set_tag(f"quality_gate_{EVAL_DATA_VERSION}", "PASS" if passed else "BLOCK")
                mlflow.set_tag(f"{EVAL_DATA_VERSION}_sha256", get_sha256(EVAL_PATH))
                mlflow.log_text(results.to_csv(index=False), f"{EVAL_DATA_VERSION}_results.csv")

            print(f"\nМодель: {name}, данные: {version}")
            print("Run ID:", run_id)

            for metric, value in metrics.items():
                print(f"{metric}: {value:.4f}")

            print("Quality gate:", "PASS" if passed else "BLOCK")

            print("\nРезультаты проверки:")
            print(results.to_string(index=False))

if __name__ == "__main__":
    run_independent_eval()