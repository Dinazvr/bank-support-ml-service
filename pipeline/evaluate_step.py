from pathlib import Path
import json
import pandas as pd
import joblib

from pipeline.config import ARTIFACTS_DIR
from pipeline.evaluate import evaluate_model
from pipeline.evaluate_independent import evaluate_independent, calculate_eval_metrics

def evaluate_step():
    artifacts_dir = Path(__file__).resolve().parents[1] / ARTIFACTS_DIR
    val = pd.read_csv(artifacts_dir / "val.csv")
    all_metrics = {}

    for name in ["baseline", "candidate"]:
        model = joblib.load(artifacts_dir / f"{name}.joblib")
        val_metrics, matrix = evaluate_model(model, val)
        results = evaluate_independent(model)
        eval_metrics = calculate_eval_metrics(results)

        all_metrics[name] = {
            **val_metrics,
            **eval_metrics
        }

        results.to_csv(artifacts_dir / f"{name}_eval.csv", index=False)

        print(f"\nМодель: {name}")

        for metric, value in all_metrics[name].items():
            print(f"{metric}: {value:.4f}")

    with open(
        artifacts_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(all_metrics, file, indent=4)

if __name__ == "__main__":
    evaluate_step()