from pathlib import Path
import pandas as pd
import requests

from pipeline.evaluate_independent import (
    calculate_eval_metrics,
    check_quality_gate
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
API_URL = "http://127.0.0.1:8000"

def check_api():
    df = pd.read_csv(
        PROJECT_ROOT / "eval/eval.csv",
        keep_default_na=False
    )

    version_response = requests.get(
        f"{API_URL}/version",
        timeout=10
    )

    version_response.raise_for_status()
    version = version_response.json()["model_version"]

    results = []

    for _, row in df.iterrows():
        response = requests.post(
            f"{API_URL}/predict",
            json={"text": row["text"]},
            timeout=10
        )

        body = response.json()
        predicted_label = body.get("category", "")

        if response.status_code == 200:
            assert body["model_version"] == version
            assert body["request_id"]

        results.append({
            "id": row["id"],
            "text": row["text"],
            "case_type": row["case_type"],
            "expected_label": row["expected_label"],
            "predicted_label": predicted_label,
            "expected_status": row["expected_status"],
            "actual_status": response.status_code,
            "is_correct": (
                response.status_code == row["expected_status"]
                and predicted_label == row["expected_label"]
            )
        })

    results = pd.DataFrame(results)

    results.to_csv(
        PROJECT_ROOT / "artifacts/api_eval_results.csv",
        index=False
    )

    metrics = calculate_eval_metrics(results)

    print("Model version:", version)
    print(results.to_string(index=False))

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    passed = check_quality_gate(metrics)

    print("Quality gate:", "PASS" if passed else "BLOCK")

    if not passed:
        raise ValueError("API не прошёл quality gate")

if __name__ == "__main__":
    check_api()