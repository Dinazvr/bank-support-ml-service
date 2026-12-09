from sklearn.metrics import f1_score, accuracy_score
from pipeline.config import LABELS, MIN_MACRO_F1
from pathlib import Path
from app.validation import is_valid_text
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_PATH = PROJECT_ROOT / "eval" / "eval.csv"

def evaluate_independent(model):
    df = pd.read_csv(EVAL_PATH, keep_default_na=False)

    results = []

    for _, row in df.iterrows():
        text = row["text"]

        if is_valid_text(text):
            predicted_label = model.predict([text])[0]
            actual_status = 200
        else:
            predicted_label = ""
            actual_status = 422

        results.append({
            "id": row["id"],
            "text": text,
            "case_type": row["case_type"],
            "expected_label": row["expected_label"],
            "predicted_label": predicted_label,
            "expected_status": row["expected_status"],
            "actual_status": actual_status,
            "is_correct": (
                predicted_label == row["expected_label"]
                and actual_status == row["expected_status"]
            )
        })

    return pd.DataFrame(results)

def calculate_eval_metrics(results):
    valid = results[results["expected_status"] == 200]
    invalid = results[results["expected_status"] == 422]

    metrics = {
        "eval_macro_f1": f1_score(
            valid["expected_label"],
            valid["predicted_label"],
            labels=LABELS,
            average="macro",
            zero_division=0
        ),
        "eval_accuracy": accuracy_score(
            valid["expected_label"],
            valid["predicted_label"]
        ),
        "invalid_rejection_rate": float(
            invalid["is_correct"].mean()
        )
    }

    return metrics

def check_quality_gate(metrics):
    passed = (
        metrics["eval_macro_f1"] >= MIN_MACRO_F1
        and metrics["invalid_rejection_rate"] == 1.0
    )

    return passed