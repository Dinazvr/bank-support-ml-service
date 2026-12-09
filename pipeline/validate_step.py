from pathlib import Path
import json

from pipeline.config import ARTIFACTS_DIR
from pipeline.evaluate_independent import check_quality_gate

def validate_step():
    artifacts_dir = Path(__file__).resolve().parents[1] / ARTIFACTS_DIR

    with open(
        artifacts_dir / "metrics.json",
        encoding="utf-8"
    ) as file:
        metrics = json.load(file)

    best_model = max(
        metrics,
        key=lambda name: metrics[name]["macro_f1"]
    )

    best_metrics = metrics[best_model]
    passed = check_quality_gate(best_metrics)

    decision = {
        "selected_model": best_model,
        "metrics": best_metrics,
        "quality_gate": "PASS" if passed else "BLOCK"
    }

    with open(
        artifacts_dir / "decision.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(decision, file, indent=4)

    print("Выбранная модель:", best_model)
    print("Quality gate:", decision["quality_gate"])

    if not passed:
        raise ValueError("Модель не прошла quality gate")

    return decision

if __name__ == "__main__":
    validate_step()