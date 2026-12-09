from pathlib import Path
from pipeline.config import ARTIFACTS_DIR

def clean_artifacts():
    artifacts_dir = Path(__file__).resolve().parents[1] / ARTIFACTS_DIR

    files = [
        "train.csv",
        "val.csv",
        "baseline.joblib",
        "candidate.joblib",
        "baseline_eval.csv",
        "candidate_eval.csv",
        "metrics.json",
        "decision.json"
    ]

    for name in files:
        path = artifacts_dir / name
        path.unlink(missing_ok=True)

    print("Промежуточные артефакты удалены")

if __name__ == "__main__":
    clean_artifacts()