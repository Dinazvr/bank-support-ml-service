from pathlib import Path
import pandas as pd
import joblib

from pipeline.config import ARTIFACTS_DIR
from pipeline.train import (
    create_baseline,
    create_candidate,
    train_model
)

def train_step():
    artifacts_dir = Path(__file__).resolve().parents[1] / ARTIFACTS_DIR

    train = pd.read_csv(artifacts_dir / "train.csv")

    models = {
        "baseline": create_baseline(),
        "candidate": create_candidate()
    }

    for name, model in models.items():
        model = train_model(model, train)

        joblib.dump(
            model,
            artifacts_dir / f"{name}.joblib"
        )

        print(f"Модель {name} обучена и сохранена")

if __name__ == "__main__":
    train_step()