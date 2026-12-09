from pathlib import Path
from pipeline.config import ARTIFACTS_DIR
from pipeline.prepare import prepare_data

def prepare_step():
    train, val = prepare_data()

    artifacts_dir = Path(__file__).resolve().parents[1] / ARTIFACTS_DIR
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train.to_csv(artifacts_dir / "train.csv", index=False)
    val.to_csv(artifacts_dir / "val.csv", index=False)

    print("Train size:", len(train))
    print("Validation size:", len(val))
    print("Данные сохранены")

if __name__ == "__main__":
    prepare_step()