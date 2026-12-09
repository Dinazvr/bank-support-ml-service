import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from pipeline.config import SEED, TEST_SIZE

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "train.csv"

def prepare_data():
    df = pd.read_csv(DATA_PATH)

    groups = df[["group_id", "label"]].drop_duplicates()

    train_groups, val_groups = train_test_split(
        groups,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=groups["label"]
    )

    train = df[df["group_id"].isin(train_groups["group_id"])]
    val = df[df["group_id"].isin(val_groups["group_id"])]

    return train, val

if __name__ == "__main__":
    train, val = prepare_data()

    print("Размер train:", train.shape)
    print("Размер validation:", val.shape)

    print("\nРаспределение классов в train:")
    print(train["label"].value_counts())

    print("\nРаспределение классов в validation:")
    print(val["label"].value_counts())

    overlap = set(train["group_id"]) & set(val["group_id"])

    print("\nПересечение групп:", len(overlap))