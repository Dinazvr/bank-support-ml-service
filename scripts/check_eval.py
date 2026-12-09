import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_PATH = PROJECT_ROOT / "eval" / "eval.csv"

df = pd.read_csv(EVAL_PATH, keep_default_na=False)

print("Размер eval-набора:")
print(df.shape)

print("\nКоличество случаев по типам:")
print(df["case_type"].value_counts())

valid = df[df["case_type"] != "invalid"]
invalid = df[df["case_type"] == "invalid"]

print("\nРаспределение корректных обращений по категориям:")
print(valid["expected_label"].value_counts())

print("\nДубликаты идентификаторов:")
print(df["id"].duplicated().sum())

print("\nДубликаты текстов:")
print(df["text"].duplicated().sum())

print("\nСтатусы корректных обращений:")
print(valid["expected_status"].value_counts())

print("\nСтатусы невалидных обращений:")
print(invalid["expected_status"].value_counts())