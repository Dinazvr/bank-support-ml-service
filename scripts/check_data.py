import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "train.csv"

df = pd.read_csv(DATA_PATH)

print("Размер датасета:")
print(df.shape)

print("\nПервые 5 строк:")
print(df.head())

print("\nКоличество обращений по категориям:")
print(df["label"].value_counts())

print("\nПропуски:")
print(df.isna().sum())

print("\nДубликаты текстов:")
print(df["text"].duplicated().sum())

print("\nДубликаты идентификаторов:")
print(df["id"].duplicated().sum())

print("\nПустые тексты:")
print(df["text"].fillna("").str.strip().eq("").sum())

print("\nУникальные категории:")
print(sorted(df["label"].unique()))

print("\nКоличество уникальных групп:")
print(df["group_id"].nunique())

print("\nКоличество обращений в каждой группе:")
print(df["group_id"].value_counts().value_counts())