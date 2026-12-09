import pandas as pd
from pathlib import Path
from difflib import SequenceMatcher

PROJECT_ROOT = Path(__file__).resolve().parents[1]

train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
eval_df = pd.read_csv(PROJECT_ROOT / "eval" / "eval.csv", keep_default_na=False)
valid_eval = eval_df[eval_df["case_type"] != "invalid"]

def normalize_text(text):
    text = text.lower()
    text = " ".join(text.split())
    return text

train_texts = set(train["text"].apply(normalize_text))
eval_texts = set(valid_eval["text"].apply(normalize_text))
overlap = train_texts.intersection(eval_texts)

print("Обучающих обращений:", len(train))
print("Корректных проверочных обращений:", len(valid_eval))
print("Совпадений между train и eval:", len(overlap))

if overlap:
    print("Обнаружены совпадения:")
    for text in sorted(overlap):
        print(text)
else:
    print("Точные совпадения не обнаружены.")

SIMILARITY_THRESHOLD = 0.8

similar_pairs = []

for eval_text in sorted(eval_texts):
    for train_text in sorted(train_texts):
        similarity = SequenceMatcher(None, eval_text, train_text).ratio()

        if similarity >= SIMILARITY_THRESHOLD:
            similar_pairs.append((eval_text, train_text, similarity))

print("\nКоличество похожих пар:", len(similar_pairs))

for eval_text, train_text, similarity in similar_pairs[:10]:
    print(f"\nEval: {eval_text}")
    print(f"Train: {train_text}")
    print(f"Сходство: {similarity:.2f}")