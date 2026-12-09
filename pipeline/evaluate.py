from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from pipeline.config import LABELS

def evaluate_model(model, val):
    X_val = val["text"]
    y_val = val["label"]

    y_pred = model.predict(X_val)

    metrics = {
        "macro_f1": f1_score(
            y_val, y_pred,
            labels=LABELS,
            average="macro",
            zero_division=0
        ),
        "accuracy": accuracy_score(y_val, y_pred)
    }

    matrix = confusion_matrix(y_val, y_pred, labels=LABELS)

    return metrics, matrix

def get_errors(model, val):
    results = val.copy()
    results["predicted_label"] = model.predict(val["text"])
    errors = results[results["label"] != results["predicted_label"]]

    return errors[["id", "text", "label", "predicted_label"]]