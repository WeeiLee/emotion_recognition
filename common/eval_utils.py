import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, classification_report

def compute_basic_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def compute_metrics(eval_pred):
    logits = eval_pred.predictions
    labels = eval_pred.label_ids
    preds = np.argmax(logits, axis=1)
    return compute_basic_metrics(labels, preds)


def compute_per_language_metrics(result_df, num_labels=7):
    rows = []

    for lang, part in result_df.groupby("language"):
        y_true = part["y_true"].to_numpy()
        y_pred = part["y_pred"].to_numpy()

        rows.append({
            "language": lang,
            "samples": len(part),
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(
                y_true,
                y_pred,
                labels=list(range(num_labels)),
                average="macro",
                zero_division=0,
            )
        })

    return pd.DataFrame(rows)


def save_test_predictions(df, y_true, y_pred, output_dir, filename="test_predictions.csv"):
    result_df = df.copy()
    result_df["y_true"] = y_true
    result_df["y_pred"] = y_pred
    result_df["correct"] = result_df["y_true"] == result_df["y_pred"]

    path = Path(output_dir) / filename
    result_df.to_csv(path, index=False, encoding="utf-8-sig")

    return result_df

def print_report(y_true, y_pred):
    print(classification_report(y_true, y_pred, digits=4))

def get_detailed_result(pred):
    y_true = pred.label_ids
    y_pred = np.argmax(pred.predictions, axis=1)
    return y_true, y_pred