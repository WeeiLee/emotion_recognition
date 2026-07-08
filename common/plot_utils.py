import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

def draw_confusion_matrix(
    y_true,
    y_pred,
    cfg=None,
    labels=None,
    title=None,
    save_path=None,
    num_labels=None,
):
    if cfg is not None:
        labels = cfg.EMOTION_LABELS
        title = cfg.TITLE
        save_path = cfg.CONFUSION_MATRIX_PATH
        num_labels = cfg.NUM_LABELS

    if labels is None or title is None or save_path is None:
        raise ValueError("Provide either cfg or labels, title, and save_path.")

    if num_labels is None:
        num_labels = len(labels)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_labels)))
    cm_norm = cm.astype("float") / np.maximum(cm.sum(axis=1)[:, None], 1)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)

    ticks = np.arange(num_labels)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)

    thresh = cm_norm.max() / 2

    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            color = "white" if cm_norm[i, j] > thresh else "black"
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center", color=color)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def draw_confusion_matrix_by_language(result_df, labels, output_dir, num_labels=7):
    for lang, part in result_df.groupby("language"):
        draw_confusion_matrix(
            part["y_true"].to_numpy(),
            part["y_pred"].to_numpy(),
            labels=labels,
            title=f"Confusion Matrix ({lang})",
            save_path=output_dir / f"confusion_matrix_{lang}.png",
            num_labels=num_labels,
        )
