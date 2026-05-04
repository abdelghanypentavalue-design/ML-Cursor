from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def save_confusion_matrix(y_true, y_pred, out_path: Path, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, values_format="d", cmap="Blues", colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_model_comparison_bar(results_df, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = results_df.copy()
    df = df.sort_values("test_f1", ascending=True)
    plt.figure(figsize=(10, max(4, 0.6 * len(df))))
    sns.barplot(x=df["test_f1"], y=df["model_name"], color="#4c72b0")
    plt.xlabel("Test F1-score")
    plt.ylabel("Model")
    plt.title("Model comparison (higher is better)")
    plt.xlim(0, min(1.0, max(0.6, float(np.nanmax(df["test_f1"])) + 0.05)))
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
