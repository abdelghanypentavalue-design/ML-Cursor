from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def _save_fig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def plot_missingness(df: pd.DataFrame, out_path: Path, title: str) -> None:
    missing = df.isna().mean().sort_values(ascending=False)
    missing = missing[missing > 0]
    plt.figure(figsize=(10, 4))
    if len(missing) == 0:
        plt.text(0.5, 0.5, "No missing values", ha="center", va="center")
        plt.axis("off")
    else:
        sns.barplot(x=missing.index, y=missing.values, color="#4c72b0")
        plt.xticks(rotation=60, ha="right")
        plt.ylabel("Missing rate")
        plt.ylim(0, 1)
    plt.title(title)
    _save_fig(out_path)


def plot_distributions(df: pd.DataFrame, out_dir: Path, max_cols: int = 30) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = list(df.columns)[:max_cols]
    for c in cols:
        plt.figure(figsize=(7, 4))
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            sns.histplot(s, kde=True, bins=30, color="#55a868")
        else:
            vc = s.astype("string").value_counts().head(20)
            sns.barplot(x=vc.values, y=vc.index, color="#c44e52")
            plt.xlabel("Count")
            plt.ylabel(c)
        plt.title(f"Distribution: {c}")
        _save_fig(out_dir / f"dist_{c}.png")


def plot_feature_vs_target(df: pd.DataFrame, target: str, out_dir: Path, max_cols: int = 25) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = [c for c in df.columns if c != target][:max_cols]
    y = df[target]

    for c in cols:
        plt.figure(figsize=(7, 4))
        x = df[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            sns.boxplot(x=y, y=x, color="#4c72b0")
            plt.xlabel(target)
            plt.ylabel(c)
            plt.title(f"{c} vs {target}")
        elif pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_numeric_dtype(y):
            sns.boxplot(x=y.astype("string"), y=x, color="#4c72b0")
            plt.xlabel(target)
            plt.ylabel(c)
            plt.title(f"{c} vs {target}")
        else:
            ct = pd.crosstab(x.astype("string"), y)
            ct = ct.div(ct.sum(axis=1), axis=0)
            ct = ct.sort_values(by=ct.columns[0] if len(ct.columns) else ct.columns.tolist(), ascending=False).head(20)
            ct.plot(kind="bar", stacked=True, figsize=(8, 4), colormap="viridis")
            plt.ylabel("Proportion")
            plt.title(f"{c} vs {target} (row-normalized)")
            plt.legend(title=target, bbox_to_anchor=(1.02, 1), loc="upper left")
        _save_fig(out_dir / f"vs_{target}_{c}.png")


def plot_correlation_heatmap(df: pd.DataFrame, out_path: Path, title: str) -> None:
    num = df.select_dtypes(include=["number"])
    if num.shape[1] < 2:
        plt.figure(figsize=(6, 4))
        plt.text(0.5, 0.5, "Not enough numerical columns for correlation heatmap", ha="center", va="center")
        plt.axis("off")
        plt.title(title)
        _save_fig(out_path)
        return

    corr = num.corr(numeric_only=True)
    plt.figure(figsize=(min(14, 1 + 0.6 * corr.shape[1]), min(10, 1 + 0.6 * corr.shape[0])))
    sns.heatmap(corr, annot=False, cmap="coolwarm", center=0, linewidths=0.2)
    plt.title(title)
    _save_fig(out_path)
