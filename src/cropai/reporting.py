"""Metrics, saved reports and figures, and the cross-run results table."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure  # no pyplot: saving files never touches the notebook's backend
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)

from .config import RUNS

BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#191919", "#e6e6e6"
RESULTS = RUNS / "results.csv"


def metrics_from(y_true, y_pred, loss: float | None = None) -> dict:
    out = {"accuracy": accuracy_score(y_true, y_pred),
           "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
           "balanced_accuracy": balanced_accuracy_score(y_true, y_pred)}
    if loss is not None:
        out["loss"] = loss
    return out


def save_eval_outputs(run_dir: Path, split: str, classes, y, probs, loss=None):
    """Writes <split>_metrics.json, _report.txt, _confusion.csv/.png. Returns (metrics, report text)."""
    pred = probs.argmax(1)
    names = [c.split("__", 1)[1] for c in classes]
    labels = list(range(len(classes)))
    met = metrics_from(y, pred, loss)
    met["n"] = int(len(y))
    met["mean_confidence"] = float(probs.max(1).mean())
    met["per_class_f1"] = dict(zip(names, f1_score(y, pred, average=None, labels=labels,
                                                    zero_division=0).round(4).tolist()))
    (run_dir / f"{split}_metrics.json").write_text(json.dumps(met, indent=2))
    report = classification_report(y, pred, labels=labels, target_names=names, digits=4, zero_division=0)
    (run_dir / f"{split}_report.txt").write_text(report)
    cm = confusion_matrix(y, pred, labels=labels)
    pd.DataFrame(cm, index=names, columns=names).to_csv(run_dir / f"{split}_confusion.csv")

    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig = Figure(figsize=(1.0 + 0.55 * len(names), 0.8 + 0.5 * len(names)), dpi=150)
    ax = fig.subplots()
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.6 else INK)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{split}: row-normalised colour, counts shown; macro-F1 {met['macro_f1']:.3f}",
                 fontsize=8, loc="left")
    fig.savefig(run_dir / f"{split}_confusion.png", bbox_inches="tight")
    return met, report


def save_curves(run_dir: Path, hist: pd.DataFrame):
    fig = Figure(figsize=(9, 3.2), dpi=150)
    a, b = fig.subplots(1, 2)
    a.plot(hist.epoch, hist.train_loss, color=BLUE, lw=2, label="train")
    a.plot(hist.epoch, hist.val_loss, color=ORANGE, lw=2, label="val")
    a.set_title("Loss", loc="left")
    b.plot(hist.epoch, hist.train_acc, color=BLUE, lw=2, label="train accuracy")
    b.plot(hist.epoch, hist.val_macro_f1, color=ORANGE, lw=2, label="val macro-F1")
    b.set_ylim(0, 1)
    b.set_title("Accuracy / macro-F1", loc="left")
    for ax in (a, b):
        ax.set_xlabel("epoch")
        ax.grid(color=GRID)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(run_dir / "curves.png")


def append_result(row: dict):
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(RESULTS, mode="a", header=not RESULTS.exists(), index=False)


def load_results() -> pd.DataFrame:
    """All finished (non-smoke) runs, one row each."""
    return pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame()
