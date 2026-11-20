"""Evaluation metrics computation for multiclass and one-vs-all models.

Adheres to:
- AGENTS.md Rule H13 (Report per-class precision, recall, F1, and confusion matrix).
- AGENTS.md Rule H14 (Tables generated from saved artifacts).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (  # type: ignore[import-untyped]
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


@dataclass
class ClassificationMetrics:
    """Detailed multi-class or binary classification metrics."""

    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    per_class_metrics: dict[str, dict[str, float]]
    confusion_matrix: list[list[int]]
    class_names: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, filepath: Path | str) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    def to_markdown_table(self) -> str:
        summary_line = (
            f"**Overall Accuracy:** {self.accuracy:.4f} | "
            f"**Macro F1:** {self.macro_f1:.4f} | "
            f"**Weighted F1:** {self.weighted_f1:.4f}\n"
        )
        lines = [
            summary_line,
            "| Class | Precision | Recall | F1-Score | Support |",
            "|---|---|---|---|---|",
        ]
        for name in self.class_names:
            cls_stat = self.per_class_metrics.get(name, {})
            p = cls_stat.get("precision", 0.0)
            r = cls_stat.get("recall", 0.0)
            f1 = cls_stat.get("f1-score", 0.0)
            support = int(cls_stat.get("support", 0))
            lines.append(f"| {name} | {p:.4f} | {r:.4f} | {f1:.4f} | {support} |")
        return "\n".join(lines)


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> ClassificationMetrics:
    """Compute comprehensive classification metrics matching Rule H13."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_list: list[list[int]] = [[int(val) for val in row] for row in cm]

    report_dict: dict[str, Any] = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    per_class: dict[str, dict[str, float]] = {}
    for name in class_names:
        if name in report_dict:
            per_class[name] = {
                "precision": float(report_dict[name]["precision"]),
                "recall": float(report_dict[name]["recall"]),
                "f1-score": float(report_dict[name]["f1-score"]),
                "support": float(report_dict[name]["support"]),
            }

    return ClassificationMetrics(
        accuracy=acc,
        macro_precision=macro_p,
        macro_recall=macro_r,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        per_class_metrics=per_class,
        confusion_matrix=cm_list,
        class_names=class_names,
    )
