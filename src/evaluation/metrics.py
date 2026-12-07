"""Classification and discrimination metrics: Macro-F1, Per-class F1, AUROC, AUPRC."""

from typing import Dict, List, Optional

import numpy as np

try:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        roc_auc_score,
    )
except ImportError:
    def accuracy_score(y_true, y_pred) -> float:
        yt = np.asarray(y_true)
        yp = np.asarray(y_pred)
        return float(np.mean(yt == yp)) if yt.size else 0.0

    def f1_score(y_true, y_pred, *, labels=None, average: str = "macro", zero_division: float = 0.0) -> float:
        yt = np.asarray(y_true)
        yp = np.asarray(y_pred)
        if yt.size == 0:
            return float(zero_division)
        target_labels = list(labels) if labels is not None else sorted(set(yt.tolist()) | set(yp.tolist()))
        if not target_labels:
            return float(zero_division)
        if average == "micro":
            tp = int(sum(int(np.sum((yt == c) & (yp == c))) for c in target_labels))
            fp = int(sum(int(np.sum((yt != c) & (yp == c))) for c in target_labels))
            fn = int(sum(int(np.sum((yt == c) & (yp != c))) for c in target_labels))
            denom = 2 * tp + fp + fn
            return float((2 * tp) / denom) if denom > 0 else float(zero_division)
        f1s = []
        for c in target_labels:
            tp = int(np.sum((yt == c) & (yp == c)))
            fp = int(np.sum((yt != c) & (yp == c)))
            fn = int(np.sum((yt == c) & (yp != c)))
            denom = 2 * tp + fp + fn
            f1s.append((2 * tp) / denom if denom > 0 else float(zero_division))
        return float(np.mean(f1s))

    def roc_auc_score(y_true, y_score) -> float:
        yt = np.asarray(y_true, dtype=np.int64)
        ys = np.asarray(y_score, dtype=np.float64)
        n_pos = int(np.sum(yt == 1))
        n_neg = int(np.sum(yt == 0))
        if n_pos == 0 or n_neg == 0:
            return 0.5
        order = np.argsort(ys, kind="mergesort")
        ys_sorted = ys[order]
        ranks = np.empty_like(ys_sorted, dtype=np.float64)
        n = ys_sorted.size
        i = 0
        while i < n:
            j = i + 1
            while j < n and ys_sorted[j] == ys_sorted[i]:
                j += 1
            avg_rank = 0.5 * ((i + 1) + j)
            ranks[i:j] = avg_rank
            i = j
        orig_ranks = np.empty_like(ranks)
        orig_ranks[order] = ranks
        pos_ranks = float(np.sum(orig_ranks[yt == 1]))
        return float((pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    def average_precision_score(y_true, y_score) -> float:
        yt = np.asarray(y_true, dtype=np.int64)
        ys = np.asarray(y_score, dtype=np.float64)
        n_pos = int(np.sum(yt == 1))
        if n_pos == 0:
            return 0.0
        order = np.argsort(-ys, kind="mergesort")
        ys_desc = ys[order]
        yt_desc = yt[order]
        ap = 0.0
        prev_recall = 0.0
        cum_tp = 0
        cum_tot = 0
        n = ys_desc.size
        i = 0
        while i < n:
            j = i + 1
            while j < n and ys_desc[j] == ys_desc[i]:
                j += 1
            cum_tp += int(np.sum(yt_desc[i:j] == 1))
            cum_tot += (j - i)
            recall = cum_tp / n_pos
            precision = cum_tp / cum_tot
            ap += (recall - prev_recall) * precision
            prev_recall = recall
            i = j
        return float(ap)

from .protocols import EvaluationSample, MetricProtocol


class MulticlassClassificationMetrics(MetricProtocol):
    """Computes Accuracy, Precision, Recall, and F1 for 3-class H/P/G sequence tagging."""

    def __init__(self):
        self.y_true: List[int] = []
        self.y_pred: List[int] = []

    def reset(self) -> None:
        self.y_true.clear()
        self.y_pred.clear()

    def update(self, samples: List[EvaluationSample]) -> None:
        for s in samples:
            self.y_true.extend(s.true_labels)
            self.y_pred.extend(s.predicted_labels)

    def compute(self) -> Dict[str, float]:
        if not self.y_true:
            return {"accuracy": 0.0, "macro_f1": 0.0, "f1_H": 0.0, "f1_P": 0.0, "f1_G": 0.0}

        return {
            "accuracy": float(accuracy_score(self.y_true, self.y_pred)),
            "macro_f1": float(f1_score(self.y_true, self.y_pred, average="macro", zero_division=0)),
            "f1_H": float(f1_score(self.y_true, self.y_pred, labels=[0], average="micro", zero_division=0)),
            "f1_P": float(f1_score(self.y_true, self.y_pred, labels=[1], average="micro", zero_division=0)),
            "f1_G": float(f1_score(self.y_true, self.y_pred, labels=[2], average="micro", zero_division=0)),
        }


class BinaryAUROCMetric(MetricProtocol):
    """Computes binary discrimination capability for AI text detection (H=0 vs P+G=1)."""

    def __init__(self):
        self.binary_true: List[int] = []
        self.ai_scores: List[float] = []

    def reset(self) -> None:
        self.binary_true.clear()
        self.ai_scores.clear()

    def update(self, samples: List[EvaluationSample]) -> None:
        for s in samples:
            for y_t, probs in zip(s.true_labels, s.probabilities):
                self.binary_true.append(0 if y_t == 0 else 1)
                # Score is sum of P(P) and P(G)
                score = float(probs[1] + probs[2]) if len(probs) >= 3 else float(probs[-1])
                self.ai_scores.append(score)

    def compute(self) -> Dict[str, float]:
        if len(set(self.binary_true)) < 2:
            return {"auroc": 0.5, "auprc": 0.5}

        return {
            "auroc": float(roc_auc_score(self.binary_true, self.ai_scores)),
            "auprc": float(average_precision_score(self.binary_true, self.ai_scores)),
        }


def evaluate_detection_metrics(
    y_true: List[int],
    y_pred: List[int],
    y_scores: Optional[List[float]] = None,
) -> Dict[str, float]:
    """Convenience function evaluating classification and discrimination metrics.

    Args:
        y_true: Ground truth labels (0: H, 1: P, 2: G or binary 0: Human, 1: AI).
        y_pred: Predicted labels.
        y_scores: Optional continuous confidence scores for AI class.

    Returns:
        Dict with 'macro_f1', 'accuracy', and optionally 'auroc', 'auprc'.
    """
    results: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }

    if y_scores is not None and len(set(y_true)) >= 2:
        # Binary target for AUROC: 0 if y == 0 else 1
        bin_true = [0 if y == 0 else 1 for y in y_true]
        if len(set(bin_true)) >= 2:
            results["auroc"] = float(roc_auc_score(bin_true, y_scores))
            results["auprc"] = float(average_precision_score(bin_true, y_scores))
        else:
            results["auroc"] = 0.5
            results["auprc"] = 0.5

    return results
