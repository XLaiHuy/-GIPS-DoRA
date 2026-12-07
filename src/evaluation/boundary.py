"""Boundary segmentation evaluation metrics for sequence provenance transitions."""

from typing import Dict, List, Set

from .protocols import EvaluationSample, MetricProtocol


def extract_boundaries(seq: List[int]) -> Set[int]:
    """Finds transition boundary indices where label changes between sentence i and i+1."""
    boundaries = set()
    for i in range(len(seq) - 1):
        if seq[i] != seq[i + 1]:
            boundaries.add(i)
    return boundaries


def score_boundary_sequences(
    y_true_seqs: List[List[int]],
    y_pred_seqs: List[List[int]],
    slack_window: int = 1,
) -> Dict[str, float]:
    """Computes exact and slack F1 scores for transition boundaries across sequence pairs."""
    exact_tp = 0
    slack_tp = 0
    total_pred = 0
    total_true = 0

    for true_seq, pred_seq in zip(y_true_seqs, y_pred_seqs):
        true_bounds = extract_boundaries(true_seq)
        pred_bounds = extract_boundaries(pred_seq)

        total_true += len(true_bounds)
        total_pred += len(pred_bounds)

        # Exact match
        exact_tp += len(true_bounds.intersection(pred_bounds))

        # Slack match (+/- slack_window) using optimal 1-to-1 two-pointer matching
        sorted_true = sorted(true_bounds)
        sorted_pred = sorted(pred_bounds)
        ti = pi = 0
        while ti < len(sorted_true) and pi < len(sorted_pred):
            if abs(sorted_pred[pi] - sorted_true[ti]) <= slack_window:
                slack_tp += 1
                ti += 1
                pi += 1
            elif sorted_pred[pi] < sorted_true[ti]:
                pi += 1
            else:
                ti += 1

    # Exact F1
    exact_p = exact_tp / max(1, total_pred) if total_pred > 0 else (1.0 if total_true == 0 else 0.0)
    exact_r = exact_tp / max(1, total_true) if total_true > 0 else (1.0 if total_pred == 0 else 0.0)
    exact_f1 = (2 * exact_p * exact_r / (exact_p + exact_r)) if (exact_p + exact_r) > 0 else 0.0

    # Slack F1
    slack_p = slack_tp / max(1, total_pred) if total_pred > 0 else (1.0 if total_true == 0 else 0.0)
    slack_r = slack_tp / max(1, total_true) if total_true > 0 else (1.0 if total_pred == 0 else 0.0)
    slack_f1 = (2 * slack_p * slack_r / (slack_p + slack_r)) if (slack_p + slack_r) > 0 else 0.0

    return {
        "exact_boundary_f1": float(exact_f1),
        "exact_boundary_precision": float(exact_p),
        "exact_boundary_recall": float(exact_r),
        "slack_boundary_f1": float(slack_f1),
        "slack_boundary_precision": float(slack_p),
        "slack_boundary_recall": float(slack_r),
    }


class BoundarySegmentationMetric(MetricProtocol):
    """Accumulative boundary segmentation evaluation."""

    def __init__(self, slack_window: int = 1):
        self.slack_window = slack_window
        self.y_true_seqs: List[List[int]] = []
        self.y_pred_seqs: List[List[int]] = []

    def reset(self) -> None:
        self.y_true_seqs.clear()
        self.y_pred_seqs.clear()

    def update(self, samples: List[EvaluationSample]) -> None:
        for s in samples:
            self.y_true_seqs.append(s.true_labels)
            self.y_pred_seqs.append(s.predicted_labels)

    def compute(self) -> Dict[str, float]:
        return score_boundary_sequences(self.y_true_seqs, self.y_pred_seqs, self.slack_window)


def evaluate_boundary_segmentation(
    y_true_seqs: List[List[int]],
    y_pred_seqs: List[List[int]],
    slack_window: int = 1,
) -> Dict[str, float]:
    """Convenience function evaluating boundary segmentation exact and slack F1."""
    return score_boundary_sequences(y_true_seqs, y_pred_seqs, slack_window=slack_window)
