"""Protocols and data structures for Stage 5 Evaluation."""

from dataclasses import dataclass
from typing import Dict, List, Protocol, runtime_checkable


@dataclass
class EvaluationSample:
    """Standardized evaluation unit containing sequence predictions and metadata."""
    sample_id: str
    document_id: str
    split: str
    topic: str
    generator_family: str
    intervention_type: str
    sentence_texts: List[str]
    sentence_lengths: List[int]
    true_labels: List[int]              # 0: H, 1: P, 2: G
    predicted_labels: List[int]         # 0: H, 1: P, 2: G
    probabilities: List[List[float]]    # [N_sent, 3] probabilities for H, P, G


@runtime_checkable
class MetricProtocol(Protocol):
    """Protocol for accumulative evaluation metrics."""

    def reset(self) -> None:
        """Resets metric accumulators."""
        ...

    def update(self, samples: List[EvaluationSample]) -> None:
        """Accumulates evaluation samples."""
        ...

    def compute(self) -> Dict[str, float]:
        """Calculates and returns final metrics dictionary."""
        ...
