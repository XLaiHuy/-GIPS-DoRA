"""Abstract protocols and data structures for Stage 3 Alignment & Quality Gates."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional, Protocol, runtime_checkable


class GateStatus(str, Enum):
    PASSED = "passed"
    REJECTED = "rejected"
    QUARANTINED = "quarantined"


@dataclass
class QualityGateResult:
    """Diagnostic outcome of evaluating a quality constraint."""
    status: GateStatus
    gate_name: str
    metric_value: float
    threshold: float
    message: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == GateStatus.PASSED


@runtime_checkable
class QualityGateProtocol(Protocol):
    """Protocol for modular quality gates."""
    name: str

    def evaluate(
        self,
        source_text: str,
        counterfactual_text: str,
        intervention_type: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> QualityGateResult:
        """Evaluates whether counterfactual text complies with constraint."""
        ...


@runtime_checkable
class SimilarityScorerProtocol(Protocol):
    """Protocol for semantic embedding similarity scorers."""

    def compute_similarity(self, text_a: str, text_b: str) -> float:
        """Computes cosine similarity in range [-1.0, 1.0]."""
        ...
