"""Composite filter pipeline evaluating chained quality gates."""

from typing import Any, Dict, List, Optional

from .protocols import GateStatus, QualityGateProtocol, QualityGateResult
from .quality_gates import (
    FormatIntegrityGate,
    LengthRatioGate,
    SemanticFidelityGate,
    SplitIsolationGate,
)


class CompositeFilterPipeline:
    """Executes a chain of quality gates on counterfactual candidates."""

    def __init__(self, gates: Optional[List[QualityGateProtocol]] = None):
        self.gates = gates or [
            FormatIntegrityGate(),
            SplitIsolationGate(),
            LengthRatioGate(),
            SemanticFidelityGate(),
        ]

    def evaluate_all(
        self,
        source_text: str,
        counterfactual_text: str,
        intervention_type: str = "p_medium",
        context: Optional[Dict[str, Any]] = None,
    ) -> List[QualityGateResult]:
        """Runs candidate through all configured gates and collects results."""
        results: List[QualityGateResult] = []
        for gate in self.gates:
            res = gate.evaluate(
                source_text=source_text,
                counterfactual_text=counterfactual_text,
                intervention_type=intervention_type,
                context=context,
            )
            results.append(res)
            # If rejected immediately, stop pipeline
            if res.status == GateStatus.REJECTED:
                break
        return results

    def is_acceptable(
        self,
        source_text: str,
        counterfactual_text: str,
        intervention_type: str = "p_medium",
        context: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Returns True only if all gates pass with GateStatus.PASSED."""
        results = self.evaluate_all(source_text, counterfactual_text, intervention_type, context)
        return all(r.passed for r in results)
