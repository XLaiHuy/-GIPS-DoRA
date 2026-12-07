"""Stratified sliced generalization analysis across metadata attributes."""

from collections import defaultdict
from typing import Dict, List

from .metrics import MulticlassClassificationMetrics
from .protocols import EvaluationSample


class SliceAnalysisEngine:
    """Evaluates detector metrics segmented across metadata slices (e.g. generator, topic)."""

    def __init__(self):
        pass

    def run_sliced_benchmark(
        self,
        samples: List[EvaluationSample],
        slice_key: str = "generator_family",
    ) -> Dict[str, Dict[str, float]]:
        """Groups samples by getattr(s, slice_key) and computes classification metrics per slice."""
        grouped: Dict[str, List[EvaluationSample]] = defaultdict(list)

        for s in samples:
            key_val = getattr(s, slice_key, "unknown")
            grouped[str(key_val)].append(s)

        results: Dict[str, Dict[str, float]] = {}
        for val, slice_samples in grouped.items():
            metric = MulticlassClassificationMetrics()
            metric.update(slice_samples)
            results[val] = metric.compute()

        return results


def evaluate_slice_performance(
    samples: List[EvaluationSample],
    slice_key: str = "generator_family",
) -> Dict[str, Dict[str, float]]:
    """Convenience function evaluating metrics across metadata slices."""
    engine = SliceAnalysisEngine()
    return engine.run_sliced_benchmark(samples, slice_key=slice_key)
