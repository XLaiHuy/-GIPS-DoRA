"""Stage 5: Evaluation Protocols, Metrics & Slice Benchmarking."""

from .boundary import (
    BoundarySegmentationMetric,
    evaluate_boundary_segmentation,
    extract_boundaries,
    score_boundary_sequences,
)
from .metrics import (
    BinaryAUROCMetric,
    MulticlassClassificationMetrics,
    evaluate_detection_metrics,
)
from .protocols import EvaluationSample, MetricProtocol
from .reporter import EvaluationReporter
from .slice_analysis import SliceAnalysisEngine, evaluate_slice_performance

__all__ = [
    "evaluate_detection_metrics",
    "evaluate_boundary_segmentation",
    "evaluate_slice_performance",
    "EvaluationSample",
    "MetricProtocol",
    "MulticlassClassificationMetrics",
    "BinaryAUROCMetric",
    "BoundarySegmentationMetric",
    "SliceAnalysisEngine",
    "EvaluationReporter",
    "extract_boundaries",
    "score_boundary_sequences",
]
