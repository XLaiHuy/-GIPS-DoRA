"""Stage 3: Alignment, Semantic Filtering & Quality Gates."""

from .composite_filter import CompositeFilterPipeline
from .protocols import (
    GateStatus,
    QualityGateProtocol,
    QualityGateResult,
    SimilarityScorerProtocol,
)
from .quality_gates import (
    FormatIntegrityGate,
    LengthRatioFilter,
    LengthRatioGate,
    SemanticFidelityGate,
    SemanticSimilarityFilter,
    SplitIsolationGate,
)
from .sentence_aligner import SentenceAligner
from .similarity import CharNGramSimilarityScorer

__all__ = [
    "LengthRatioFilter",
    "LengthRatioGate",
    "SemanticSimilarityFilter",
    "SemanticFidelityGate",
    "FormatIntegrityGate",
    "SplitIsolationGate",
    "SentenceAligner",
    "CompositeFilterPipeline",
    "GateStatus",
    "QualityGateResult",
    "QualityGateProtocol",
    "SimilarityScorerProtocol",
    "CharNGramSimilarityScorer",
]
