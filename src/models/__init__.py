"""Stage 4: GIPS-DoRA Models, Geometry Extraction & Adapters."""

from .base import BaseAdapter, BaseDetectorModel, DetectorOutput
from .detector import GIPSDoRADetector
from .dora import GIPSDoRALinear
from .gips import GIPSSubspaceComputer, PairDiffExtractor, compute_consensus_subspace
from .heads import BiSentenceTransformer, LinearChainCRF, SentenceAttentionPooling

__all__ = [
    "GIPSDoRALinear",
    "PairDiffExtractor",
    "GIPSSubspaceComputer",
    "compute_consensus_subspace",
    "BaseDetectorModel",
    "BaseAdapter",
    "DetectorOutput",
    "SentenceAttentionPooling",
    "BiSentenceTransformer",
    "LinearChainCRF",
    "GIPSDoRADetector",
]
