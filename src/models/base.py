"""Base abstract classes and data transfer objects for Stage 4 models."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class DetectorOutput:
    """Output structure returned by GIPS-DoRA sequence detectors."""
    loss: Optional[torch.Tensor]
    emissions: torch.Tensor                        # [Batch, Num_sentences, Num_tags]
    predictions: List[List[int]]                   # Sequence of predicted tags (0:H, 1:P, 2:G)
    sentence_embeddings: Optional[torch.Tensor] = None  # [Batch, Num_sentences, Hidden_dim]
    ai_ratio_g: List[float] = field(default_factory=list)
    ai_ratio_assisted: List[float] = field(default_factory=list)


class BaseAdapter(nn.Module, ABC):
    """Abstract base class for parameter-efficient adapter layers."""
    pass


class BaseDetectorModel(nn.Module, ABC):
    """Abstract base class for Vietnamese AI-text sequence labeling models."""

    @abstractmethod
    def forward(
        self,
        token_embeddings: torch.Tensor,
        sentence_spans: List[List[Tuple[int, int]]],
        labels: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> DetectorOutput:
        """Forward pass over encoded token embeddings, sentence spans, and optional labels."""
        ...

    @abstractmethod
    def predict_passage(self, sentences: List[str]) -> Dict[str, Any]:
        """Inference method predicting provenance tags for a list of sentences."""
        ...
