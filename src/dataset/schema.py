"""Schema definitions and data transfer objects for dataset splitting and verification."""

from dataclasses import dataclass, field
from typing import Any, Dict, Set


@dataclass(frozen=True)
class SplitConfig:
    """Configuration parameters for document-level partitioning."""
    train_ratio: float = 0.80
    dev_ratio: float = 0.10
    test_ratio: float = 0.10
    seed: int = 42
    target_docs_train: int = 341
    target_docs_dev: int = 43
    target_docs_test: int = 43

    def __post_init__(self):
        total_ratio = self.train_ratio + self.dev_ratio + self.test_ratio
        if abs(total_ratio - 1.0) >= 1e-5:
            raise ValueError("Split ratios must sum to 1.0")


@dataclass
class SplitAssignment:
    """Document ID sets assigned to each partition."""
    train_doc_ids: Set[str] = field(default_factory=set)
    dev_doc_ids: Set[str] = field(default_factory=set)
    test_doc_ids: Set[str] = field(default_factory=set)
    empty_doc_ids: Set[str] = field(default_factory=set)

    @property
    def total_docs(self) -> int:
        return len(self.train_doc_ids) + len(self.dev_doc_ids) + len(self.test_doc_ids)


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of zero-leakage mathematical and empirical verification."""
    is_zero_leakage: bool
    train_dev_doc_overlap: int
    train_test_doc_overlap: int
    dev_test_doc_overlap: int
    train_dev_chunk_overlap: int
    train_test_chunk_overlap: int
    dev_test_chunk_overlap: int
    total_chunks_expected: int
    total_chunks_observed: int
    details: Dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.is_zero_leakage

    @property
    def train_dev_overlap(self) -> int:
        return self.train_dev_doc_overlap

    @property
    def train_test_overlap(self) -> int:
        return self.train_test_doc_overlap

    @property
    def dev_test_overlap(self) -> int:
        return self.dev_test_doc_overlap
