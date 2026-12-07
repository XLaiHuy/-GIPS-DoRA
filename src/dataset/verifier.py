import gzip
import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Union

from .schema import SplitAssignment, VerificationResult


class ZeroLeakageVerifier:
    """Provides independent mathematical and forensic validation of split isolation."""

    @staticmethod
    def verify_split_assignment(assignment: SplitAssignment) -> bool:
        """Verifies pairwise disjointness of document ID partitions."""
        train_dev = assignment.train_doc_ids.intersection(assignment.dev_doc_ids)
        train_test = assignment.train_doc_ids.intersection(assignment.test_doc_ids)
        dev_test = assignment.dev_doc_ids.intersection(assignment.test_doc_ids)

        if train_dev or train_test or dev_test:
            return False
        return True

    @staticmethod
    def verify_chunk_streams(
        train_chunks: List[Dict],
        dev_chunks: List[Dict],
        test_chunks: List[Dict],
        expected_total_chunks: Optional[int] = 28635,
    ) -> VerificationResult:
        """Exhaustively checks document and chunk intersections across splits."""
        train_doc_ids: Set[str] = {c["document_id"] for c in train_chunks}
        dev_doc_ids: Set[str] = {c["document_id"] for c in dev_chunks}
        test_doc_ids: Set[str] = {c["document_id"] for c in test_chunks}

        train_chunk_ids: Set[str] = {c.get("chunk_id") or c.get("passage_id", "") for c in train_chunks}
        dev_chunk_ids: Set[str] = {c.get("chunk_id") or c.get("passage_id", "") for c in dev_chunks}
        test_chunk_ids: Set[str] = {c.get("chunk_id") or c.get("passage_id", "") for c in test_chunks}

        train_dev_doc = len(train_doc_ids.intersection(dev_doc_ids))
        train_test_doc = len(train_doc_ids.intersection(test_doc_ids))
        dev_test_doc = len(dev_doc_ids.intersection(test_doc_ids))

        train_dev_chunk = len(train_chunk_ids.intersection(dev_chunk_ids))
        train_test_chunk = len(train_chunk_ids.intersection(test_chunk_ids))
        dev_test_chunk = len(dev_chunk_ids.intersection(test_chunk_ids))

        total_observed = len(train_chunks) + len(dev_chunks) + len(test_chunks)

        count_matches = True
        if expected_total_chunks is not None:
            count_matches = (total_observed == expected_total_chunks)
        elif total_observed == 0:
            count_matches = False

        is_zero_leakage = (
            total_observed > 0
            and train_dev_doc == 0
            and train_test_doc == 0
            and dev_test_doc == 0
            and train_dev_chunk == 0
            and train_test_chunk == 0
            and dev_test_chunk == 0
            and count_matches
        )

        return VerificationResult(
            is_zero_leakage=is_zero_leakage,
            train_dev_doc_overlap=train_dev_doc,
            train_test_doc_overlap=train_test_doc,
            dev_test_doc_overlap=dev_test_doc,
            train_dev_chunk_overlap=train_dev_chunk,
            train_test_chunk_overlap=train_test_chunk,
            dev_test_chunk_overlap=dev_test_chunk,
            total_chunks_expected=expected_total_chunks if expected_total_chunks is not None else total_observed,
            total_chunks_observed=total_observed,
            details={
                "train_chunks": len(train_chunks),
                "dev_chunks": len(dev_chunks),
                "test_chunks": len(test_chunks),
                "train_docs": len(train_doc_ids),
                "dev_docs": len(dev_doc_ids),
                "test_docs": len(test_doc_ids),
            },
        )

    @classmethod
    def verify(
        cls,
        splits: Optional[Dict[str, List[Dict]]] = None,
        *,
        train_chunks: Optional[List[Dict]] = None,
        dev_chunks: Optional[List[Dict]] = None,
        test_chunks: Optional[List[Dict]] = None,
        assignment: Optional[SplitAssignment] = None,
        output_dir: Optional[Union[str, Path]] = None,
        input_path: Optional[Union[str, Path]] = None,
        corpus_path: Optional[Union[str, Path]] = None,
        expected_total_chunks: Optional[int] = 28635,
        assert_on_failure: bool = True,
        **kwargs,
    ) -> VerificationResult:
        """Flexible verification method supporting dict of splits, streams, or output_dir.

        Asserts:
        - train_docs & dev_docs == set()
        - train_docs & test_docs == set()
        - dev_docs & test_docs == set()
        - train_chunks + dev_chunks + test_chunks == expected_total_chunks (default 28,635)
        - chunk-level document IDs strictly belong to the partition.
        """
        if splits is not None:
            train_chunks = splits.get("train", [])
            dev_chunks = splits.get("dev", [])
            test_chunks = splits.get("test", [])
        elif output_dir is not None:
            out_p = Path(output_dir)
            if not out_p.exists():
                if assert_on_failure:
                    raise FileNotFoundError(f"Output directory does not exist: {out_p}")
                return VerificationResult(
                    is_zero_leakage=False,
                    train_dev_doc_overlap=0,
                    train_test_doc_overlap=0,
                    dev_test_doc_overlap=0,
                    train_dev_chunk_overlap=0,
                    train_test_chunk_overlap=0,
                    dev_test_chunk_overlap=0,
                    total_chunks_expected=expected_total_chunks if expected_total_chunks is not None else 0,
                    total_chunks_observed=0,
                    details={"error": f"Output directory does not exist: {out_p}"},
                )

            missing_files = []
            for name in ["train", "dev", "test"]:
                fp_gz = out_p / f"{name}.jsonl.gz"
                fp_raw = out_p / f"{name}.jsonl"
                if not fp_gz.exists() and not fp_raw.exists():
                    missing_files.append(name)
            if missing_files:
                if assert_on_failure:
                    raise FileNotFoundError(
                        f"Missing required split file(s) for {', '.join(missing_files)} in {out_p}"
                    )
                return VerificationResult(
                    is_zero_leakage=False,
                    train_dev_doc_overlap=0,
                    train_test_doc_overlap=0,
                    dev_test_doc_overlap=0,
                    train_dev_chunk_overlap=0,
                    train_test_chunk_overlap=0,
                    dev_test_chunk_overlap=0,
                    total_chunks_expected=expected_total_chunks if expected_total_chunks is not None else 0,
                    total_chunks_observed=0,
                    details={"error": f"Missing split files for: {missing_files}"},
                )

            train_chunks, dev_chunks, test_chunks = [], [], []
            for name, target in [("train", train_chunks), ("dev", dev_chunks), ("test", test_chunks)]:
                fp = out_p / f"{name}.jsonl.gz"
                if not fp.exists():
                    fp = out_p / f"{name}.jsonl"
                opener = gzip.open if str(fp).endswith(".gz") else open
                with opener(fp, "rt", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            target.append(json.loads(line))

        if train_chunks is None or dev_chunks is None or test_chunks is None:
            raise ValueError("Splits, chunk streams, or output_dir must be provided for verification.")

        # Document-level partition validation if assignment provided
        if assignment is not None:
            for c in train_chunks:
                if c["document_id"] not in assignment.train_doc_ids:
                    raise AssertionError(f"Chunk document_id {c['document_id']} not in train assignment!")
            for c in dev_chunks:
                if c["document_id"] not in assignment.dev_doc_ids:
                    raise AssertionError(f"Chunk document_id {c['document_id']} not in dev assignment!")
            for c in test_chunks:
                if c["document_id"] not in assignment.test_doc_ids:
                    raise AssertionError(f"Chunk document_id {c['document_id']} not in test assignment!")

        result = cls.verify_chunk_streams(
            train_chunks=train_chunks,
            dev_chunks=dev_chunks,
            test_chunks=test_chunks,
            expected_total_chunks=expected_total_chunks,
        )

        if assert_on_failure and not result.is_zero_leakage:
            errors = []
            if result.total_chunks_observed == 0:
                errors.append("No records found across splits (observed 0 chunks)")
            if result.train_dev_doc_overlap:
                errors.append(f"Train/Dev document overlap: {result.train_dev_doc_overlap}")
            if result.train_test_doc_overlap:
                errors.append(f"Train/Test document overlap: {result.train_test_doc_overlap}")
            if result.dev_test_doc_overlap:
                errors.append(f"Dev/Test document overlap: {result.dev_test_doc_overlap}")
            if result.train_dev_chunk_overlap:
                errors.append(f"Train/Dev chunk overlap: {result.train_dev_chunk_overlap}")
            if result.train_test_chunk_overlap:
                errors.append(f"Train/Test chunk overlap: {result.train_test_chunk_overlap}")
            if result.dev_test_chunk_overlap:
                errors.append(f"Dev/Test chunk overlap: {result.dev_test_chunk_overlap}")
            if expected_total_chunks is not None and result.total_chunks_observed != expected_total_chunks:
                errors.append(
                    f"Chunk count mismatch: expected {expected_total_chunks}, observed {result.total_chunks_observed}"
                )
            raise AssertionError(f"Zero-leakage verification failed: {'; '.join(errors)}")

        return result
