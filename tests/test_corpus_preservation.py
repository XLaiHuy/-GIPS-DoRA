"""Corpus Preservation Invariant Test.

Verifies that human_corpus_v2/chunks_all.jsonl.gz is strictly preserved byte-exact,
read-only, and possesses the canonical SHA-256 hash.
"""

import gzip
import hashlib
import json
import stat
from pathlib import Path

EXPECTED_BYTE_SIZE = 41473442
EXPECTED_SHA256 = "64e0cf1381dcc45f31435b7d874a9331e608012c859352a1ec11100b05af7965"
CORPUS_PATH = Path("human_corpus_v2/chunks_all.jsonl.gz")


def test_corpus_file_exists():
    assert CORPUS_PATH.exists(), f"Clean corpus not found at {CORPUS_PATH}"
    assert CORPUS_PATH.is_file(), f"{CORPUS_PATH} is not a regular file"


def test_corpus_file_permissions():
    st = CORPUS_PATH.stat()
    mode = stat.S_IMODE(st.st_mode)
    # File must be read-only (0o444)
    assert mode == 0o444, f"Corpus permission expected 0o444, got {oct(mode)}"
    # Ensure write permission is not granted to user, group, or other
    assert not (mode & stat.S_IWUSR), "Write permission present for user"
    assert not (mode & stat.S_IWGRP), "Write permission present for group"
    assert not (mode & stat.S_IWOTH), "Write permission present for others"


def test_corpus_byte_size():
    actual_size = CORPUS_PATH.stat().st_size
    assert actual_size == EXPECTED_BYTE_SIZE, (
        f"Corpus byte size mismatch: expected {EXPECTED_BYTE_SIZE}, got {actual_size}"
    )


def test_corpus_sha256_checksum():
    hasher = hashlib.sha256()
    with open(CORPUS_PATH, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    actual_hash = hasher.hexdigest()
    assert actual_hash == EXPECTED_SHA256, (
        f"Corpus SHA-256 mismatch: expected {EXPECTED_SHA256}, got {actual_hash}"
    )


def test_corpus_gzip_readability():
    # Verify file can be read and first chunk satisfies schema
    with gzip.open(CORPUS_PATH, "rt", encoding="utf-8") as f:
        first_line = f.readline()
        assert first_line, "Corpus file is empty"
        record = json.loads(first_line)
        assert "chunk_id" in record
        assert "document_id" in record
        assert "text" in record
        assert len(record["text"].strip()) > 0
