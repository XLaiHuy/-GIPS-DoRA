"""Persistent cache for strictly validated source-grounded claim skeletons."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Dict, Optional


class ClaimSkeletonCache:
    """SQLite cache keyed by source and extractor/prompt provenance.

    ``get_or_create`` provides single-flight behavior for concurrent threads
    sharing this cache instance, so matched model groups do not issue duplicate
    extractor requests for the same source.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._locks_guard = threading.Lock()
        self._key_locks: Dict[tuple[str, str, str, str, str], threading.Lock] = {}
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            with connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS claim_skeletons (
                        chunk_id TEXT NOT NULL,
                        source_sha256 TEXT NOT NULL,
                        extractor_model TEXT NOT NULL,
                        semantic_version TEXT NOT NULL,
                        prompt_version TEXT NOT NULL,
                        skeleton_json TEXT NOT NULL,
                        PRIMARY KEY (
                            chunk_id, source_sha256, extractor_model,
                            semantic_version, prompt_version
                        )
                    )
                    """
                )

    @staticmethod
    def _normalize_key(
        chunk_id: str,
        source_sha256: str,
        extractor_model: str,
        semantic_version: str,
        prompt_version: str,
    ) -> tuple[str, str, str, str, str]:
        values = (chunk_id, source_sha256, extractor_model, semantic_version, prompt_version)
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("Claim skeleton cache keys must be non-empty strings")
        return values

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.execute("PRAGMA busy_timeout=30000")
        return connection

    def get(
        self,
        chunk_id: str,
        source_sha256: str,
        extractor_model: str,
        semantic_version: str,
        prompt_version: str,
    ) -> Optional[Dict[str, Any]]:
        key = self._normalize_key(
            chunk_id, source_sha256, extractor_model, semantic_version, prompt_version
        )
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT skeleton_json FROM claim_skeletons
                WHERE chunk_id = ? AND source_sha256 = ? AND extractor_model = ?
                  AND semantic_version = ? AND prompt_version = ?
                """,
                key,
            ).fetchone()
        if row is None:
            return None
        value = json.loads(row[0])
        if not isinstance(value, dict):
            raise ValueError("Cached claim skeleton is not a JSON object")
        return value

    def get_any_extractor(
        self,
        chunk_id: str,
        source_sha256: str,
        semantic_version: str,
        prompt_version: str,
    ) -> Optional[Dict[str, Any]]:
        """Reuse an already-validated skeleton for the exact same source/prompt across extractors."""
        values = (chunk_id, source_sha256, semantic_version, prompt_version)
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("Claim skeleton cache lookup keys must be non-empty strings")
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT skeleton_json FROM claim_skeletons
                WHERE chunk_id = ? AND source_sha256 = ?
                  AND semantic_version = ? AND prompt_version = ?
                ORDER BY rowid DESC LIMIT 1
                """,
                values,
            ).fetchone()
        if row is None:
            return None
        value = json.loads(row[0])
        if not isinstance(value, dict):
            raise ValueError("Cached claim skeleton is not a JSON object")
        return value

    def put(
        self,
        chunk_id: str,
        source_sha256: str,
        extractor_model: str,
        semantic_version: str,
        prompt_version: str,
        skeleton: Dict[str, Any],
    ) -> None:
        key = self._normalize_key(
            chunk_id, source_sha256, extractor_model, semantic_version, prompt_version
        )
        if not isinstance(skeleton, dict):
            raise ValueError("Claim skeleton cache accepts JSON objects only")
        payload = json.dumps(skeleton, ensure_ascii=False, sort_keys=True)
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO claim_skeletons (
                        chunk_id, source_sha256, extractor_model, semantic_version,
                        prompt_version, skeleton_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT (
                        chunk_id, source_sha256, extractor_model,
                        semantic_version, prompt_version
                    ) DO UPDATE SET skeleton_json = excluded.skeleton_json
                    """,
                    (*key, payload),
                )

    def get_or_create(
        self,
        chunk_id: str,
        source_sha256: str,
        extractor_model: str,
        semantic_version: str,
        prompt_version: str,
        factory: Callable[[], Dict[str, Any]],
    ) -> Dict[str, Any]:
        key = self._normalize_key(
            chunk_id, source_sha256, extractor_model, semantic_version, prompt_version
        )
        with self._locks_guard:
            key_lock = self._key_locks.setdefault(key, threading.Lock())
        with key_lock:
            cached = self.get(*key)
            if cached is not None:
                return cached
            skeleton = factory()
            self.put(*key, skeleton=skeleton)
            return skeleton
