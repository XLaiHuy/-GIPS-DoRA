"""Exporter for partitioned datasets in compressed JSONL format."""

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


class SplitExporter:
    """Exports partitioned chunks to compressed .jsonl.gz files and writes metadata."""

    @staticmethod
    def _compute_sha256(file_path: Path) -> str:
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()

    @classmethod
    def export_splits(
        cls,
        splits: Dict[str, List[Dict]],
        output_dir: Optional[Union[str, Path]] = None,
        stats_data: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Dict[str, Path]:
        """Writes train.jsonl.gz, dev.jsonl.gz, and test.jsonl.gz to output_dir."""
        if output_dir is None:
            output_dir = kwargs.get("output_path") or kwargs.get("out_dir") or Path("data/splits")
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)

        exported_paths: Dict[str, Path] = {}
        manifest_files: Dict[str, Dict[str, Any]] = {}

        for split_name in ["train", "dev", "test"]:
            chunks = splits.get(split_name, [])
            split_file = out_p / f"{split_name}.jsonl.gz"
            with gzip.open(split_file, "wt", encoding="utf-8") as f:
                for chunk in chunks:
                    f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

            exported_paths[split_name] = split_file
            manifest_files[f"{split_name}.jsonl.gz"] = {
                "chunk_count": len(chunks),
                "bytes": split_file.stat().st_size,
                "sha256": cls._compute_sha256(split_file),
            }

        # Write stats.json
        if stats_data:
            stats_file = out_p / "stats.json"
            with open(stats_file, "w", encoding="utf-8") as f:
                json.dump(stats_data, f, indent=2, ensure_ascii=False)
            exported_paths["stats"] = stats_file

        # Write manifest.json
        manifest_file = out_p / "manifest.json"
        with open(manifest_file, "w", encoding="utf-8") as f:
            json.dump({"files": manifest_files}, f, indent=2, ensure_ascii=False)
        exported_paths["manifest"] = manifest_file

        return exported_paths
