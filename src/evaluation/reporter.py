"""Report generator for evaluation benchmark outputs."""

import json
from pathlib import Path
from typing import Any, Dict, Union


class EvaluationReporter:
    """Formats and exports benchmark metrics to JSON, Markdown tables, and summaries."""

    @staticmethod
    def format_markdown_table(metrics: Dict[str, float], title: str = "Evaluation Metrics") -> str:
        lines = [
            f"### {title}",
            "",
            "| Metric | Value |",
            "|---|---|",
        ]
        for k, v in metrics.items():
            if isinstance(v, float):
                lines.append(f"| `{k}` | {v:.4f} |")
            else:
                lines.append(f"| `{k}` | {v} |")
        return "\n".join(lines)

    @staticmethod
    def save_json(metrics: Dict[str, Any], output_path: Union[str, Path]) -> Path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        return out_p
