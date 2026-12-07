"""Run the live Stage 2 dev pilot and render the Stage 3 inspection report."""

import argparse
from collections import Counter
from html import escape
from pathlib import Path
import random
from statistics import mean
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_stage2_ready_splits import (
    READY, REVIEW, read_jsonl, sentences_align, write_json, write_row,
)
from src.counterfactual.engine import CounterfactualEngine, validate_counterfactual_record
from src.counterfactual.hybrid import HybridSequenceSynthesizer, LABEL_NAMES
from src.counterfactual.providers import GeminiProvider
from src.counterfactual.providers.base import AuthenticationError
from src.counterfactual.router import ModelRouter
from src.counterfactual.skeleton_cache import ClaimSkeletonCache

OUTPUT = ROOT / "outputs/pilot_gemini_stage2_ready"
TASKS = ("p_light", "p_medium", "p_heavy", "g_independent")
HEADINGS = ("H", "P-light", "P-medium", "P-heavy", "G")
METRICS = ("length_ratio", "surface_similarity", "entity_preservation",
           "core_claim_anchor_coverage")


def select_chunks(rows, seed=42):
    rng = random.Random(seed)
    buckets = {"short": [], "medium": [], "long": []}
    for row in rows:
        tokens = row["approx_tokens"]
        bucket = "short" if tokens <= 96 else "medium" if tokens <= 160 else "long"
        buckets[bucket].append(row)
    selected = []
    for bucket, count in zip(buckets, (2, 2, 1)):
        candidates = sorted(buckets[bucket], key=lambda row: row["chunk_id"])
        preferred = [row for row in candidates if row["sentence_count"] >= 3]
        picked = rng.sample(preferred, min(count, len(preferred)))
        picked += rng.sample([row for row in candidates if row not in preferred],
                             count - len(picked))
        selected.extend(picked)
    return selected


def validate_hybrid(row):
    sentences = row["sentences"]
    labels = row["sentence_labels"]
    if not sentences_align(row["text"], [sentence["text"] for sentence in sentences]):
        raise ValueError("Hybrid sentences do not align with text")
    if len(labels) != len(sentences) or any(
        type(label) is not int or label not in LABEL_NAMES or sentence["label_id"] != label
        or sentence["label"] != LABEL_NAMES[label] or sentence["ordinal"] != index
        for index, (sentence, label) in enumerate(zip(sentences, labels))
    ):
        raise ValueError("Invalid hybrid sentence labels")
    boundaries = [i for i in range(1, len(labels)) if labels[i] != labels[i - 1]]
    pattern = "-".join(LABEL_NAMES[labels[i]] for i in [0, *boundaries]) if labels else ""
    indices = row["boundary_indices"]
    if indices != boundaries or any(type(i) is not int for i in indices) or row["pattern"] != pattern:
        raise ValueError("Hybrid boundaries do not match sentence labels")
    if pattern not in {"H-P-H", "H-G-H"}:
        raise ValueError(f"Unexpected pilot hybrid pattern {pattern}")


def summarize(chunks, passed, quarantined, hybrids, model):
    interventions = {}
    for task in TASKS:
        accepted = [r for r in passed if r["intervention_type"] == task]
        rejected = [r for r in quarantined if r["intervention_type"] == task]
        averages = {}
        for metric in METRICS:
            values = [(r.get("quality_metrics") or {}).get(metric) for r in accepted + rejected]
            available = [value for value in values if value is not None]
            averages[metric] = mean(available) if available else None
        interventions[task] = {
            "passed": len(accepted), "pass_rate": len(accepted) / len(chunks),
            "quarantined": len(rejected), "quarantine_rate": len(rejected) / len(chunks),
            "mean_quality_metrics": averages,
            "quarantine_reasons": dict(Counter(reason for r in rejected
                                               for reason in r["quarantine_reason"])),
        }
    return {
        "model": model, "claim_extractor_model_name": model, "seed": 42,
        "chunk_ids": [row["chunk_id"] for row in chunks],
        "target_records": len(chunks) * len(TASKS), "interventions": interventions,
        "hybrid_patterns": dict(Counter(row["pattern"] for row in hybrids)),
    }


def metric_cell(value):
    return "—" if value is None else f"{value:.3f}"


def render_report(path, chunks, passed, quarantined, hybrids, summary, *, blocked=False):
    lines = [
        "# Stage 2 Gemini pilot review", "",
        f"Live model and claim extractor `{summary['model']}`. Dev selection seed 42.",
    ]
    if blocked:
        lines.extend([
            "", "**Pilot stopped at Google API authentication.**",
            "Pending targets did not reach quality evaluation. Rates are shares of the five targets per intervention.",
        ])
    lines.extend([
        "Metric means use available final gate measurements from passed and quarantined rows.",
        "A dash indicates an unavailable measurement.", "",
    ])
    columns = ["Intervention", "Passed", "Quarantined"]
    if blocked:
        columns.append("Pending")
    columns.extend(METRICS)
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("| --- | " + " | ".join(["---:"] * (len(columns) - 1)) + " |")
    for task, stats in summary["interventions"].items():
        cells = [task, f"{stats['passed']} ({stats['pass_rate']:.0%})",
                 f"{stats['quarantined']} ({stats['quarantine_rate']:.0%})"]
        if blocked:
            cells.append(str(len(chunks) - stats["passed"] - stats["quarantined"]))
        cells.extend(metric_cell(stats["mean_quality_metrics"][metric]) for metric in METRICS)
        lines.append("| " + " | ".join(cells) + " |")

    by_key = {(r["source_passage_id"], r["intervention_type"]): r for r in passed + quarantined}
    for row in chunks:
        chunk_id = row["chunk_id"]
        lines.extend(["", f"## `{chunk_id}`", "",
                      f"{row['approx_tokens']} approximate tokens · {row['sentence_count']} sentences",
                      "", "<table><thead><tr>"])
        lines.extend(f"<th>{heading}</th>" for heading in HEADINGS)
        lines.extend(["</tr></thead><tbody><tr>", f"<td>{escape(row['text'])}</td>"])
        for task in TASKS:
            result = by_key.get((chunk_id, task))
            if result is None and blocked:
                lines.append("<td>Pending</td>")
                continue
            if result is None:
                raise ValueError(f"Missing pilot result for {chunk_id} and {task}")
            metrics = result.get("quality_metrics") or {}
            details = "<br>".join(f"{metric} {metric_cell(metrics.get(metric))}" for metric in METRICS)
            if "quarantine_reason" in result:
                reasons = "<br>".join(escape(reason) for reason in result["quarantine_reason"])
                outputs = "".join(f"<pre>{escape(raw)}</pre>" for raw in result.get("raw_outputs", []))
                content = f"<strong>Quarantined</strong><p>{reasons}</p>{outputs}"
            else:
                content = f"<strong>Passed</strong><p>{escape(result['text'])}</p>"
            lines.append(f"<td>{content}<p>{details}</p></td>")
        lines.append("</tr></tbody></table>")

    lines.extend(["", "## Hybrid sequences", "",
                  "Boundary indices are zero-based and point to the first sentence after each transition."])
    if not hybrids:
        lines.extend(["", "Hybrid synthesis is pending." if blocked
                      else "No eligible hybrid sequences were emitted."])
    for row in hybrids:
        lines.extend(["", f"### {row['pattern']} · `{row['sequence_id']}`", "",
                      f"Source `{row['source_passage_id']}` · boundaries {row['boundary_indices']}", ""])
        for sentence in row["sentences"]:
            lines.append(f"{sentence['ordinal'] + 1}. [{sentence['label']}] {sentence['text']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_pilot(model, provider, router, stage, chunks):
    records_path = stage / "counterfactual_records.jsonl"
    quarantine_path = stage / "quarantine.jsonl"
    quarantine_path.touch()
    engine = CounterfactualEngine(
        router=router, checkpoint_dir=stage / "checkpoints", quarantine_path=quarantine_path,
        skeleton_cache=ClaimSkeletonCache(stage / "claim_skeletons.sqlite3"),
    )
    engine.run_batch_generation(
        chunks, model, tasks=list(TASKS), split_name="dev", output_path=records_path,
        provider=provider,
        claim_extractor_model_by_chunk={("dev", row["chunk_id"]): model for row in chunks},
    )
    passed = list(read_jsonl(records_path))
    quarantined = list(read_jsonl(quarantine_path))
    expected = Counter((row["chunk_id"], task) for row in chunks for task in TASKS)
    actual = Counter((r["source_passage_id"], r["intervention_type"]) for r in passed + quarantined)
    if expected != actual or any(
        r["model_name"] != model or r["split"] != "dev" for r in passed + quarantined
    ):
        raise ValueError("Pilot outputs do not account for all 20 live targets exactly once")
    if not all(validate_counterfactual_record(r) for r in passed):
        raise ValueError("Invalid accepted counterfactual record")

    hybrids = HybridSequenceSynthesizer(seed=42).synthesize(
        human_splits_dir=READY, counterfactual_files=[records_path],
    )
    with (stage / "hybrid_sequences.jsonl").open("w", encoding="utf-8") as stream:
        for row in hybrids:
            validate_hybrid(row)
            write_row(stream, row)
    summary = summarize(chunks, passed, quarantined, hybrids, model)
    write_json(stage / "pilot_summary.json", summary)
    render_report(stage / "PILOT_REVIEW_REPORT.md", chunks, passed, quarantined, hybrids, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemini-3.8-flash")
    args = parser.parse_args()
    router = ModelRouter(strict=True)
    provider = router.get_provider(args.model)
    if not isinstance(provider, GeminiProvider):
        parser.error("The pilot requires a live Gemini provider")
    try:
        chunks = select_chunks(read_jsonl(READY / "dev.jsonl.gz"))
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=OUTPUT.parent) as directory:
            stage = Path(directory)
            try:
                run_pilot(args.model, provider, router, stage, chunks)
            except AuthenticationError:
                if not (OUTPUT / "pilot_summary.json").exists():
                    records = stage / "counterfactual_records.jsonl"
                    passed = list(read_jsonl(records)) if records.exists() else []
                    quarantined = list(read_jsonl(stage / "quarantine.jsonl"))
                    summary = summarize(chunks, passed, quarantined, [], args.model)
                    REVIEW.mkdir(parents=True, exist_ok=True)
                    report = stage / "PILOT_REVIEW_REPORT.md"
                    render_report(report, chunks, passed, quarantined, [], summary, blocked=True)
                    report.replace(REVIEW / report.name)
                parser.exit(1, "Gemini authentication failed. Check GEMINI_API_KEY or GEMINI_API_KEYS.\n")
            OUTPUT.mkdir(parents=True, exist_ok=True)
            REVIEW.mkdir(parents=True, exist_ok=True)
            report = stage / "PILOT_REVIEW_REPORT.md"
            for name in ("counterfactual_records.jsonl", "quarantine.jsonl",
                         "claim_skeletons.sqlite3", "hybrid_sequences.jsonl"):
                (stage / name).replace(OUTPUT / name)
            report.replace(REVIEW / report.name)
            (stage / "pilot_summary.json").replace(OUTPUT / "pilot_summary.json")
    finally:
        provider.close()


if __name__ == "__main__":
    main()
