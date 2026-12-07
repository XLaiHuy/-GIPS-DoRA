"""Build the Stage 2 human splits and cross-domain holdout by filtering clean rows."""

from collections import Counter
from contextlib import ExitStack, contextmanager
import gzip
from itertools import combinations
import io
import json
from pathlib import Path
import random
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.audit_and_clean_corpus import normalize_for_dedup, sha256_file

SPLITS = ("train", "dev", "test")
CLEAN = ROOT / "data/splits_clean_v2"
READY = ROOT / "data/splits_stage2_ready"
OOD = ROOT / "data/ood_non_cs"
AUDIT = ROOT / "reports/per_pdf_audit/per_pdf_audit.json"
REVIEW = ROOT / "reports/pilot_review"

WORD = re.compile(r"[A-Za-zÀ-Ỹà-ỹđĐ]+")
TONED = "àáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ"
GLUED = re.compile(rf"[{TONED}][bcdfghklmnpqrstvwxzđ]+[a-zà-ỹđ]*[{TONED}]", re.I)
STARTS_LOWER = re.compile(r"^[a-zà-ỹđ]")
BROKEN_HYPHEN = re.compile(r"[A-Za-zÀ-Ỹà-ỹđĐ]-\s+[A-Za-zÀ-Ỹà-ỹđĐ]")
WEIRD_GLYPHS = re.compile(r"[\uf000-\uffff]|_{3,}|\.{4,}|={3,}")
THESIS_OR_FIGURE = re.compile(
    r"không thể\s*tránh khỏi những thiếu sót|"
    r"ý kiến đóng góp (?:của|từ\s*phía) quý thầy cô|như hình vẽ\s*[.]$", re.I,
)


def read_jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


@contextmanager
def gzip_writer(path):
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="utf-8", newline="\n") as stream:
                yield stream


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sentences_align(text, sentences):
    position = 0
    for sentence in sentences:
        if not isinstance(sentence, str) or not sentence.strip():
            return False
        start = text.find(sentence, position)
        if start < 0:
            return False
        position = start + len(sentence)
    return True


def rejection_reasons(row):
    text = row["text"]
    checked = text.strip()
    sentences = row["sentences"]
    return [
        name
        for name, rejected in (
            ("glued_vietnamese_syllables", any(GLUED.search(word) for word in WORD.findall(text))),
            ("starts_lower", STARTS_LOWER.match(checked)),
            ("trailing_ellipsis", checked.endswith(("…", "..."))),
            ("trailing_colon", checked.endswith(":")),
            ("broken_hyphen_space", BROKEN_HYPHEN.search(text)),
            ("weird_glyphs_or_dividers", WEIRD_GLYPHS.search(text)),
            ("acknowledgement_or_dangling_figure", THESIS_OR_FIGURE.search(checked)),
            ("sentence_count_below_2", row["sentence_count"] < 2),
            ("approx_tokens_below_48", row["approx_tokens"] < 48),
            ("stored_sentence_alignment", not isinstance(sentences, list)
             or len(sentences) != row["sentence_count"] or not sentences_align(text, sentences)),
        )
        if rejected
    ]


def non_cs_pdfs():
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    pdfs = {row["digest"]: row for row in audit["per_pdf"]}
    if len(pdfs) != len(audit["per_pdf"]):
        raise ValueError("Duplicate document digests in the PDF audit")
    non_cs = {doc: row["file"] for doc, row in pdfs.items()
              if row["domain_label"] == "possible_non_cs"}
    if len(non_cs) != 11:
        raise ValueError(f"Expected 11 audited possible_non_cs PDFs, found {len(non_cs)}")
    return pdfs, non_cs


def spotcheck(path, samples):
    rng = random.Random(42)
    sections = ["# Stage 2 human spot check", "",
                "Seed 42. Stratified by split with 8 train, 6 dev and 6 test passages."]
    for split, count in zip(SPLITS, (8, 6, 6)):
        sections.extend(["", f"## {split}"])
        for row in rng.sample(samples[split], count):
            sections.extend([
                "", f"### `{row['chunk_id']}`", "",
                f"{row['approx_tokens']} approximate tokens · {row['sentence_count']} sentences", "",
                row["text"],
            ])
    path.write_text("\n".join(sections) + "\n", encoding="utf-8")


def build(stage):
    audited_pdfs, non_cs = non_cs_pdfs()
    docs = {name: set() for name in (*SPLITS, "ood")}
    texts = {name: set() for name in docs}
    samples = {name: [] for name in SPLITS}
    rejected = Counter()
    inputs = Counter()
    counts = Counter()
    ood_inputs = Counter()
    ood_counts = Counter()
    removed = 0
    ood_name = "non_cs_chunks.jsonl.gz"
    removed_name = "removed_stage2_filter.jsonl.gz"
    with ExitStack() as stack:
        streams = {name: stack.enter_context(gzip_writer(stage / f"{name}.jsonl.gz"))
                   for name in SPLITS}
        streams["ood"] = stack.enter_context(gzip_writer(stage / ood_name))
        ledger = stack.enter_context(gzip_writer(stage / removed_name))
        for split in SPLITS:
            for row in read_jsonl(CLEAN / f"{split}.jsonl.gz"):
                inputs[split] += 1
                doc = row["document_id"]
                if doc not in audited_pdfs or row["split"] != split:
                    raise ValueError(f"Invalid source provenance for {row['chunk_id']}")
                if doc in non_cs:
                    ood_inputs[doc] += 1
                reasons = rejection_reasons(row)
                if reasons:
                    write_row(ledger, {**row, "rejection_reasons": reasons})
                    rejected.update(reasons)
                    removed += 1
                    continue
                destination = "ood" if doc in non_cs else split
                normalized = normalize_for_dedup(row["text"])
                if normalized in texts[destination]:
                    raise ValueError(f"Within-{destination} duplicate at {row['chunk_id']}")
                docs[destination].add(doc)
                texts[destination].add(normalized)
                write_row(streams[destination], row)
                counts[destination] += 1
                if destination == "ood":
                    ood_counts[doc] += 1
                else:
                    samples[split].append(row)

    for left, right in combinations(docs, 2):
        if docs[left] & docs[right] or texts[left] & texts[right]:
            raise ValueError(f"Document or normalized text leakage between {left} and {right}")
    if not docs["ood"] or not docs["ood"] <= non_cs.keys() or any(
        docs[split] & non_cs.keys() for split in SPLITS
    ):
        raise ValueError("Holdout must be non-empty and disjoint from CS splits")

    stats = {
        "input_chunks": dict(inputs),
        "kept_chunks": dict(counts),
        "kept_documents": {name: len(ids) for name, ids in docs.items()},
        "removed_chunks": removed,
        "rejection_reasons": dict(rejected),
    }
    write_json(stage / "stats.json", stats)
    split_files = [f"{split}.jsonl.gz" for split in SPLITS] + [removed_name, "stats.json"]
    inputs_paths = [CLEAN / f"{split}.jsonl.gz" for split in SPLITS] + [AUDIT]
    source_hashes = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in inputs_paths}
    write_json(stage / "manifest.json", {
        "source_sha256": source_hashes,
        "sha256": {name: sha256_file(stage / name) for name in split_files},
        "ood_sha256": {ood_name: sha256_file(stage / ood_name)},
    })
    write_json(stage / "ood_manifest.json", {
        "domain_label": "possible_non_cs",
        "source_sha256": source_hashes,
        "sha256": {ood_name: sha256_file(stage / ood_name)},
        "chunks": counts["ood"],
        "documents": [{"document_id": doc, "file": file, "input_chunks": ood_inputs[doc],
                       "chunks": ood_counts[doc]}
                      for doc, file in sorted(non_cs.items())],
    })
    report_name = "HUMAN_STAGE2_READY_SPOTCHECK.md"
    spotcheck(stage / report_name, samples)
    for directory, names in ((READY, [*split_files, "manifest.json"]), (OOD, [ood_name]),
                             (REVIEW, [report_name])):
        directory.mkdir(parents=True, exist_ok=True)
        for name in names:
            (stage / name).replace(directory / name)
    (stage / "ood_manifest.json").replace(OOD / "manifest.json")
    return stats


def main():
    if not CLEAN.is_dir():
        subprocess.run([sys.executable, str(ROOT / "scripts/audit_and_clean_corpus.py")],
                       cwd=ROOT, check=True)
    with TemporaryDirectory(dir=ROOT / "data") as directory:
        print(json.dumps(build(Path(directory)), indent=2))


if __name__ == "__main__":
    main()
