"""Train and run GIPS-DoRA with an explicitly selected frozen text encoder.

The Hugging Face backbone is intentionally supplied by the caller. GIPS is
computed only from train-split human/counterfactual pairs; dev selects the
checkpoint and test is evaluated once after that selection.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import gzip
import hashlib
import inspect
import json
import logging
import math
from pathlib import Path
import os
import random
import re
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
import torch
from ..counterfactual.aligner import segment_sentences
from ..counterfactual.claims import CLAIM_EXTRACTOR_VERSION
from ..counterfactual.prompts import PROMPT_TEMPLATE_VERSION
from ..counterfactual.text_sanitize import normalize_surface_typography
from ..models.detector import GIPSDoRADetector
from ..models.dora import (
    VALID_ADAPTER_MODES,
    _locate_transformer_layers,
    compute_gips_anchor_loss,
    inject_gips_dora_into_backbone,
    locate_target_linear_modules,
    make_random_orthonormal_basis,
)
from ..models.gips import analyze_subspace_geometry, compute_consensus_subspace
from .prefix_cache import (
    BoundaryProbeInfo,
    PrefixSplitReader,
    SuffixBackboneRunner,
    ensure_split_prefix_cache,
    extract_cached_module_and_head_means,
    probe_split_boundary,
    set_backbone_adapter_train_mode,
    verify_split_backbone_parity,
)

logger = logging.getLogger(__name__)

LABELS = {"H": 0, "P": 1, "G": 2}
LABEL_NAMES = {value: key for key, value in LABELS.items()}


@dataclass(frozen=True)
class PassageExample:
    passage_id: str
    document_id: str
    split: str
    label: int
    text: str
    sentences: tuple[str, ...]
    source_passage_id: str
    model_name: str = ""
    sentence_labels: tuple[int, ...] = ()
    intervention_type: str = ""
    topic: str = ""
    pattern: str = ""


def _open_jsonl(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open("r", encoding="utf-8")


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input JSONL does not exist: {path}")
    with _open_jsonl(path) as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected an object at {path}:{line_no}")
            yield record


def _sentences_from_record(record: dict[str, Any], text: str) -> tuple[str, ...]:
    norm_text = normalize_surface_typography(text)
    raw_sentences = record.get("sentences")
    sentences = []
    if isinstance(raw_sentences, list):
        for item in raw_sentences:
            value = item if isinstance(item, str) else (
                item.get("text") or item.get("sentence_text", "") if isinstance(item, dict) else ""
            )
            if isinstance(value, str) and value.strip():
                norm_val = normalize_surface_typography(value)
                if norm_val:
                    sentences.append(norm_val)
    # Human split exports may put sentence IDs in this field. Only trust stored
    # strings if they are ordered text spans inside the passage body.
    position = 0
    stored_text_matches = bool(sentences)
    for sentence in sentences:
        start = norm_text.find(sentence, position)
        if start < 0:
            stored_text_matches = False
            break
        position = start + len(sentence)
    if not stored_text_matches:
        sentences = segment_sentences(norm_text)
    if not sentences and norm_text:
        sentences = [norm_text]
    return tuple(sentences)


def _make_example(
    record: dict[str, Any],
    *,
    split: str,
    label: int,
    passage_id: str,
    document_id: str,
    model_name: str = "",
    sentence_labels: Sequence[int] = (),
    intervention_type: str = "",
    topic: str = "",
    pattern: str = "",
) -> PassageExample:
    text = record.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Record {passage_id!r} has empty text")
    norm_text = normalize_surface_typography(text)
    if not norm_text:
        raise ValueError(f"Record {passage_id!r} has empty text")
    sentences = _sentences_from_record(record, norm_text)
    if not sentences:
        raise ValueError(f"Record {passage_id!r} has no sentences")
    return PassageExample(
        passage_id=str(passage_id),
        document_id=str(document_id),
        split=split,
        label=label,
        text=norm_text,
        sentences=sentences,
        source_passage_id=str(record.get("source_passage_id") or passage_id),
        model_name=model_name,
        sentence_labels=tuple(sentence_labels),
        intervention_type=intervention_type,
        topic=topic,
        pattern=pattern,
    )


def _split_path(splits_dir: Path, split: str) -> Path:
    compressed = splits_dir / f"{split}.jsonl.gz"
    plain = splits_dir / f"{split}.jsonl"
    if compressed.is_file():
        return compressed
    if plain.is_file():
        return plain
    raise FileNotFoundError(f"No {split} split found under {splits_dir}")


def expand_jsonl_paths(paths: Sequence[Path | str]) -> list[Path]:
    """Expand file paths or split directories into an ordered, deduplicated list of JSONL files."""
    resolved: list[Path] = []
    seen: set[Path] = set()
    preferred_names = (
        "train.jsonl",
        "train.jsonl.gz",
        "dev.jsonl",
        "dev.jsonl.gz",
        "test.jsonl",
        "test.jsonl.gz",
    )
    for raw in paths:
        item = Path(raw)
        if item.is_dir():
            candidates: list[Path] = []
            for name in preferred_names:
                cand = item / name
                if cand.is_file():
                    candidates.append(cand)
            extra = sorted(
                p for p in item.iterdir()
                if p.is_file() and (p.name.endswith(".jsonl") or p.name.endswith(".jsonl.gz"))
            )
            candidates.extend(extra)
            if not candidates:
                raise FileNotFoundError(f"No .jsonl or .jsonl.gz files found inside directory {item}")
            for cand in candidates:
                norm = cand.resolve()
                if norm not in seen:
                    seen.add(norm)
                    resolved.append(cand)
        else:
            if not item.is_file():
                raise FileNotFoundError(f"JSONL input path does not exist: {item}")
            norm = item.resolve()
            if norm not in seen:
                seen.add(norm)
                resolved.append(item)
    return resolved


def load_split_examples(
    human_splits_dir: Path,
    counterfactual_files: Sequence[Path],
    *,
    hybrid_files: Sequence[Path] = (),
    evaluate_test: bool = True,
    train_generator_models: Optional[Sequence[str]] = None,
    test_generator_models: Optional[Sequence[str]] = None,
    allowed_models_by_split: Optional[Mapping[str, Sequence[str]]] = None,
) -> tuple[dict[str, list[PassageExample]], dict[str, Any]]:
    """Load H/P/G while enforcing source and document split isolation."""
    counterfactual_files = expand_jsonl_paths(counterfactual_files)
    hybrid_files = expand_jsonl_paths(hybrid_files)
    examples: dict[str, list[PassageExample]] = {name: [] for name in ("train", "dev", "test")}
    source_ids: dict[str, set[str]] = {name: set() for name in examples}
    document_ids: dict[str, set[str]] = {name: set() for name in examples}
    human_by_split: dict[str, dict[str, PassageExample]] = {name: {} for name in examples}
    train_model_ids = {str(model).strip() for model in train_generator_models or () if str(model).strip()}
    test_model_ids = {str(model).strip() for model in test_generator_models or () if str(model).strip()}
    allowed_by_split = {
        str(sp): {str(m).strip() for m in ms if str(m).strip()}
        for sp, ms in (allowed_models_by_split or {}).items()
    }
    if train_generator_models is not None and not train_model_ids:
        raise ValueError("train_generator_models must contain at least one non-empty model ID")
    if test_generator_models is not None and not test_model_ids:
        raise ValueError("test_generator_models must contain at least one non-empty model ID")
    model_overlap = train_model_ids & test_model_ids
    if model_overlap:
        raise ValueError(f"Generator-heldout test models overlap training models: {sorted(model_overlap)}")

    for split in examples:
        for record in _read_jsonl(_split_path(human_splits_dir, split)):
            passage_id = record.get("chunk_id") or record.get("passage_id") or record.get("source_passage_id")
            document_id = record.get("document_id") or record.get("source_document_id")
            if not passage_id or not document_id:
                raise ValueError(f"Human {split} record is missing passage/document identifiers")
            passage_id, document_id = str(passage_id), str(document_id)
            if passage_id in human_by_split[split]:
                raise ValueError(f"Duplicate human passage {passage_id!r} in {split}")
            human_topic = str(record.get("topic_cluster") or record.get("topic") or "")
            example = _make_example(
                record,
                split=split,
                label=LABELS["H"],
                passage_id=passage_id,
                document_id=document_id,
                intervention_type="human",
                topic=human_topic,
            )
            examples[split].append(example)
            source_ids[split].add(passage_id)
            document_ids[split].add(document_id)
            human_by_split[split][passage_id] = example

    for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
        shared_docs = document_ids[left] & document_ids[right]
        shared_passages = source_ids[left] & source_ids[right]
        if shared_docs or shared_passages:
            raise ValueError(
                f"Human split leakage between {left} and {right}: "
                f"{len(shared_docs)} documents, {len(shared_passages)} passages"
            )

    seen_record_ids: dict[str, str] = {}
    seen_generation_keys: dict[tuple[str, str, str], str] = {}
    loaded_counterfactuals = 0
    skipped_mock = 0
    for path in counterfactual_files:
        for record in _read_jsonl(path):
            label_type = str(record.get("label_type", "")).upper()
            if label_type not in ("P", "G"):
                continue
            provider_family = str(
                record.get("provider_family") or record.get("generator_family") or ""
            ).casefold()
            skeleton = record.get("semantic_skeleton")
            core_claims = skeleton.get("core_claims", []) if isinstance(skeleton, dict) else []
            if "mock" in provider_family or (core_claims and any(
                claim.get("mock_placeholder") for claim in core_claims
                if isinstance(claim, dict)
            )):
                skipped_mock += 1
                continue

            if record.get("prompt_template_version") != PROMPT_TEMPLATE_VERSION:
                raise ValueError(
                    f"Counterfactual record {record.get('record_id')!r} uses an outdated prompt contract; "
                    "regenerate P/G into a new output directory before training"
                )
            if label_type == "G" and record.get("claim_extractor_version") != CLAIM_EXTRACTOR_VERSION:
                raise ValueError(
                    f"G record {record.get('record_id')!r} lacks the current structured-claim contract; "
                    "regenerate it before training"
                )

            split = str(record.get("split", ""))
            if split not in examples:
                raise ValueError(f"Counterfactual record has invalid split {split!r} in {path}")
            if split == "test" and not evaluate_test:
                continue
            model_name = str(record.get("model_name") or record.get("generator_model") or "")
            if not model_name:
                raise ValueError(f"Counterfactual record in {path} lacks model_name")
            if allowed_by_split and split in allowed_by_split and model_name not in allowed_by_split[split]:
                raise ValueError(
                    f"Out-of-plan counterfactual model {model_name!r} detected in split '{split}' ({path}); "
                    "run prepare_full_study_bundle.py to sanitize data first"
                )
            selected_models = test_model_ids if split == "test" else train_model_ids
            if selected_models and model_name not in selected_models:
                continue
            source_id = str(record.get("source_passage_id") or record.get("source_chunk_id") or "")
            if not source_id or source_id not in source_ids[split]:
                raise ValueError(
                    f"Counterfactual source {source_id!r} is absent from the matching human {split} split"
                )
            record_id = str(record.get("record_id") or "")
            intervention = str(record.get("intervention_type") or label_type)
            if not record_id:
                raise ValueError(f"Counterfactual record in {path} lacks record_id")
            if record.get("label_id") != LABELS[label_type]:
                raise ValueError(f"label_type/label_id mismatch in record {record_id}")
            if record_id in seen_record_ids:
                fingerprint = json.dumps(record, ensure_ascii=False, sort_keys=True)
                if seen_record_ids[record_id] != fingerprint:
                    raise ValueError(f"Conflicting copies of counterfactual record {record_id}")
                continue
            generation_key = (source_id, intervention, model_name)
            previous = seen_generation_keys.get(generation_key)
            if previous and previous != record_id:
                raise ValueError(
                    f"Duplicate counterfactual generation for {generation_key}: {previous}, {record_id}"
                )
            seen_record_ids[record_id] = json.dumps(record, ensure_ascii=False, sort_keys=True)
            seen_generation_keys[generation_key] = record_id

            human = human_by_split[split][source_id]
            record_document = record.get("source_document_id") or record.get("document_id")
            if record_document and str(record_document) != human.document_id:
                raise ValueError(
                    f"Counterfactual record {record_id} has source document {record_document!r}, "
                    f"expected {human.document_id!r}"
                )
            cf_topic = str(record.get("topic_cluster") or record.get("topic") or human.topic or "")
            example = _make_example(
                record,
                split=split,
                label=LABELS[label_type],
                passage_id=record_id,
                document_id=human.document_id,
                model_name=model_name,
                intervention_type=intervention,
                topic=cf_topic,
            )
            examples[split].append(example)
            loaded_counterfactuals += 1

    seen_hybrid_ids: dict[str, str] = {}
    loaded_hybrids = 0
    for path in hybrid_files:
        for record in _read_jsonl(path):
            split = str(record.get("split", ""))
            if split not in examples:
                raise ValueError(f"Hybrid record has invalid split {split!r} in {path}")
            if split == "test" and not evaluate_test:
                continue
            model_name = str(record.get("model_name") or record.get("generator_model") or "").strip()
            if allowed_by_split and split in allowed_by_split and model_name not in allowed_by_split[split]:
                raise ValueError(
                    f"Out-of-plan hybrid model {model_name!r} detected in split '{split}' ({path}); "
                    "run prepare_full_study_bundle.py to sanitize data first"
                )
            selected_models = test_model_ids if split == "test" else train_model_ids
            if selected_models and model_name not in selected_models:
                continue
            sequence_id = str(record.get("sequence_id") or "")
            document_id = str(record.get("source_document_id") or "")
            source_id = str(record.get("source_passage_id") or "")
            if not sequence_id or not document_id or not source_id:
                raise ValueError(f"Hybrid record in {path} lacks sequence/source identifiers")
            fingerprint = json.dumps(record, ensure_ascii=False, sort_keys=True)
            previous_fingerprint = seen_hybrid_ids.get(sequence_id)
            if previous_fingerprint is not None:
                if previous_fingerprint != fingerprint:
                    raise ValueError(f"Conflicting copies of hybrid sequence {sequence_id}")
                continue

            source_human = human_by_split[split].get(source_id)
            if source_human is None or source_human.document_id != document_id:
                raise ValueError(
                    f"Hybrid {sequence_id} does not map to the matching human {split} source/document"
                )
            sentences_raw = record.get("sentences")
            labels = record.get("sentence_labels")
            if not isinstance(sentences_raw, list) or not isinstance(labels, list) or len(sentences_raw) != len(labels):
                raise ValueError(f"Hybrid {sequence_id} sentence and label arrays must align")
            if (
                any(isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1, 2) for label in labels)
                or len(set(labels)) < 2
            ):
                raise ValueError(f"Hybrid {sequence_id} must contain a valid mixed H/P/G label sequence")
            sentence_labels = []
            sentence_texts = []
            for index, sentence in enumerate(sentences_raw):
                if not isinstance(sentence, dict):
                    raise ValueError(f"Hybrid {sequence_id} sentence {index} must be an object")
                sentence_label = sentence.get("label_id")
                sentence_text = sentence.get("text") or sentence.get("sentence_text")
                if (
                    isinstance(sentence_label, bool)
                    or not isinstance(sentence_label, int)
                    or sentence_label != labels[index]
                ):
                    raise ValueError(f"Hybrid {sequence_id} has inconsistent label at sentence {index}")
                if not isinstance(sentence_text, str) or not sentence_text.strip():
                    raise ValueError(f"Hybrid {sequence_id} has no text for sentence {index}")
                sentence_labels.append(int(labels[index]))
                sentence_texts.append(normalize_surface_typography(sentence_text))

            text_raw = record.get("text")
            if not isinstance(text_raw, str) or not text_raw.strip():
                raise ValueError(f"Hybrid {sequence_id} has empty passage text")
            text = normalize_surface_typography(text_raw)
            cursor = 0
            for index, sentence_text in enumerate(sentence_texts):
                start = text.find(sentence_text, cursor)
                if start < 0:
                    raise ValueError(
                        f"Hybrid {sequence_id} sentence {index} is not an ordered span of its passage text"
                    )
                cursor = start + len(sentence_text)
            quality = record.get("hybrid_quality")
            if isinstance(quality, dict):
                for required_true in ("aligned_sentence_ordinals", "terminal_punctuation_at_transitions"):
                    if required_true in quality and quality[required_true] is not True:
                        raise ValueError(f"Hybrid {sequence_id} failed quality check {required_true}")

            example = _make_example(
                record,
                split=split,
                label=-1,
                passage_id=sequence_id,
                document_id=document_id,
                model_name=model_name,
                sentence_labels=sentence_labels,
                intervention_type="hybrid",
                topic=source_human.topic,
                pattern=str(record.get("pattern") or ""),
            )
            if example.sentences != tuple(sentence_texts):
                raise ValueError(
                    f"Hybrid {sequence_id} sentence text was re-segmented; refusing to misalign sentence labels"
                )
            examples[split].append(example)
            seen_hybrid_ids[sequence_id] = fingerprint
            loaded_hybrids += 1

    counts = {}
    for split, rows in examples.items():
        split_counts = {name: 0 for name in LABELS}
        for item in rows:
            labels = item.sentence_labels or (item.label,) * len(item.sentences)
            for label in labels:
                split_counts[LABEL_NAMES[label]] += 1
        counts[split] = split_counts
    if any(counts["train"][name] == 0 for name in LABELS):
        raise ValueError(f"Train split must contain H, P, and G examples; found {counts['train']}")
    if any(counts["dev"][name] == 0 for name in LABELS):
        raise ValueError(f"Dev split must contain H, P, and G for checkpoint selection; found {counts['dev']}")
    if evaluate_test and any(counts["test"][name] == 0 for name in LABELS):
        raise ValueError(f"Test split must contain H, P, and G for final evaluation; found {counts['test']}")

    models_by_split = {
        split: sorted({item.model_name for item in rows if item.label in (LABELS["P"], LABELS["G"])})
        for split, rows in examples.items()
    }
    if train_model_ids:
        missing_train_models = sorted(train_model_ids - set(models_by_split["train"]))
        if missing_train_models:
            raise ValueError(f"Selected training generator models have no train P/G records: {missing_train_models}")
    if evaluate_test and test_model_ids:
        missing_test_models = sorted(test_model_ids - set(models_by_split["test"]))
        if missing_test_models:
            raise ValueError(f"Selected held-out generator models have no test P/G records: {missing_test_models}")

    return examples, {
        "class_counts": counts,
        "counterfactual_records_loaded": loaded_counterfactuals,
        "hybrid_sequences_loaded": loaded_hybrids,
        "mock_records_excluded": skipped_mock,
        "counterfactual_models_by_split": models_by_split,
        "generator_heldout_test": bool(train_model_ids and test_model_ids),
        "selected_train_generator_models": sorted(train_model_ids) if train_model_ids else None,
        "selected_test_generator_models": sorted(test_model_ids) if test_model_ids else None,
        "counterfactual_files": [str(path) for path in counterfactual_files],
        "hybrid_files": [str(path) for path in hybrid_files],
    }


def _sentence_char_spans(example: PassageExample) -> list[tuple[int, int]]:
    spans = []
    cursor = 0
    for sentence in example.sentences:
        start = example.text.find(sentence, cursor)
        if start < 0:
            raise ValueError(
                f"Sentence does not align to passage {example.passage_id!r}; regenerate canonical sentence fields"
            )
        end = start + len(sentence)
        spans.append((start, end))
        cursor = end
    return spans


VALID_AMP_MODES = ("auto", "bf16", "fp16", "off")
VALID_LR_SCHEDULERS = ("cosine", "constant")
VALID_QUANTIZATIONS = ("none", "bf16", "nf4")


def load_hf_tokenizer_and_backbone(
    encoder_model: str,
    *,
    device: torch.device,
    quantization: str = "none",
) -> tuple[Any, Any]:
    """Load fast tokenizer (with pad_token safety for Decoder LLMs) and optionally quantized backbone."""
    if quantization not in VALID_QUANTIZATIONS:
        raise ValueError(f"Unsupported quantization {quantization!r}; expected one of {VALID_QUANTIZATIONS}")
    try:
        from transformers import AutoConfig, AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Loading HuggingFace backbones requires the optional 'transformers' package."
        ) from exc

    hf_config = AutoConfig.from_pretrained(encoder_model)
    # Prevent eager SDPA sliding-window warning on Qwen2.5 models with use_sliding_window=False
    if getattr(hf_config, "use_sliding_window", None) is False and getattr(hf_config, "sliding_window", None) is not None:
        hf_config.sliding_window = None

    tokenizer = AutoTokenizer.from_pretrained(encoder_model, use_fast=True)
    if not getattr(tokenizer, "is_fast", False):
        logger.warning(
            "Tokenizer for %s has is_fast=False (e.g. PhoBERT); enabling sequential token-to-char offset reconstruction.",
            encoder_model,
        )
    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    if getattr(tokenizer, "padding_side", None) != "right":
        tokenizer.padding_side = "right"

    if quantization == "nf4":
        try:
            import bitsandbytes  # noqa: F401
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            raise RuntimeError(
                "4-bit NF4 quantization requires 'bitsandbytes' installed in the active Python environment."
            ) from exc
        compute_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        dev_target = {"": device.index if (device.type == "cuda" and device.index is not None) else (0 if device.type == "cuda" else "cpu")}
        encoder = AutoModel.from_pretrained(
            encoder_model,
            config=hf_config,
            quantization_config=bnb_config,
            torch_dtype=compute_dtype,
            device_map=dev_target,
        )
    elif quantization == "bf16":
        load_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        encoder = AutoModel.from_pretrained(encoder_model, config=hf_config, torch_dtype=load_dtype).to(device)
    else:
        encoder = AutoModel.from_pretrained(encoder_model, config=hf_config).to(device)

    encoder._gips_model_revision = str(
        getattr(hf_config, "_commit_hash", None) or getattr(hf_config, "_name_or_path", encoder_model)
    )
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return tokenizer, encoder


def resolve_effective_max_length(config: Any, requested_max_length: int) -> int:
    """Derive effective max token length from encoder config without over-clamping XLM-R 512."""
    max_length = int(requested_max_length)
    model_max_pos = int(getattr(config, "max_position_embeddings", 0) or 0)
    if model_max_pos > 0:
        model_type = str(getattr(config, "model_type", "") or "").lower()
        pad_id = int(getattr(config, "pad_token_id", 0) or 0)
        reserve_pos = 2 if (model_type in ("roberta", "xlm-roberta", "phobert", "camembert") or pad_id == 1) else 0
        usable_pos = max(8, model_max_pos - reserve_pos)
        if max_length > usable_pos:
            logger.warning(
                "Clamping --max-length from %d to %d (max_position_embeddings=%d, reserved=%d)",
                max_length,
                usable_pos,
                model_max_pos,
                reserve_pos,
            )
            max_length = usable_pos
    return max_length


def resolve_sent_nhead(hidden_dim: int, requested_nhead: Optional[int | str] = None) -> int:
    """Resolve BiSentenceTransformer attention head count ('auto' -> head_dim=128 for large backbones)."""
    if requested_nhead is None:
        return 4
    if isinstance(requested_nhead, str):
        val = requested_nhead.strip().lower()
        if val == "auto":
            if hidden_dim >= 512 and hidden_dim % 128 == 0:
                return hidden_dim // 128
            return 4
        return int(val)
    return int(requested_nhead)


def compute_scheduled_anchor_lambda(
    base_lambda: float,
    step_idx: int,
    total_steps: int,
    *,
    schedule: str = "constant",
    warmup_ratio: float = 0.2,
    min_ratio: float = 0.1,
) -> float:
    """Compute optimizer-step-indexed regularization lambda with optional warmup + cosine decay."""
    base = float(base_lambda)
    if base <= 0.0 or schedule == "constant" or total_steps <= 1:
        return base
    if schedule != "cosine":
        raise ValueError(f"Unsupported anchor_schedule {schedule!r}; expected 'constant' or 'cosine'")
    warm = int(round(max(0, total_steps) * max(0.0, min(1.0, float(warmup_ratio)))))
    if step_idx < warm:
        return base
    denom = max(1, (int(total_steps) - 1) - warm)
    progress = min(1.0, max(0.0, float(step_idx - warm) / float(denom)))
    ratio = float(min_ratio) + (1.0 - float(min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(base * ratio)


def _compute_experiment_signature(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _resolve_amp_dtype(device: torch.device, amp_mode: str = "auto") -> Optional[torch.dtype]:
    if amp_mode not in VALID_AMP_MODES:
        raise ValueError(f"Unsupported amp_mode {amp_mode!r}; expected one of {VALID_AMP_MODES}")
    if device.type != "cuda" or amp_mode == "off":
        return None
    if amp_mode == "bf16":
        return torch.bfloat16
    if amp_mode == "fp16":
        return torch.float16
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _enable_cuda_fast_math(device: torch.device) -> None:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    scheduler_name: str,
    total_steps: int,
    warmup_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    if scheduler_name not in VALID_LR_SCHEDULERS:
        raise ValueError(f"Unsupported lr_scheduler {scheduler_name!r}; expected one of {VALID_LR_SCHEDULERS}")
    if scheduler_name == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _step: 1.0)
    warmup_steps = int(round(max(0, total_steps) * max(0.0, min(1.0, warmup_ratio))))

    def _lr_lambda(current_step: int) -> float:
        if total_steps <= 1:
            return 1.0
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(current_step - warmup_steps) / float(denom)))
        return float(0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _progress(iterable: Any, *, desc: str, total: Optional[int] = None, leave: bool = False):
    """Wrap an iterable with tqdm when installed, falling back cleanly otherwise."""
    try:
        from tqdm.auto import tqdm
        return tqdm(iterable, desc=desc, total=total, leave=leave, mininterval=1.0, dynamic_ncols=True)
    except ImportError:
        return iterable


def _tokenize_with_offsets(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    max_length: int,
) -> tuple[dict[str, Any], torch.Tensor]:
    """Tokenize with fast offset_mapping when supported, falling back to sequential reconstruction for slow tokenizers."""
    text_list = list(texts)
    if getattr(tokenizer, "is_fast", False) or not hasattr(tokenizer, "convert_ids_to_tokens"):
        encoded = tokenizer(
            text_list,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = encoded.pop("offset_mapping")
        return dict(encoded), offsets

    encoded = tokenizer(
        text_list,
        truncation=True,
        max_length=max_length,
        padding=True,
        return_tensors="pt",
    )
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    special_toks = {
        tok
        for tok in (
            getattr(tokenizer, "pad_token", None),
            getattr(tokenizer, "cls_token", None),
            getattr(tokenizer, "sep_token", None),
            getattr(tokenizer, "bos_token", None),
            getattr(tokenizer, "eos_token", None),
            "<s>",
            "</s>",
            "<pad>",
            "[CLS]",
            "[SEP]",
            "[PAD]",
        )
        if tok
    }
    input_ids = encoded["input_ids"]
    bsz, seq_len = input_ids.shape
    offsets = torch.zeros((bsz, seq_len, 2), dtype=torch.long)
    for row, text in enumerate(text_list):
        ids = input_ids[row].tolist()
        tokens = tokenizer.convert_ids_to_tokens(ids)
        cursor = 0
        tlen = len(text)
        for col, (tid, tok) in enumerate(zip(ids, tokens)):
            if tid in special_ids or tok in special_toks or not tok:
                continue
            piece = tok
            if piece.endswith("@@"):
                piece = piece[:-2]
            if piece.startswith("##"):
                piece = piece[2:]
            if piece.startswith("▁") or piece.startswith("Ġ"):
                piece = piece[1:]
            while cursor < tlen and text[cursor].isspace():
                cursor += 1
            if not piece:
                continue
            candidates = [piece]
            if "_" in piece:
                candidates.append(piece.replace("_", " "))
            matched_span: Optional[tuple[int, int]] = None
            for cand in candidates:
                pos = text.find(cand, cursor)
                if pos < 0:
                    pos = text.lower().find(cand.lower(), cursor)
                if pos >= 0 and (pos - cursor) <= 12:
                    matched_span = (pos, pos + len(cand))
                    break
            if matched_span is None:
                end_pos = min(tlen, cursor + max(1, len(piece)))
                matched_span = (cursor, end_pos)
            offsets[row, col, 0] = matched_span[0]
            offsets[row, col, 1] = matched_span[1]
            cursor = matched_span[1]
    return dict(encoded), offsets


def _encode_batch(
    examples: Sequence[PassageExample],
    tokenizer: Any,
    encoder: Any,
    *,
    max_length: int,
    device: torch.device,
    include_labels: bool,
    require_encoder_grad: bool = False,
    drop_truncated_sentences: bool = False,
    amp_dtype: Optional[torch.dtype] = None,
) -> tuple[torch.Tensor, list[list[tuple[int, int]]], Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
    encoded, offsets = _tokenize_with_offsets(
        tokenizer,
        [example.text for example in examples],
        max_length=max_length,
    )
    accepted_inputs = inspect.signature(encoder.forward).parameters
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in accepted_inputs.values()
    )
    model_inputs = {
        name: value.to(device)
        for name, value in encoded.items()
        if name in accepted_inputs or (accepts_kwargs and name in ("input_ids", "attention_mask"))
    }
    if "use_cache" in accepted_inputs or hasattr(getattr(encoder, "config", None), "use_cache"):
        model_inputs["use_cache"] = False
    offsets_cpu = offsets.tolist()
    all_spans: list[list[tuple[int, int]]] = []
    for row, example in enumerate(examples):
        char_spans = _sentence_char_spans(example)
        token_offsets = offsets_cpu[row]
        non_empty_toks = sum(1 for s, e in token_offsets if e > s)
        hit_max_len = non_empty_toks >= max(1, int(max_length) - 4)
        sentence_spans = []
        for char_start, char_end in char_spans:
            indices = [
                token_index
                for token_index, (start, end) in enumerate(token_offsets)
                if end > start and start < char_end and end > char_start
            ]
            is_partial = (
                bool(indices)
                and hit_max_len
                and bool(example.text[int(token_offsets[indices[-1]][1]):int(char_end)].strip())
            )
            if not indices or is_partial:
                if drop_truncated_sentences:
                    if sentence_spans:
                        break
                    if not indices:
                        raise ValueError(
                            f"First sentence in passage {example.passage_id!r} has no tokens at --max-length={max_length}; "
                            f"increase --max-length or repair its sentence alignment"
                        )
                    logger.warning(
                        "First sentence in passage %r was partially truncated at --max-length=%d; keeping leading span",
                        example.passage_id,
                        max_length,
                    )
                else:
                    raise ValueError(
                        f"Sentence in passage {example.passage_id!r} has no tokens or was truncated at --max-length={max_length}; "
                        f"increase --max-length or enable --drop-truncated-sentences"
                    )
            sentence_spans.append((indices[0], indices[-1] + 1))
        all_spans.append(sentence_spans)

    amp_enabled = amp_dtype is not None and device.type == "cuda"
    if require_encoder_grad:
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            token_embeddings = encoder(**model_inputs).last_hidden_state
    else:
        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                token_embeddings = encoder(**model_inputs).last_hidden_state
    if not amp_enabled:
        token_embeddings = token_embeddings.float()
    if not include_labels:
        return token_embeddings, all_spans, None, None, offsets.to(device)

    max_sentences = max(len(spans) for spans in all_spans)
    labels = torch.zeros((len(examples), max_sentences), dtype=torch.long, device=device)
    mask = torch.zeros((len(examples), max_sentences), dtype=torch.bool, device=device)
    for index, (example, spans) in enumerate(zip(examples, all_spans)):
        if example.sentence_labels:
            if len(example.sentence_labels) < len(spans) or (
                not drop_truncated_sentences and len(example.sentence_labels) != len(spans)
            ):
                raise ValueError(f"Passage {example.passage_id!r} has misaligned sentence labels")
            sentence_labels = example.sentence_labels[:len(spans)]
        else:
            sentence_labels = (example.label,) * len(spans)
        labels[index, :len(spans)] = torch.tensor(sentence_labels, dtype=torch.long, device=device)
        mask[index, :len(spans)] = True
    return token_embeddings, all_spans, labels, mask, offsets.to(device)


def _mean_content_embeddings(
    examples: Sequence[PassageExample],
    tokenizer: Any,
    encoder: Any,
    *,
    max_length: int,
    batch_size: int,
    device: torch.device,
    drop_truncated_sentences: bool = True,
    amp_dtype: Optional[torch.dtype] = None,
    progress_desc: str = "Encoding passages",
) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    ordered = sorted(examples, key=lambda ex: len(ex.text), reverse=True)
    encoder.eval()
    total_batches = math.ceil(len(ordered) / batch_size) if ordered else 0
    for start in _progress(range(0, len(ordered), batch_size), desc=progress_desc, total=total_batches, leave=False):
        batch = ordered[start:start + batch_size]
        hidden, _, _, _, offsets = _encode_batch(
            batch,
            tokenizer,
            encoder,
            max_length=max_length,
            device=device,
            include_labels=False,
            drop_truncated_sentences=drop_truncated_sentences,
            amp_dtype=amp_dtype,
        )
        content_mask = (offsets[:, :, 1] > offsets[:, :, 0]).to(hidden.dtype)
        sums = (hidden * content_mask.unsqueeze(-1)).sum(dim=1)
        counts = content_mask.sum(dim=1).clamp_min(1).unsqueeze(-1)
        means = (sums / counts).float().cpu().numpy()
        for example, mean in zip(batch, means):
            result[example.passage_id] = mean
    return result


def extract_pair_diff_matrices(
    human_examples: Sequence[PassageExample],
    counterfactual_examples: Sequence[PassageExample],
    tokenizer: Any,
    encoder: Any,
    *,
    batch_size: int,
    max_length: int,
    device: torch.device,
    drop_truncated_sentences: bool = True,
    amp_dtype: Optional[torch.dtype] = None,
) -> dict[str, np.ndarray]:
    """Assemble per-generator (cf - human) embedding difference matrices."""
    human_by_source = {item.passage_id: item for item in human_examples}
    matched_cfs = [
        item for item in counterfactual_examples
        if item.source_passage_id in human_by_source
    ]
    if not matched_cfs or not human_examples:
        return {}
    needed_human_ids = {item.source_passage_id for item in matched_cfs}
    needed_humans = [item for item in human_examples if item.passage_id in needed_human_ids]
    human_means = _mean_content_embeddings(
        needed_humans,
        tokenizer,
        encoder,
        max_length=max_length,
        batch_size=batch_size,
        device=device,
        drop_truncated_sentences=drop_truncated_sentences,
        amp_dtype=amp_dtype,
        progress_desc="PairDiff human",
    )
    hidden_dim = len(next(iter(human_means.values())))
    generator_pair_counts = dict(Counter(item.model_name for item in matched_cfs))
    family_matrices = {
        family: np.empty((count, hidden_dim), dtype=np.float32)
        for family, count in generator_pair_counts.items()
    }
    family_offsets = {family: 0 for family in generator_pair_counts}

    cf_means_by_id = _mean_content_embeddings(
        matched_cfs,
        tokenizer,
        encoder,
        max_length=max_length,
        batch_size=batch_size,
        device=device,
        drop_truncated_sentences=drop_truncated_sentences,
        amp_dtype=amp_dtype,
        progress_desc="PairDiff counterfactual",
    )
    for example in matched_cfs:
        human_mean = human_means[example.source_passage_id]
        # Keep each paired intervention as a row. Averaging P-light,
        # P-heavy, and G together per source can cancel opposing signals.
        family = example.model_name
        row = family_offsets[family]
        family_matrices[family][row] = cf_means_by_id[example.passage_id] - human_mean
        family_offsets[family] = row + 1

    if any(family_offsets[family] != count for family, count in generator_pair_counts.items()):
        raise ValueError("GIPS pair-difference assembly did not fill every preallocated row")
    return family_matrices


def _make_length_bucketed_batches(
    examples: Sequence[PassageExample],
    batch_size: int,
    seed: int,
    *,
    length_fn: Optional[Any] = None,
) -> list[list[int]]:
    """Build length-bucketed minibatches to cut padding overhead while preserving batch randomness."""
    n = len(examples)
    if n == 0:
        return []
    rng = random.Random(int(seed))
    key_fn = length_fn if length_fn is not None else (lambda ex: len(ex.text))
    sorted_indices = sorted(range(n), key=lambda i: int(key_fn(examples[i])))
    mega_size = max(batch_size * 16, batch_size)
    batches: list[list[int]] = []
    for start in range(0, n, mega_size):
        mega = sorted_indices[start:start + mega_size]
        rng.shuffle(mega)
        for b_start in range(0, len(mega), batch_size):
            batches.append(mega[b_start:b_start + batch_size])
    rng.shuffle(batches)
    return batches


def _num_transformer_layers(encoder: Any) -> int:
    layers = _locate_transformer_layers(encoder)
    if layers is not None:
        return len(layers)
    return int(getattr(getattr(encoder, "config", None), "num_hidden_layers", 0) or 0)


def _stratified_subsample(
    items: Sequence[PassageExample],
    max_examples: Optional[int],
    seed: int,
) -> list[PassageExample]:
    """Deterministically subsample items while preserving H/P/G, generator, and intervention coverage."""
    if max_examples is None or len(items) <= max_examples:
        return list(items)
    if max_examples < 1:
        raise ValueError("max_examples must be positive when set")
    strata: dict[tuple[int, str, str], list[PassageExample]] = {}
    for ex in items:
        key = (int(ex.label), ex.model_name or "human", ex.intervention_type or "unknown")
        strata.setdefault(key, []).append(ex)
    rng = random.Random(int(seed))
    ordered_keys = sorted(strata)
    for k in ordered_keys:
        rng.shuffle(strata[k])
    selected: list[PassageExample] = []
    idx = 0
    while len(selected) < max_examples:
        added = False
        for k in ordered_keys:
            bucket = strata[k]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added = True
                if len(selected) >= max_examples:
                    break
        if not added:
            break
        idx += 1
    return selected


def _mean_layer_content_embeddings(
    examples: Sequence[PassageExample],
    tokenizer: Any,
    encoder: Any,
    *,
    layer_indices: Sequence[int],
    max_length: int,
    batch_size: int,
    device: torch.device,
    drop_truncated_sentences: bool = True,
    amp_dtype: Optional[torch.dtype] = None,
    progress_desc: str = "Encoding layers",
) -> dict[int, dict[str, np.ndarray]]:
    """Extract content-token mean embeddings for multiple hidden states in one encoder pass."""
    unique_layers = sorted({int(i) for i in layer_indices})
    results: dict[int, dict[str, np.ndarray]] = {li: {} for li in unique_layers}
    if not examples or not unique_layers:
        return results

    ordered = sorted(examples, key=lambda ex: len(ex.text), reverse=True)
    encoder.eval()
    accepted_inputs = inspect.signature(encoder.forward).parameters
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in accepted_inputs.values()
    )
    amp_enabled = amp_dtype is not None and device.type == "cuda"
    total_batches = math.ceil(len(ordered) / batch_size)

    with torch.no_grad():
        for start in _progress(range(0, len(ordered), batch_size), desc=progress_desc, total=total_batches, leave=False):
            batch = ordered[start:start + batch_size]
            encoded, offsets = _tokenize_with_offsets(
                tokenizer,
                [example.text for example in batch],
                max_length=max_length,
            )
            model_inputs = {
                name: value.to(device)
                for name, value in encoded.items()
                if name in accepted_inputs or (accepts_kwargs and name in ("input_ids", "attention_mask"))
            }
            if "output_hidden_states" in accepted_inputs or accepts_kwargs:
                model_inputs["output_hidden_states"] = True
            if "use_cache" in accepted_inputs or hasattr(getattr(encoder, "config", None), "use_cache"):
                model_inputs["use_cache"] = False
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                outputs = encoder(**model_inputs)
            hidden_states = getattr(outputs, "hidden_states", None)
            if hidden_states is None:
                raise ValueError("Encoder did not return hidden_states when output_hidden_states=True")
            max_idx = max(unique_layers)
            if len(hidden_states) <= max_idx:
                raise ValueError(
                    f"Requested hidden_state index {max_idx}, but encoder returned only {len(hidden_states)} states"
                )
            content_mask = (offsets[:, :, 1] > offsets[:, :, 0]).to(device=device, dtype=torch.float32)
            counts = content_mask.sum(dim=1).clamp_min(1).unsqueeze(-1)
            for li in unique_layers:
                h_li = hidden_states[li].float()
                sums = (h_li * content_mask.unsqueeze(-1)).sum(dim=1)
                means = (sums / counts).cpu().numpy()
                for example, mean in zip(batch, means):
                    results[li][example.passage_id] = mean
    return results


def extract_layerwise_pair_diff_matrices(
    human_examples: Sequence[PassageExample],
    counterfactual_examples: Sequence[PassageExample],
    tokenizer: Any,
    encoder: Any,
    *,
    layer_indices: Sequence[int],
    batch_size: int,
    max_length: int,
    device: torch.device,
    drop_truncated_sentences: bool = True,
    amp_dtype: Optional[torch.dtype] = None,
) -> dict[int, dict[str, np.ndarray]]:
    """Assemble per-layer, per-generator (cf - human) embedding difference matrices in one pass."""
    unique_layers = sorted({int(i) for i in layer_indices})
    human_by_source = {item.passage_id: item for item in human_examples}
    matched_cfs = [
        item for item in counterfactual_examples
        if item.source_passage_id in human_by_source
    ]
    if not matched_cfs or not human_examples or not unique_layers:
        return {li: {} for li in unique_layers}
    needed_human_ids = {item.source_passage_id for item in matched_cfs}
    needed_humans = [item for item in human_examples if item.passage_id in needed_human_ids]

    human_means = _mean_layer_content_embeddings(
        needed_humans,
        tokenizer,
        encoder,
        layer_indices=unique_layers,
        max_length=max_length,
        batch_size=batch_size,
        device=device,
        drop_truncated_sentences=drop_truncated_sentences,
        amp_dtype=amp_dtype,
        progress_desc="Layerwise PairDiff human",
    )
    cf_means = _mean_layer_content_embeddings(
        matched_cfs,
        tokenizer,
        encoder,
        layer_indices=unique_layers,
        max_length=max_length,
        batch_size=batch_size,
        device=device,
        drop_truncated_sentences=drop_truncated_sentences,
        amp_dtype=amp_dtype,
        progress_desc="Layerwise PairDiff counterfactual",
    )

    generator_pair_counts = dict(Counter(item.model_name for item in matched_cfs))
    by_layer: dict[int, dict[str, np.ndarray]] = {}
    for li in unique_layers:
        hidden_dim = len(next(iter(human_means[li].values())))
        family_matrices = {
            family: np.empty((count, hidden_dim), dtype=np.float32)
            for family, count in generator_pair_counts.items()
        }
        family_offsets = {family: 0 for family in generator_pair_counts}
        for example in matched_cfs:
            family = example.model_name
            row = family_offsets[family]
            family_matrices[family][row] = cf_means[li][example.passage_id] - human_means[li][example.source_passage_id]
            family_offsets[family] = row + 1
        by_layer[li] = family_matrices
    return by_layer


def _validate_orthonormal_basis(basis: np.ndarray, hidden_dim: int, label: str = "basis") -> np.ndarray:
    arr = np.asarray(basis, dtype=np.float32)
    if (
        arr.ndim != 2
        or arr.shape[0] != hidden_dim
        or arr.shape[1] < 1
        or not np.isfinite(arr).all()
        or not np.allclose(arr.T @ arr, np.eye(arr.shape[1]), atol=1e-3, rtol=1e-3)
    ):
        raise ValueError(f"{label} is not a valid orthonormal [{hidden_dim}, r] basis")
    return arr


def _save_layer_bases_npz(path: Path, head_basis: np.ndarray, layer_bases: dict[int, np.ndarray]) -> None:
    payload = {"head": np.asarray(head_basis, dtype=np.float32)}
    for layer_idx, mat in layer_bases.items():
        payload[f"layer_{int(layer_idx)}"] = np.asarray(mat, dtype=np.float32)
    tmp_path = path.with_name(f"{path.name}.tmp.npz")
    np.savez(tmp_path, **payload)
    os.replace(tmp_path, path)


def _load_layer_bases_npz(path: Path, hidden_dim: int) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    with np.load(path) as data:
        if "head" not in data:
            raise ValueError(f"Layer bases archive {path} missing 'head' array")
        head_basis = _validate_orthonormal_basis(data["head"], hidden_dim, label=f"{path}:head")
        rank = head_basis.shape[1]
        layer_bases: dict[int, np.ndarray] = {}
        for key in data.files:
            if key.startswith("layer_"):
                idx = int(key.split("_", 1)[1])
                arr = _validate_orthonormal_basis(data[key], hidden_dim, label=f"{path}:{key}")
                if arr.shape[1] != rank:
                    raise ValueError(f"{path}:{key} rank {arr.shape[1]} != head rank {rank}")
                layer_bases[idx] = arr
    return head_basis, layer_bases


def _save_module_bases_npz(
    path: Path,
    head_basis: np.ndarray,
    module_bases: dict[str, np.ndarray],
    *,
    metadata: Optional[dict[str, Any]] = None,
) -> None:
    payload: dict[str, Any] = {"__head__": np.asarray(head_basis, dtype=np.float32)}
    if metadata is not None:
        payload["__meta_json__"] = np.array(json.dumps(metadata, sort_keys=True))
    for module_key, mat in module_bases.items():
        payload[f"mod::{module_key}"] = np.asarray(mat, dtype=np.float32)
    tmp_path = path.with_name(f"{path.name}.tmp.npz")
    np.savez(tmp_path, **payload)
    os.replace(tmp_path, path)


def _read_module_bases_metadata(path: Path) -> Optional[dict[str, Any]]:
    with np.load(path, allow_pickle=False) as data:
        if "__meta_json__" not in data:
            return None
        raw = data["__meta_json__"].item()
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, dict) else None


def _load_module_bases_npz(
    path: Path,
    hidden_dim: int,
    *,
    module_in_dims: Optional[dict[str, int]] = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with np.load(path) as data:
        if "__head__" not in data:
            raise ValueError(f"Module bases archive {path} missing '__head__' array")
        head_basis = _validate_orthonormal_basis(data["__head__"], hidden_dim, label=f"{path}:__head__")
        rank = head_basis.shape[1]
        module_bases: dict[str, np.ndarray] = {}
        for key in data.files:
            if key.startswith("mod::"):
                module_key = key[len("mod::"):]
                exp_dim = module_in_dims.get(module_key, hidden_dim) if module_in_dims else hidden_dim
                arr = _validate_orthonormal_basis(data[key], exp_dim, label=f"{path}:{key}")
                if arr.shape[1] != rank:
                    raise ValueError(f"{path}:{key} rank {arr.shape[1]} != head rank {rank}")
                module_bases[module_key] = arr
    return head_basis, module_bases


def _mean_module_input_and_head_embeddings(
    examples: Sequence[PassageExample],
    tokenizer: Any,
    encoder: Any,
    *,
    target_modules: dict[str, tuple[int, str, torch.nn.Module]],
    head_layer_index: int,
    max_length: int,
    batch_size: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
    progress_desc: str = "Module-aligned PairDiff",
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """Capture true per-module inputs (via forward pre-hooks) and head hidden state in one pass."""
    head_results: dict[str, np.ndarray] = {}
    mod_results: dict[str, dict[str, np.ndarray]] = {mk: {} for mk in target_modules}
    if not examples or not target_modules:
        return head_results, mod_results

    ordered = sorted(examples, key=lambda ex: len(ex.text), reverse=True)
    encoder.eval()
    accepted_inputs = inspect.signature(encoder.forward).parameters
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in accepted_inputs.values()
    )
    amp_enabled = amp_dtype is not None and device.type == "cuda"
    total_batches = math.ceil(len(ordered) / batch_size)
    batch_state: dict[str, Any] = {"mask": None, "counts": None, "captured": {}}

    def _make_pre_hook(mkey: str):
        def _hook(_mod: Any, args: tuple[Any, ...]) -> None:
            mask_3d = batch_state["mask"]
            counts = batch_state["counts"]
            if mask_3d is None or counts is None or not args:
                return
            inp = args[0]
            if isinstance(inp, torch.Tensor) and inp.dim() == 3 and inp.shape[:2] == mask_3d.shape[:2]:
                sums = (inp.detach().float() * mask_3d).sum(dim=1)
                batch_state["captured"][mkey] = (sums / counts).cpu().numpy()
        return _hook

    handles = [mod.register_forward_pre_hook(_make_pre_hook(mk)) for mk, (_, _, mod) in target_modules.items()]
    try:
        with torch.no_grad():
            for start in _progress(range(0, len(ordered), batch_size), desc=progress_desc, total=total_batches, leave=False):
                batch = ordered[start:start + batch_size]
                encoded, offsets = _tokenize_with_offsets(
                    tokenizer,
                    [example.text for example in batch],
                    max_length=max_length,
                )
                model_inputs = {
                    name: value.to(device)
                    for name, value in encoded.items()
                    if name in accepted_inputs or (accepts_kwargs and name in ("input_ids", "attention_mask"))
                }
                if "output_hidden_states" in accepted_inputs or accepts_kwargs:
                    model_inputs["output_hidden_states"] = True
                if "use_cache" in accepted_inputs or hasattr(getattr(encoder, "config", None), "use_cache"):
                    model_inputs["use_cache"] = False

                content_mask = (offsets[:, :, 1] > offsets[:, :, 0]).to(device=device, dtype=torch.float32)
                counts = content_mask.sum(dim=1).clamp_min(1).unsqueeze(-1)
                batch_state["mask"] = content_mask.unsqueeze(-1)
                batch_state["counts"] = counts
                batch_state["captured"].clear()

                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    outputs = encoder(**model_inputs)

                hidden_states = getattr(outputs, "hidden_states", None)
                if hidden_states is None or len(hidden_states) <= int(head_layer_index):
                    raise ValueError(
                        f"Encoder did not return hidden_states[{head_layer_index}] during module-aligned GIPS extraction"
                    )
                h_head = hidden_states[int(head_layer_index)].float()
                head_means = ((h_head * batch_state["mask"]).sum(dim=1) / counts).cpu().numpy()
                for example, mean in zip(batch, head_means):
                    head_results[example.passage_id] = mean
                for mk, means in batch_state["captured"].items():
                    for example, mean in zip(batch, means):
                        mod_results[mk][example.passage_id] = mean
                batch_state["captured"].clear()
    finally:
        for h in handles:
            h.remove()

    return head_results, mod_results


def _build_module_aligned_gips_bases(
    examples: dict[str, list[PassageExample]],
    tokenizer: Any,
    encoder: Any,
    *,
    num_adapt_layers: int,
    head_layer_index: int,
    hidden_dim: int,
    rank: int,
    minimum_generator_families: int,
    batch_size: int,
    max_length: int,
    device: torch.device,
    center: bool = False,
    directional: bool = False,
    amp_dtype: Optional[torch.dtype] = None,
    prefix_reader: Optional[PrefixSplitReader] = None,
    suffix_runner: Optional[SuffixBackboneRunner] = None,
) -> Optional[tuple[np.ndarray, dict[str, np.ndarray], int, dict[str, int], dict[str, Any]]]:
    """Compute true module-input-aligned GIPS bases via forward pre-hooks; return None if no target modules exist."""
    target_modules = locate_target_linear_modules(
        encoder,
        num_layers=num_adapt_layers,
        required_in_features=hidden_dim,
        min_out_features=1,
    )
    if not target_modules:
        return None
    human_examples = [item for item in examples["train"] if item.label == LABELS["H"]]
    counterfactuals = [item for item in examples["train"] if item.label in (LABELS["P"], LABELS["G"])]
    human_by_source = {item.passage_id: item for item in human_examples}
    matched_cfs = [item for item in counterfactuals if item.source_passage_id in human_by_source]
    if not matched_cfs or not human_examples:
        return None
    needed_human_ids = {item.source_passage_id for item in matched_cfs}
    needed_humans = [item for item in human_examples if item.passage_id in needed_human_ids]

    if prefix_reader is not None and suffix_runner is not None:
        h_head, h_mods = extract_cached_module_and_head_means(
            needed_humans,
            suffix_runner,
            prefix_reader,
            target_modules=target_modules,
            batch_size=batch_size,
            device=device,
            amp_dtype=amp_dtype,
            progress_fn=_progress,
        )
        cf_head, cf_mods = extract_cached_module_and_head_means(
            matched_cfs,
            suffix_runner,
            prefix_reader,
            target_modules=target_modules,
            batch_size=batch_size,
            device=device,
            amp_dtype=amp_dtype,
            progress_fn=_progress,
        )
    else:
        h_head, h_mods = _mean_module_input_and_head_embeddings(
            needed_humans,
            tokenizer,
            encoder,
            target_modules=target_modules,
            head_layer_index=head_layer_index,
            max_length=max_length,
            batch_size=batch_size,
            device=device,
            amp_dtype=amp_dtype,
            progress_desc="Module-aligned PairDiff human",
        )
        cf_head, cf_mods = _mean_module_input_and_head_embeddings(
            matched_cfs,
            tokenizer,
            encoder,
            target_modules=target_modules,
            head_layer_index=head_layer_index,
            max_length=max_length,
            batch_size=batch_size,
            device=device,
            amp_dtype=amp_dtype,
            progress_desc="Module-aligned PairDiff cf",
        )
    # Verify all target modules actually captured 3D embeddings; otherwise fall back to hidden-state layerwise GIPS
    active_modules = [
        mk for mk in sorted(target_modules)
        if len(h_mods.get(mk, {})) == len(needed_humans) and len(cf_mods.get(mk, {})) == len(matched_cfs)
    ]
    if not active_modules:
        return None

    generator_pair_counts = dict(Counter(item.model_name for item in matched_cfs))
    if len(generator_pair_counts) < minimum_generator_families:
        raise ValueError(
            f"GIPS needs at least {minimum_generator_families} distinct training generator models; "
            f"found {sorted(generator_pair_counts)}."
        )
    effective_rank = min(rank, hidden_dim, *generator_pair_counts.values())
    if effective_rank < 1:
        raise ValueError("No paired human/counterfactual training vectors are available for GIPS")

    def _assemble_mats(h_map: dict[str, np.ndarray], cf_map: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        mats = {
            fam: np.empty((cnt, hidden_dim), dtype=np.float32)
            for fam, cnt in generator_pair_counts.items()
        }
        offsets_map = {fam: 0 for fam in generator_pair_counts}
        for ex in matched_cfs:
            fam = ex.model_name
            r = offsets_map[fam]
            mats[fam][r] = cf_map[ex.passage_id] - h_map[ex.source_passage_id]
            offsets_map[fam] = r + 1
        return mats

    head_mats = _assemble_mats(h_head, cf_head)
    head_basis = _validate_orthonormal_basis(
        compute_consensus_subspace(head_mats, rank=effective_rank, center=center, directional=directional),
        hidden_dim,
        label="head",
    )
    head_geom = analyze_subspace_geometry(
        head_mats, head_basis, rank=effective_rank, center=center, directional=directional, n_random_trials=10
    )

    module_bases: dict[str, np.ndarray] = {}
    module_geoms: dict[str, Any] = {}
    for mk in active_modules:
        mats = _assemble_mats(h_mods[mk], cf_mods[mk])
        mb = _validate_orthonormal_basis(
            compute_consensus_subspace(mats, rank=effective_rank, center=center, directional=directional),
            hidden_dim,
            label=mk,
        )
        module_bases[mk] = mb
        module_geoms[mk] = analyze_subspace_geometry(
            mats, mb, rank=effective_rank, center=center, directional=directional, n_random_trials=0
        )

    return head_basis, module_bases, effective_rank, generator_pair_counts, {
        "layer_aligned_gips": True,
        "module_input_aligned_gips": True,
        "directional_gips": bool(directional),
        "head_layer_index": int(head_layer_index),
        "head": head_geom,
        "per_module": module_geoms,
    }


def _build_layerwise_gips_bases(
    examples: dict[str, list[PassageExample]],
    tokenizer: Any,
    encoder: Any,
    *,
    layer_indices: Sequence[int],
    head_layer_index: int,
    rank: int,
    minimum_generator_families: int,
    batch_size: int,
    max_length: int,
    device: torch.device,
    center: bool = False,
    drop_truncated_sentences: bool = True,
    amp_dtype: Optional[torch.dtype] = None,
) -> tuple[np.ndarray, dict[int, np.ndarray], int, dict[str, int], dict[str, Any]]:
    human_examples = [item for item in examples["train"] if item.label == LABELS["H"]]
    counterfactuals = [item for item in examples["train"] if item.label in (LABELS["P"], LABELS["G"])]
    all_layers = sorted(set(int(i) for i in layer_indices) | {int(head_layer_index)})
    by_layer = extract_layerwise_pair_diff_matrices(
        human_examples,
        counterfactuals,
        tokenizer,
        encoder,
        layer_indices=all_layers,
        batch_size=batch_size,
        max_length=max_length,
        device=device,
        drop_truncated_sentences=drop_truncated_sentences,
        amp_dtype=amp_dtype,
    )
    head_mats = by_layer[int(head_layer_index)]
    generator_pair_counts = {family: int(mat.shape[0]) for family, mat in head_mats.items()}
    if len(head_mats) < minimum_generator_families:
        raise ValueError(
            f"GIPS needs at least {minimum_generator_families} distinct training generator models; "
            f"found {sorted(head_mats)}."
        )
    hidden_dim = next(iter(head_mats.values())).shape[1]
    effective_rank = min(rank, hidden_dim, *(mat.shape[0] for mat in head_mats.values()))
    if effective_rank < 1:
        raise ValueError("No paired human/counterfactual training vectors are available for GIPS")

    layer_bases: dict[int, np.ndarray] = {}
    layer_geometries: dict[str, Any] = {}
    for li in all_layers:
        mats = by_layer[li]
        basis = compute_consensus_subspace(mats, rank=effective_rank, center=center)
        basis = _validate_orthonormal_basis(basis, hidden_dim, label=f"layer_{li}")
        layer_geometries[str(li)] = analyze_subspace_geometry(mats, basis, rank=effective_rank, center=center)
        if li in layer_indices:
            layer_bases[li] = basis
        if li == int(head_layer_index):
            head_basis = basis
    return head_basis, layer_bases, effective_rank, generator_pair_counts, {
        "layer_aligned_gips": True,
        "head_layer_index": int(head_layer_index),
        "per_layer": layer_geometries,
    }


def _build_gips_basis(
    examples: dict[str, list[PassageExample]],
    tokenizer: Any,
    encoder: Any,
    *,
    rank: int,
    minimum_generator_families: int,
    batch_size: int,
    max_length: int,
    device: torch.device,
    center: bool = False,
    drop_truncated_sentences: bool = True,
    amp_dtype: Optional[torch.dtype] = None,
) -> tuple[np.ndarray, int, dict[str, int], dict[str, Any]]:
    human_examples = [item for item in examples["train"] if item.label == LABELS["H"]]
    counterfactuals = [item for item in examples["train"] if item.label in (LABELS["P"], LABELS["G"])]
    family_matrices = extract_pair_diff_matrices(
        human_examples,
        counterfactuals,
        tokenizer,
        encoder,
        batch_size=batch_size,
        max_length=max_length,
        device=device,
        drop_truncated_sentences=drop_truncated_sentences,
        amp_dtype=amp_dtype,
    )
    generator_pair_counts = {family: int(mat.shape[0]) for family, mat in family_matrices.items()}
    if len(family_matrices) < minimum_generator_families:
        raise ValueError(
            f"GIPS needs at least {minimum_generator_families} distinct training generator models; "
            f"found {sorted(family_matrices)}. Generate train P/G with multiple model IDs or lower the explicit minimum."
        )

    hidden_dim = next(iter(family_matrices.values())).shape[1]
    effective_rank = min(rank, hidden_dim, *(matrix.shape[0] for matrix in family_matrices.values()))
    if effective_rank < 1:
        raise ValueError("No paired human/counterfactual training vectors are available for GIPS")
    basis = compute_consensus_subspace(family_matrices, rank=effective_rank, center=center)
    if basis.shape != (hidden_dim, effective_rank) or not np.isfinite(basis).all():
        raise ValueError("Computed GIPS basis has invalid shape or non-finite values")
    gram = basis.T @ basis
    if not np.allclose(gram, np.eye(effective_rank), atol=1e-3, rtol=1e-3):
        raise ValueError("Computed GIPS basis is not orthonormal")
    geometry = analyze_subspace_geometry(family_matrices, basis, rank=effective_rank, center=center)
    return basis.astype(np.float32), effective_rank, generator_pair_counts, geometry


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    tmp_path = path.with_name(f"{path.name}.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _atomic_json_write(payload: dict[str, Any], path: Path) -> None:
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def _extract_encoder_adapter_state(encoder: Any, injected_modules: Sequence[str]) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu().clone()
        for name, param in encoder.state_dict().items()
        if any(mod_name in name for mod_name in injected_modules)
        or ".A_gips" in name or ".Q_gips" in name or ".A" in name or ".B" in name or ".magnitude" in name
    }


def _build_frozen_feature_cache(
    examples: Sequence[PassageExample],
    tokenizer: Any,
    encoder: Any,
    *,
    max_length: int,
    batch_size: int,
    device: torch.device,
    drop_truncated_sentences: bool,
    amp_dtype: Optional[torch.dtype] = None,
    progress_desc: str = "Caching features",
) -> tuple[list[tuple[torch.Tensor, list[tuple[int, int]], torch.Tensor, list[int]]], int]:
    """Encode frozen backbone outputs once per split using length-sorted batches for minimal padding."""
    cached: list[Optional[tuple[torch.Tensor, list[tuple[int, int]], torch.Tensor, list[int]]]] = [None] * len(examples)
    sorted_indices = sorted(range(len(examples)), key=lambda i: len(examples[i].text), reverse=True)
    truncated_count = 0
    encoder.eval()
    total_batches = math.ceil(len(sorted_indices) / batch_size) if sorted_indices else 0
    with torch.no_grad():
        for start in _progress(range(0, len(sorted_indices), batch_size), desc=progress_desc, total=total_batches, leave=False):
            batch_orig_indices = sorted_indices[start:start + batch_size]
            batch = [examples[i] for i in batch_orig_indices]
            embeddings, spans, labels, _, _ = _encode_batch(
                batch,
                tokenizer,
                encoder,
                max_length=max_length,
                device=device,
                include_labels=True,
                require_encoder_grad=False,
                drop_truncated_sentences=drop_truncated_sentences,
                amp_dtype=amp_dtype,
            )
            assert labels is not None
            for row, (orig_idx, example) in enumerate(zip(batch_orig_indices, batch)):
                row_spans = spans[row]
                if len(row_spans) < len(example.sentences):
                    truncated_count += 1
                max_end = max(end for _, end in row_spans)
                emb_fp16 = embeddings[row, :max_end, :].detach().to(dtype=torch.float16, device="cpu")
                row_labels = labels[row, :len(row_spans)].detach().cpu()
                row_sent_lens = [len(s) for s in example.sentences[:len(row_spans)]]
                cached[orig_idx] = (emb_fp16, row_spans, row_labels, row_sent_lens)
    return [item for item in cached if item is not None], truncated_count


def _collate_cached_batch(
    items: Sequence[tuple[torch.Tensor, list[tuple[int, int]], torch.Tensor, list[int]]],
    device: torch.device,
) -> tuple[torch.Tensor, list[list[tuple[int, int]]], torch.Tensor, torch.Tensor, list[list[int]]]:
    max_tokens = max(item[0].size(0) for item in items)
    hidden_dim = int(items[0][0].size(1))
    max_sentences = max(len(item[1]) for item in items)
    embeddings = torch.zeros((len(items), max_tokens, hidden_dim), dtype=torch.float32, device=device)
    labels = torch.zeros((len(items), max_sentences), dtype=torch.long, device=device)
    mask = torch.zeros((len(items), max_sentences), dtype=torch.bool, device=device)
    spans_batch: list[list[tuple[int, int]]] = []
    sent_lens_batch: list[list[int]] = []
    for row, (emb_fp16, row_spans, row_labels, row_sent_lens) in enumerate(items):
        tok_len = int(emb_fp16.size(0))
        sent_len = len(row_spans)
        embeddings[row, :tok_len, :] = emb_fp16.to(device=device, dtype=torch.float32)
        labels[row, :sent_len] = row_labels.to(device=device, dtype=torch.long)
        mask[row, :sent_len] = True
        spans_batch.append(row_spans)
        sent_lens_batch.append(row_sent_lens)
    return embeddings, spans_batch, labels, mask, sent_lens_batch


def _build_adamw_optimizer(
    detector: GIPSDoRADetector,
    encoder: Any,
    *,
    use_backbone_adapters: bool,
    learning_rate: float,
    head_lr: Optional[float],
    weight_decay: float,
) -> tuple[torch.optim.Optimizer, list[torch.nn.Parameter], float]:
    """Partition parameters into adapter/emission/CRF vs sentence head LRs with strict no-decay rules."""
    resolved_head_lr = float(head_lr) if head_lr is not None else float(learning_rate)
    detector_mods = dict(detector.named_modules())
    encoder_mods = dict(encoder.named_modules()) if use_backbone_adapters else {}
    trainable_params: list[torch.nn.Parameter] = []
    seen_ids: set[int] = set()
    buckets: dict[tuple[str, float, float], list[torch.nn.Parameter]] = {
        ("adapter", float(learning_rate), float(weight_decay)): [],
        ("adapter_nodecay", float(learning_rate), 0.0): [],
        ("head", resolved_head_lr, float(weight_decay)): [],
        ("head_nodecay", resolved_head_lr, 0.0): [],
    }

    def _add_named_params(root: Any, mods_map: dict[str, Any], is_detector: bool) -> None:
        for full_name, param in root.named_parameters():
            if not param.requires_grad:
                continue
            pid = id(param)
            if pid in seen_ids:
                raise AssertionError(f"Duplicate trainable parameter encountered: {full_name}")
            seen_ids.add(pid)
            trainable_params.append(param)

            parent_name = full_name.rsplit(".", 1)[0] if "." in full_name else ""
            parent_mod = mods_map.get(parent_name)
            is_norm = isinstance(parent_mod, torch.nn.LayerNorm) or (
                parent_mod is not None and "norm" in parent_mod.__class__.__name__.lower()
            )
            is_crf = is_detector and (full_name.startswith("crf.") or ".crf." in full_name)
            no_decay = is_crf or is_norm or full_name.endswith(".bias") or param.ndim < 2
            is_head = is_detector and (
                full_name.startswith("sentence_pooler.") or full_name.startswith("sentence_transformer.")
            )
            lr_val = resolved_head_lr if is_head else float(learning_rate)
            wd_val = 0.0 if no_decay else float(weight_decay)
            b_prefix = "head" if is_head else "adapter"
            b_key = (f"{b_prefix}_nodecay" if no_decay else b_prefix, lr_val, wd_val)
            buckets[b_key].append(param)

    _add_named_params(detector, detector_mods, is_detector=True)
    if use_backbone_adapters:
        _add_named_params(encoder, encoder_mods, is_detector=False)

    param_groups = [
        {"params": plist, "lr": lr_val, "weight_decay": wd_val, "group_name": gname}
        for (gname, lr_val, wd_val), plist in buckets.items()
        if plist
    ]
    total_grouped = sum(len(g["params"]) for g in param_groups)
    assert total_grouped == len(trainable_params), (
        f"Optimizer parameter count mismatch ({total_grouped} != {len(trainable_params)})"
    )
    optimizer = torch.optim.AdamW(param_groups)
    return optimizer, trainable_params, resolved_head_lr


def _evaluate(
    detector: GIPSDoRADetector,
    examples: Sequence[PassageExample],
    tokenizer: Any,
    encoder: Any,
    *,
    batch_size: int,
    max_length: int,
    device: torch.device,
    drop_truncated_sentences: bool = True,
    cached_items: Optional[Sequence[tuple[torch.Tensor, list[tuple[int, int]], torch.Tensor, list[int]]]] = None,
    prefix_reader: Optional[PrefixSplitReader] = None,
    suffix_runner: Optional[SuffixBackboneRunner] = None,
    amp_dtype: Optional[torch.dtype] = None,
    progress_desc: str = "Evaluating",
) -> tuple[dict[str, Any], int]:
    confusion = np.zeros((3, 3), dtype=np.int64)
    truncated_count = 0
    detector.eval()
    encoder.eval()
    amp_enabled = amp_dtype is not None and device.type == "cuda"
    with torch.no_grad():
        if cached_items is not None:
            total_batches = math.ceil(len(examples) / batch_size) if examples else 0
            for start in _progress(range(0, len(examples), batch_size), desc=progress_desc, total=total_batches, leave=False):
                embeddings, spans, labels, mask, sent_lens = _collate_cached_batch(
                    cached_items[start:start + batch_size], device
                )
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    output = detector(embeddings, spans, labels=labels, mask=mask, sentence_lengths=sent_lens)
                for row, predictions in enumerate(output.predictions):
                    gold = labels[row, :len(predictions)].tolist()
                    for target, prediction in zip(gold, predictions):
                        confusion[target, prediction] += 1
        elif prefix_reader is not None and suffix_runner is not None:
            ordered = sorted(examples, key=lambda ex: prefix_reader.token_length_of(ex.passage_id), reverse=True)
            total_batches = math.ceil(len(ordered) / batch_size) if ordered else 0
            for start in _progress(range(0, len(ordered), batch_size), desc=progress_desc, total=total_batches, leave=False):
                batch = ordered[start:start + batch_size]
                cached_h, lengths, spans, labels, mask, sent_lens, trunc_flags, _ = prefix_reader.fetch_batch(batch, device)
                truncated_count += sum(1 for fl in trunc_flags if fl)
                embeddings = suffix_runner.forward_suffix(cached_h, lengths, require_grad=False, amp_dtype=amp_dtype)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    output = detector(embeddings, spans, labels=labels, mask=mask, sentence_lengths=sent_lens)
                for row, predictions in enumerate(output.predictions):
                    gold = labels[row, :len(predictions)].tolist()
                    for target, prediction in zip(gold, predictions):
                        confusion[target, prediction] += 1
        else:
            ordered = sorted(examples, key=lambda ex: len(ex.text), reverse=True)
            total_batches = math.ceil(len(ordered) / batch_size) if ordered else 0
            for start in _progress(range(0, len(ordered), batch_size), desc=progress_desc, total=total_batches, leave=False):
                batch = ordered[start:start + batch_size]
                embeddings, spans, labels, mask, _ = _encode_batch(
                    batch,
                    tokenizer,
                    encoder,
                    max_length=max_length,
                    device=device,
                    include_labels=True,
                    drop_truncated_sentences=drop_truncated_sentences,
                    amp_dtype=amp_dtype,
                )
                sent_lens = [[len(s) for s in ex.sentences[:len(row_spans)]] for ex, row_spans in zip(batch, spans)]
                for ex, row_spans in zip(batch, spans):
                    if len(row_spans) < len(ex.sentences):
                        truncated_count += 1
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    output = detector(embeddings, spans, labels=labels, mask=mask, sentence_lengths=sent_lens)
                for row, predictions in enumerate(output.predictions):
                    gold = labels[row, :len(predictions)].tolist()
                    for target, prediction in zip(gold, predictions):
                        confusion[target, prediction] += 1
    total = int(confusion.sum())
    accuracy = float(confusion.trace() / total) if total else 0.0
    per_class = {}
    f1_values = []
    for label, name in LABEL_NAMES.items():
        tp = int(confusion[label, label])
        fp = int(confusion[:, label].sum() - tp)
        fn = int(confusion[label, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        f1_values.append(f1)
        per_class[name] = {
            "support": int(confusion[label, :].sum()),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return {
        "sentence_count": total,
        "accuracy": accuracy,
        "macro_f1": float(np.mean(f1_values)),
        "confusion_matrix": confusion.tolist(),
        "per_class": per_class,
    }, truncated_count


def _compute_class_weights(train_examples: Sequence[PassageExample]) -> dict[int, float]:
    counts: Counter = Counter()
    for item in train_examples:
        labels = item.sentence_labels or (item.label,) * len(item.sentences)
        for lbl in labels:
            counts[int(lbl)] += 1
    total = sum(counts.values())
    num_classes = max(1, len(counts))
    return {
        lbl: float(total / (num_classes * cnt)) if cnt > 0 else 1.0
        for lbl, cnt in counts.items()
    }


def _example_weight(example: PassageExample, class_weights: dict[int, float]) -> float:
    labels = example.sentence_labels or (example.label,) * len(example.sentences)
    if not labels:
        return 1.0
    return float(sum(class_weights.get(int(lbl), 1.0) for lbl in labels) / len(labels))


def train_gips_dora(
    *,
    human_splits_dir: Path,
    counterfactual_files: Sequence[Path],
    hybrid_files: Sequence[Path] = (),
    train_generator_models: Optional[Sequence[str]] = None,
    test_generator_models: Optional[Sequence[str]] = None,
    encoder_model: str,
    output_dir: Path,
    rank: int = 16,
    batch_size: int = 4,
    epochs: int = 10,
    learning_rate: float = 2e-4,
    max_length: int = 512,
    patience: int = 3,
    seed: int = 42,
    device_name: str = "auto",
    minimum_generator_families: int = 2,
    evaluate_test: bool = True,
    center_gips: bool = False,
    adapt_backbone_layers: int = 0,
    balance_classes: bool = False,
    adapter_mode: str = "gips_dora",
    resume: bool = False,
    cache_frozen_features: bool = False,
    drop_truncated_sentences: bool = True,
    gips_basis_path: Optional[Path] = None,
    amp_mode: str = "auto",
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    lr_scheduler: str = "cosine",
    grad_accum_steps: int = 1,
    gips_reg_lambda: float = 0.1,
    layer_aligned_gips: bool = True,
    gips_layer_bases_path: Optional[Path] = None,
    gips_module_bases_path: Optional[Path] = None,
    quantization: str = "none",
    max_train_examples: Optional[int] = None,
    max_dev_examples: Optional[int] = None,
    max_test_examples: Optional[int] = None,
    directional_gips: bool = False,
    head_lr: Optional[float] = None,
    eval_batch_size: Optional[int] = None,
    min_epochs: int = 1,
    anchor_schedule: str = "constant",
    anchor_min_ratio: float = 0.1,
    anchor_warmup_ratio: float = 0.2,
    sent_nhead: Optional[int | str] = None,
    sent_norm_first: bool = False,
    prefix_cache_dir: Optional[Path] = None,
    cleanup_latest_on_complete: bool = False,
) -> dict[str, Any]:
    """Train an H/P/G sentence detector using a caller-selected encoder and optional GIPS-DoRA."""
    if adapter_mode not in VALID_ADAPTER_MODES:
        raise ValueError(f"Unsupported adapter_mode {adapter_mode!r}; expected one of {VALID_ADAPTER_MODES}")
    if quantization not in VALID_QUANTIZATIONS:
        raise ValueError(f"Unsupported quantization {quantization!r}; expected one of {VALID_QUANTIZATIONS}")
    if batch_size < 1 or epochs < 1 or max_length < 8 or patience < 1 or grad_accum_steps < 1 or min_epochs < 1:
        raise ValueError("batch_size, epochs, min_epochs, patience, grad_accum_steps must be positive and max_length at least 8")
    if learning_rate <= 0 or minimum_generator_families < 1 or gips_reg_lambda < 0:
        raise ValueError("learning_rate and minimum_generator_families must be positive and gips_reg_lambda >= 0")
    if head_lr is not None and head_lr <= 0:
        raise ValueError("head_lr must be positive when specified")
    if lr_scheduler not in VALID_LR_SCHEDULERS:
        raise ValueError(f"Unsupported lr_scheduler {lr_scheduler!r}; expected one of {VALID_LR_SCHEDULERS}")
    if anchor_schedule not in ("constant", "cosine"):
        raise ValueError(f"Unsupported anchor_schedule {anchor_schedule!r}; expected 'constant' or 'cosine'")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    _enable_cuda_fast_math(device)
    amp_dtype = _resolve_amp_dtype(device, amp_mode)
    resolved_eval_bs = int(eval_batch_size) if eval_batch_size is not None else int(batch_size)

    examples, data_manifest = load_split_examples(
        human_splits_dir,
        counterfactual_files,
        hybrid_files=hybrid_files,
        evaluate_test=evaluate_test,
        train_generator_models=train_generator_models,
        test_generator_models=test_generator_models,
    )
    if max_train_examples is not None:
        examples["train"] = _stratified_subsample(examples["train"], max_train_examples, seed)
    if max_dev_examples is not None:
        examples["dev"] = _stratified_subsample(examples["dev"], max_dev_examples, seed + 1)
    if evaluate_test and max_test_examples is not None:
        examples["test"] = _stratified_subsample(examples["test"], max_test_examples, seed + 2)
    if any(v is not None for v in (max_train_examples, max_dev_examples, max_test_examples)):
        data_manifest["subsampled_counts"] = {sp: len(rows) for sp, rows in examples.items()}

    tokenizer, encoder = load_hf_tokenizer_and_backbone(
        encoder_model,
        device=device,
        quantization=quantization,
    )
    hidden_dim_value = getattr(encoder.config, "hidden_size", None)
    if hidden_dim_value is None:
        hidden_dim_value = getattr(encoder.config, "d_model", None)
    if hidden_dim_value is None:
        raise ValueError("The selected encoder config must expose hidden_size or d_model")
    hidden_dim = int(hidden_dim_value)
    max_length = resolve_effective_max_length(encoder.config, max_length)
    resolved_sent_nhead = resolve_sent_nhead(hidden_dim, sent_nhead)
    resolved_head_lr = float(head_lr) if head_lr is not None else float(learning_rate)

    needs_gips = adapter_mode in ("gips_dora", "gips_dora_soft")
    num_enc_layers = _num_transformer_layers(encoder)
    target_layer_indices: list[int] = (
        list(range(max(0, num_enc_layers - adapt_backbone_layers), num_enc_layers))
        if (needs_gips and layer_aligned_gips and adapt_backbone_layers > 0 and num_enc_layers > 0)
        else []
    )

    fp_hasher = hashlib.sha256()
    for ex in sorted(examples["train"], key=lambda item: (item.passage_id, item.model_name, int(item.label))):
        text_sha = hashlib.sha256(ex.text.encode("utf-8")).hexdigest()[:16]
        fp_hasher.update(
            f"{ex.passage_id}|{ex.source_passage_id}|{ex.model_name}|{int(ex.label)}|{ex.sentence_labels}|{text_sha}\n".encode("utf-8")
        )
    train_pair_fingerprint = fp_hasher.hexdigest()[:16]

    output_dir.mkdir(parents=True, exist_ok=True)
    basis_path = output_dir / "gips_basis.npy"
    layer_bases_path = output_dir / "gips_layer_bases.npz"
    module_bases_path = output_dir / "gips_module_bases.npz"
    best_ckpt_path = output_dir / "checkpoint.pt"
    latest_ckpt_path = output_dir / "latest_checkpoint.pt"

    # Build/load NVMe split-backbone prefix cache BEFORE injecting suffix adapters
    prefix_train_reader: Optional[PrefixSplitReader] = None
    prefix_dev_reader: Optional[PrefixSplitReader] = None
    prefix_test_reader: Optional[PrefixSplitReader] = None
    suffix_runner: Optional[SuffixBackboneRunner] = None
    prefix_probe: Optional[BoundaryProbeInfo] = None
    prefix_parity_report: Optional[Dict[str, Any]] = None
    use_prefix_cache = bool(prefix_cache_dir is not None and adapt_backbone_layers > 0 and num_enc_layers > adapt_backbone_layers)

    try:
        if use_prefix_cache:
            assert prefix_cache_dir is not None
            prefix_parity_report = verify_split_backbone_parity(
                encoder,
                tokenizer,
                adapt_backbone_layers=adapt_backbone_layers,
                device=device,
                amp_dtype=amp_dtype,
                tokenize_fn=lambda tok, txts, ml: _tokenize_with_offsets(tok, txts, max_length=ml),
                max_length=max_length,
            )
            prefix_train_reader, prefix_probe, train_cache_info = ensure_split_prefix_cache(
                cache_root=Path(prefix_cache_dir),
                split_name="train",
                examples=examples["train"],
                tokenizer=tokenizer,
                encoder=encoder,
                encoder_model=encoder_model,
                quantization=quantization,
                adapt_backbone_layers=adapt_backbone_layers,
                max_length=max_length,
                batch_size=resolved_eval_bs,
                device=device,
                drop_truncated_sentences=drop_truncated_sentences,
                amp_dtype=amp_dtype,
                tokenize_fn=lambda tok, txts, ml: _tokenize_with_offsets(tok, txts, max_length=ml),
                span_fn=_sentence_char_spans,
                progress_fn=_progress,
            )
            prefix_dev_reader, _, dev_cache_info = ensure_split_prefix_cache(
                cache_root=Path(prefix_cache_dir),
                split_name="dev",
                examples=examples["dev"],
                tokenizer=tokenizer,
                encoder=encoder,
                encoder_model=encoder_model,
                quantization=quantization,
                adapt_backbone_layers=adapt_backbone_layers,
                max_length=max_length,
                batch_size=resolved_eval_bs,
                device=device,
                drop_truncated_sentences=drop_truncated_sentences,
                amp_dtype=amp_dtype,
                tokenize_fn=lambda tok, txts, ml: _tokenize_with_offsets(tok, txts, max_length=ml),
                span_fn=_sentence_char_spans,
                progress_fn=_progress,
            )
            if evaluate_test and examples.get("test"):
                prefix_test_reader, _, _ = ensure_split_prefix_cache(
                    cache_root=Path(prefix_cache_dir),
                    split_name="test",
                    examples=examples["test"],
                    tokenizer=tokenizer,
                    encoder=encoder,
                    encoder_model=encoder_model,
                    quantization=quantization,
                    adapt_backbone_layers=adapt_backbone_layers,
                    max_length=max_length,
                    batch_size=resolved_eval_bs,
                    device=device,
                    drop_truncated_sentences=drop_truncated_sentences,
                    amp_dtype=amp_dtype,
                    tokenize_fn=lambda tok, txts, ml: _tokenize_with_offsets(tok, txts, max_length=ml),
                    span_fn=_sentence_char_spans,
                    progress_fn=_progress,
                )
            suffix_runner = SuffixBackboneRunner(
                encoder,
                prefix_probe,
                adapt_backbone_layers=adapt_backbone_layers,
            )
            logger.info(
                "NVMe prefix cache ready (boundary=%s, parity_max_diff=%.2e, train=%s, dev=%s)",
                prefix_probe.boundary_dtype,
                prefix_parity_report["max_abs_diff"],
                train_cache_info.get("cache_hit"),
                dev_cache_info.get("cache_hit"),
            )

        sig_payload = {
            "encoder_model": encoder_model,
            "hidden_dim": int(hidden_dim),
            "requested_rank": int(rank),
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate),
            "head_lr": float(resolved_head_lr),
            "weight_decay": float(weight_decay),
            "warmup_ratio": float(warmup_ratio),
            "lr_scheduler": lr_scheduler,
            "grad_accum_steps": int(grad_accum_steps),
            "amp_mode": amp_mode,
            "max_length": int(max_length),
            "seed": int(seed),
            "center_gips": bool(center_gips),
            "directional_gips": bool(directional_gips),
            "adapt_backbone_layers": int(adapt_backbone_layers),
            "balance_classes": bool(balance_classes),
            "adapter_mode": adapter_mode,
            "quantization": quantization,
            "gips_reg_lambda": float(gips_reg_lambda),
            "anchor_schedule": anchor_schedule,
            "anchor_min_ratio": float(anchor_min_ratio),
            "anchor_warmup_ratio": float(anchor_warmup_ratio),
            "layer_aligned_gips": bool(layer_aligned_gips),
            "sent_nhead": int(resolved_sent_nhead),
            "sent_norm_first": bool(sent_norm_first),
            "train_pair_fingerprint": train_pair_fingerprint,
            "max_train_examples": int(max_train_examples) if max_train_examples is not None else None,
            "max_dev_examples": int(max_dev_examples) if max_dev_examples is not None else None,
            "drop_truncated_sentences": bool(drop_truncated_sentences),
        }
        experiment_signature = _compute_experiment_signature(sig_payload)

        saved_resume: Optional[dict[str, Any]] = None
        basis: Optional[np.ndarray] = None
        layer_bases: dict[int, np.ndarray] = {}
        module_bases: dict[str, np.ndarray] = {}
        can_resume = resume and latest_ckpt_path.is_file() and (
            not needs_gips or basis_path.is_file()
        )
        if can_resume:
            try:
                saved_resume = torch.load(latest_ckpt_path, map_location="cpu", weights_only=True)
            except Exception:
                saved_resume = torch.load(latest_ckpt_path, map_location="cpu", weights_only=False)
            saved_cfg = saved_resume.get("config", {})
            mismatch_reasons: list[str] = []
            if saved_cfg.get("encoder_model") != encoder_model:
                mismatch_reasons.append(f"encoder_model ({saved_cfg.get('encoder_model')} != {encoder_model})")
            if saved_cfg.get("adapter_mode") != adapter_mode:
                mismatch_reasons.append(f"adapter_mode ({saved_cfg.get('adapter_mode')} != {adapter_mode})")
            if int(saved_cfg.get("adapt_backbone_layers", 0)) != int(adapt_backbone_layers):
                mismatch_reasons.append(f"adapt_backbone_layers ({saved_cfg.get('adapt_backbone_layers')} != {adapt_backbone_layers})")
            if "quantization" in saved_cfg and str(saved_cfg.get("quantization")) != str(quantization):
                mismatch_reasons.append(f"quantization ({saved_cfg.get('quantization')} != {quantization})")
            if "center_gips" in saved_cfg and bool(saved_cfg.get("center_gips")) != bool(center_gips):
                mismatch_reasons.append(f"center_gips ({saved_cfg.get('center_gips')} != {center_gips})")
            if "requested_rank" in saved_cfg and int(saved_cfg.get("requested_rank")) != int(rank):
                mismatch_reasons.append(f"requested_rank ({saved_cfg.get('requested_rank')} != {rank})")
            if "layer_aligned_gips" in saved_cfg and bool(saved_cfg.get("layer_aligned_gips")) != bool(layer_aligned_gips):
                mismatch_reasons.append(f"layer_aligned_gips ({saved_cfg.get('layer_aligned_gips')} != {layer_aligned_gips})")
            if "train_pair_fingerprint" in saved_cfg and saved_cfg.get("train_pair_fingerprint") != train_pair_fingerprint:
                mismatch_reasons.append("train_pair_fingerprint mismatch")
            if int(saved_cfg.get("sent_nhead", 4)) != int(resolved_sent_nhead):
                mismatch_reasons.append(f"sent_nhead ({saved_cfg.get('sent_nhead', 4)} != {resolved_sent_nhead})")
            if bool(saved_cfg.get("sent_norm_first", False)) != bool(sent_norm_first):
                mismatch_reasons.append(f"sent_norm_first ({saved_cfg.get('sent_norm_first', False)} != {sent_norm_first})")
            if bool(saved_cfg.get("directional_gips", False)) != bool(directional_gips):
                mismatch_reasons.append(f"directional_gips ({saved_cfg.get('directional_gips', False)} != {directional_gips})")
            if str(saved_cfg.get("anchor_schedule", "constant")) != str(anchor_schedule):
                mismatch_reasons.append(f"anchor_schedule ({saved_cfg.get('anchor_schedule', 'constant')} != {anchor_schedule})")
            if "head_lr" in saved_cfg and float(saved_cfg.get("head_lr")) != float(resolved_head_lr):
                mismatch_reasons.append(f"head_lr ({saved_cfg.get('head_lr')} != {resolved_head_lr})")
            if int(epochs) < int(saved_resume.get("epoch", 0)):
                mismatch_reasons.append(f"epochs ({epochs} < completed {saved_resume.get('epoch', 0)})")
            if "experiment_signature" in saved_cfg and saved_cfg.get("experiment_signature") != experiment_signature:
                mismatch_reasons.append("experiment_signature mismatch")
            if mismatch_reasons:
                raise ValueError("Cannot --resume from mismatched checkpoint config: " + "; ".join(mismatch_reasons))
            if needs_gips:
                if module_bases_path.is_file() and target_layer_indices:
                    basis, module_bases = _load_module_bases_npz(module_bases_path, hidden_dim)
                elif layer_bases_path.is_file() and target_layer_indices:
                    basis, layer_bases = _load_layer_bases_npz(layer_bases_path, hidden_dim)
                else:
                    basis = np.load(basis_path).astype(np.float32)
                effective_rank = int(saved_cfg.get("effective_rank", basis.shape[1]))
            else:
                effective_rank = int(saved_cfg.get("effective_rank", min(rank, hidden_dim)))
            generator_pair_counts = {
                str(k): int(v) for k, v in saved_resume.get("generator_pair_counts", {}).items()
            }
            geometry_analysis = saved_resume.get("geometry_analysis", {})
            logger.info("Resuming from %s (completed epoch %s)", latest_ckpt_path, saved_resume.get("epoch"))
        elif needs_gips:
            if target_layer_indices:
                target_mods = locate_target_linear_modules(encoder, num_layers=adapt_backbone_layers)
                if target_mods:
                    mod_in_dims = {mk: int(mod.in_features) for mk, (_, _, mod) in target_mods.items()}
                    cache_meta = {
                        "encoder_model": encoder_model,
                        "quantization": quantization,
                        "center_gips": bool(center_gips),
                        "directional_gips": bool(directional_gips),
                        "requested_rank": int(rank),
                        "adapt_backbone_layers": int(adapt_backbone_layers),
                        "max_length": int(max_length),
                        "train_pair_fingerprint": train_pair_fingerprint,
                    }
                    loaded_compatible = False
                    if gips_module_bases_path is not None and Path(gips_module_bases_path).is_file():
                        shared_path = Path(gips_module_bases_path)
                        cached_meta = _read_module_bases_metadata(shared_path)
                        cand_basis, cand_mod_bases = _load_module_bases_npz(
                            shared_path, hidden_dim, module_in_dims=mod_in_dims
                        )
                        meta_ok = (cached_meta is not None) and (cached_meta == cache_meta)
                        if meta_ok and set(cand_mod_bases.keys()) == set(target_mods.keys()) and cand_basis.shape[1] <= rank:
                            basis = cand_basis
                            module_bases = cand_mod_bases
                            effective_rank = int(basis.shape[1])
                            generator_pair_counts = {}
                            geometry_analysis = {
                                "reused_gips_module_bases": str(gips_module_bases_path),
                                "gips_module_cache_metadata": cache_meta,
                            }
                            np.save(basis_path, basis)
                            _save_module_bases_npz(module_bases_path, basis, module_bases, metadata=cache_meta)
                            loaded_compatible = True
                            logger.info(
                                "Reused precomputed module-aligned GIPS bases from %s (modules=%d, rank=%d, quant=%s, directional=%s)",
                                gips_module_bases_path,
                                len(module_bases),
                                effective_rank,
                                quantization,
                                directional_gips,
                            )
                        else:
                            logger.warning(
                                "Ignoring incompatible module GIPS cache at %s (cached_meta=%s vs expected=%s); recomputing",
                                gips_module_bases_path,
                                cached_meta,
                                cache_meta,
                            )
                    if not loaded_compatible:
                        if gips_layer_bases_path is not None:
                            logger.info(
                                "Ignoring legacy layerwise cache %s because %d target linear modules require module-input-aligned GIPS",
                                gips_layer_bases_path,
                                len(target_mods),
                            )
                        mod_res = _build_module_aligned_gips_bases(
                            examples,
                            tokenizer,
                            encoder,
                            num_adapt_layers=adapt_backbone_layers,
                            head_layer_index=num_enc_layers,
                            hidden_dim=hidden_dim,
                            rank=rank,
                            minimum_generator_families=minimum_generator_families,
                            batch_size=resolved_eval_bs,
                            max_length=max_length,
                            device=device,
                            center=center_gips,
                            directional=directional_gips,
                            amp_dtype=amp_dtype,
                            prefix_reader=prefix_train_reader,
                            suffix_runner=suffix_runner,
                        )
                        assert mod_res is not None
                        basis, module_bases, effective_rank, generator_pair_counts, geometry_analysis = mod_res
                        geometry_analysis["gips_module_cache_metadata"] = cache_meta
                        np.save(basis_path, basis)
                        _save_module_bases_npz(module_bases_path, basis, module_bases, metadata=cache_meta)
                        if gips_module_bases_path is not None:
                            cache_dst = Path(gips_module_bases_path)
                            cache_dst.parent.mkdir(parents=True, exist_ok=True)
                            _save_module_bases_npz(cache_dst, basis, module_bases, metadata=cache_meta)
                elif gips_layer_bases_path is not None and Path(gips_layer_bases_path).is_file():
                    basis, layer_bases = _load_layer_bases_npz(Path(gips_layer_bases_path), hidden_dim)
                    effective_rank = int(basis.shape[1])
                    generator_pair_counts = {}
                    geometry_analysis = {"reused_gips_layer_bases": str(gips_layer_bases_path)}
                    np.save(basis_path, basis)
                    if layer_bases:
                        _save_layer_bases_npz(layer_bases_path, basis, layer_bases)
                    logger.info("Reused precomputed layerwise GIPS bases from %s (rank=%d)", gips_layer_bases_path, effective_rank)
                else:
                    basis, layer_bases, effective_rank, generator_pair_counts, geometry_analysis = _build_layerwise_gips_bases(
                        examples,
                        tokenizer,
                        encoder,
                        layer_indices=target_layer_indices,
                        head_layer_index=num_enc_layers,
                        rank=rank,
                        minimum_generator_families=minimum_generator_families,
                        batch_size=resolved_eval_bs,
                        max_length=max_length,
                        device=device,
                        center=center_gips,
                        drop_truncated_sentences=drop_truncated_sentences,
                        amp_dtype=amp_dtype,
                    )
                    np.save(basis_path, basis)
                    _save_layer_bases_npz(layer_bases_path, basis, layer_bases)
            elif gips_basis_path is not None and Path(gips_basis_path).is_file():
                basis = _validate_orthonormal_basis(np.load(gips_basis_path), hidden_dim, label=str(gips_basis_path))
                effective_rank = int(basis.shape[1])
                generator_pair_counts = {}
                geometry_analysis = {"reused_gips_basis": str(gips_basis_path)}
                np.save(basis_path, basis)
                logger.info("Reused precomputed GIPS basis from %s (rank=%d)", gips_basis_path, effective_rank)
            else:
                basis, effective_rank, generator_pair_counts, geometry_analysis = _build_gips_basis(
                    examples,
                    tokenizer,
                    encoder,
                    rank=rank,
                    minimum_generator_families=minimum_generator_families,
                    batch_size=resolved_eval_bs,
                    max_length=max_length,
                    device=device,
                    center=center_gips,
                    drop_truncated_sentences=drop_truncated_sentences,
                    amp_dtype=amp_dtype,
                )
                np.save(basis_path, basis)
        else:
            effective_rank = min(rank, hidden_dim)
            generator_pair_counts = {}
            geometry_analysis = {"skipped_gips_svd_for_mode": adapter_mode}

        layer_basis_tensors: Optional[dict[int, torch.Tensor]] = None
        module_basis_tensors: Optional[dict[str, torch.Tensor]] = None
        if adapter_mode == "random_fixed_dora":
            basis_tensor = make_random_orthonormal_basis(
                hidden_dim, effective_rank, seed=seed, dtype=torch.float32, device=device
            )
        elif needs_gips:
            assert basis is not None
            basis_tensor = torch.from_numpy(basis).to(device)
            if module_bases:
                module_basis_tensors = {
                    mk: torch.from_numpy(mat).to(device)
                    for mk, mat in module_bases.items()
                }
            if layer_bases:
                layer_basis_tensors = {
                    int(li): torch.from_numpy(mat).to(device)
                    for li, mat in layer_bases.items()
                }
        else:
            basis_tensor = None

        injected_modules = inject_gips_dora_into_backbone(
            encoder,
            basis_tensor,
            rank=effective_rank,
            num_layers=adapt_backbone_layers,
            adapter_mode=adapter_mode,
            seed=seed,
            a_gips_by_layer=layer_basis_tensors,
            a_gips_by_module=module_basis_tensors,
        )
        use_backbone_adapters = len(injected_modules) > 0
        if use_backbone_adapters and quantization != "nf4":
            encoder.to(device)

        detector = GIPSDoRADetector(
            hidden_dim=hidden_dim,
            rank=effective_rank,
            num_tags=3,
            a_gips=basis_tensor,
            adapter_mode=adapter_mode,
            adapter_seed=seed,
            sent_nhead=resolved_sent_nhead,
            sent_norm_first=sent_norm_first,
        ).to(device)

        optimizer, trainable_params, resolved_head_lr = _build_adamw_optimizer(
            detector,
            encoder,
            use_backbone_adapters=use_backbone_adapters,
            learning_rate=learning_rate,
            head_lr=head_lr,
            weight_decay=weight_decay,
        )

        train_examples = examples["train"]
        dev_examples = examples["dev"]
        test_examples = examples["test"]
        num_batches_per_epoch = max(1, math.ceil(len(train_examples) / batch_size))
        opt_steps_per_epoch = max(1, math.ceil(num_batches_per_epoch / grad_accum_steps))
        total_opt_steps = max(1, opt_steps_per_epoch * epochs)
        scheduler = _build_lr_scheduler(
            optimizer,
            scheduler_name=lr_scheduler,
            total_steps=total_opt_steps,
            warmup_ratio=warmup_ratio,
        )
        use_grad_scaler = (amp_dtype == torch.float16 and use_backbone_adapters and device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=True) if use_grad_scaler else None

        class_weights = _compute_class_weights(train_examples) if balance_classes else {}
        best_macro_f1 = -1.0
        best_epoch = 0
        best_realized_lambda = float(gips_reg_lambda)
        best_state: Optional[dict[str, torch.Tensor]] = None
        best_encoder_adapter_state: Optional[dict[str, torch.Tensor]] = None
        stale_epochs = 0
        history: list[dict[str, Any]] = []
        start_epoch = 1
        early_stopped = False
        opt_updates_done = 0

        if saved_resume is not None:
            saved_opt_state = saved_resume.get("optimizer_state_dict")
            if isinstance(saved_opt_state, dict):
                saved_groups = saved_opt_state.get("param_groups", [])
                if len(saved_groups) != len(optimizer.param_groups):
                    raise ValueError(
                        f"Cannot --resume optimizer state: param_group count mismatch "
                        f"({len(saved_groups)} != {len(optimizer.param_groups)})"
                    )
                optimizer.load_state_dict(saved_opt_state)
            detector.load_state_dict(saved_resume["model_state_dict"])
            saved_enc_state = saved_resume.get("encoder_adapter_state_dict")
            if use_backbone_adapters and isinstance(saved_enc_state, dict) and saved_enc_state:
                encoder.load_state_dict(saved_enc_state, strict=False)
            if "scheduler_state_dict" in saved_resume:
                scheduler.load_state_dict(saved_resume["scheduler_state_dict"])
            if scaler is not None and isinstance(saved_resume.get("scaler_state_dict"), dict):
                scaler.load_state_dict(saved_resume["scaler_state_dict"])
            best_macro_f1 = float(saved_resume.get("best_macro_f1", -1.0))
            best_epoch = int(saved_resume.get("best_epoch", 0))
            best_realized_lambda = float(saved_resume.get("best_realized_lambda", gips_reg_lambda))
            best_state = saved_resume.get("best_state")
            best_encoder_adapter_state = saved_resume.get("best_encoder_adapter_state")
            if best_state is None and best_ckpt_path.is_file():
                try:
                    best_disk = torch.load(best_ckpt_path, map_location="cpu", weights_only=True)
                except Exception:
                    best_disk = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
                best_state = best_disk.get("model_state_dict")
                if use_backbone_adapters:
                    best_encoder_adapter_state = best_disk.get("encoder_adapter_state_dict")
            stale_epochs = int(saved_resume.get("stale_epochs", 0))
            history = list(saved_resume.get("history", []))
            early_stopped = bool(saved_resume.get("early_stopped", False))
            start_epoch = int(saved_resume.get("epoch", 0)) + 1
            opt_updates_done = int(saved_resume.get("opt_updates_done", len(history) * opt_steps_per_epoch))
            saved_rng = saved_resume.get("rng_state")
            if isinstance(saved_rng, dict):
                if "python" in saved_rng:
                    random.setstate(saved_rng["python"])
                if "numpy" in saved_rng:
                    np.random.set_state(saved_rng["numpy"])
                if "torch" in saved_rng and isinstance(saved_rng["torch"], torch.Tensor):
                    torch.set_rng_state(saved_rng["torch"].cpu())
                if torch.cuda.is_available() and saved_rng.get("cuda") is not None:
                    torch.cuda.set_rng_state_all([t.cpu() for t in saved_rng["cuda"]])

        use_feature_cache = False
        cached_train: Optional[list[tuple[torch.Tensor, list[tuple[int, int]], torch.Tensor, list[int]]]] = None
        cached_dev: Optional[list[tuple[torch.Tensor, list[tuple[int, int]], torch.Tensor, list[int]]]] = None
        truncated_counts = {"train": 0, "dev": 0, "test": 0}
        if cache_frozen_features:
            if use_backbone_adapters:
                logger.warning("--cache-frozen-features ignored because adapt_backbone_layers=%d updates backbone weights.", adapt_backbone_layers)
            else:
                use_feature_cache = True
                if not early_stopped and start_epoch <= epochs:
                    logger.info("Caching frozen encoder features for %d train and %d dev examples...", len(train_examples), len(dev_examples))
                    cached_train, truncated_counts["train"] = _build_frozen_feature_cache(
                        train_examples,
                        tokenizer,
                        encoder,
                        max_length=max_length,
                        batch_size=resolved_eval_bs,
                        device=device,
                        drop_truncated_sentences=drop_truncated_sentences,
                        amp_dtype=amp_dtype,
                        progress_desc="Cache train features",
                    )
                    cached_dev, truncated_counts["dev"] = _build_frozen_feature_cache(
                        dev_examples,
                        tokenizer,
                        encoder,
                        max_length=max_length,
                        batch_size=resolved_eval_bs,
                        device=device,
                        drop_truncated_sentences=drop_truncated_sentences,
                        amp_dtype=amp_dtype,
                        progress_desc="Cache dev features",
                    )

        config = {
            "encoder_model": encoder_model,
            "hidden_dim": int(hidden_dim),
            "requested_rank": int(rank),
            "effective_rank": int(effective_rank),
            "batch_size": int(batch_size),
            "eval_batch_size": int(resolved_eval_bs),
            "epochs_requested": int(epochs),
            "min_epochs": int(min_epochs),
            "learning_rate": float(learning_rate),
            "head_lr": float(resolved_head_lr),
            "weight_decay": float(weight_decay),
            "warmup_ratio": float(warmup_ratio),
            "lr_scheduler": lr_scheduler,
            "grad_accum_steps": int(grad_accum_steps),
            "amp_mode": amp_mode,
            "amp_dtype": str(amp_dtype) if amp_dtype is not None else "fp32",
            "max_length": int(max_length),
            "patience": int(patience),
            "seed": int(seed),
            "device": str(device),
            "center_gips": bool(center_gips),
            "directional_gips": bool(directional_gips),
            "adapt_backbone_layers": int(adapt_backbone_layers),
            "injected_backbone_modules": list(injected_modules),
            "balance_classes": bool(balance_classes),
            "adapter_mode": adapter_mode,
            "quantization": quantization,
            "gips_reg_lambda": float(gips_reg_lambda),
            "anchor_schedule": anchor_schedule,
            "anchor_min_ratio": float(anchor_min_ratio),
            "anchor_warmup_ratio": float(anchor_warmup_ratio),
            "layer_aligned_gips": bool(layer_aligned_gips),
            "sent_nhead": int(resolved_sent_nhead),
            "sent_norm_first": bool(sent_norm_first),
            "optimizer_num_groups": len(optimizer.param_groups),
            "experiment_signature": experiment_signature,
            "gips_generator_pair_counts": {str(k): int(v) for k, v in generator_pair_counts.items()},
            "gips_basis_path": str(gips_basis_path) if gips_basis_path is not None else None,
            "gips_layer_bases_path": str(gips_layer_bases_path) if gips_layer_bases_path is not None else None,
            "gips_module_bases_path": str(gips_module_bases_path) if gips_module_bases_path is not None else None,
            "train_pair_fingerprint": train_pair_fingerprint,
            "max_train_examples": int(max_train_examples) if max_train_examples is not None else None,
            "max_dev_examples": int(max_dev_examples) if max_dev_examples is not None else None,
            "max_test_examples": int(max_test_examples) if max_test_examples is not None else None,
            "cache_frozen_features": bool(use_feature_cache),
            "prefix_cache_enabled": bool(use_prefix_cache),
            "prefix_parity_max_abs_diff": (
                float(prefix_parity_report["max_abs_diff"]) if prefix_parity_report is not None else None
            ),
            "drop_truncated_sentences": bool(drop_truncated_sentences),
        }

        ex_weight_table = (
            [_example_weight(ex, class_weights) for ex in train_examples]
            if balance_classes
            else None
        )
        amp_enabled = amp_dtype is not None and device.type == "cuda"
        train_len_fn = (
            (lambda ex: prefix_train_reader.token_length_of(ex.passage_id))
            if prefix_train_reader is not None
            else None
        )

        for epoch in range(start_epoch, epochs + 1):
            if early_stopped:
                break
            detector.train()
            if use_backbone_adapters:
                # Re-apply .eval() on embeddings & frozen prefix layers every epoch (F04)
                set_backbone_adapter_train_mode(encoder, adapt_backbone_layers)

            epoch_batches = _make_length_bucketed_batches(
                train_examples, batch_size, seed + epoch, length_fn=train_len_fn
            )
            loss_sum_gpu = torch.zeros((), dtype=torch.float64, device=device)
            crf_loss_sum_gpu = torch.zeros((), dtype=torch.float64, device=device)
            anchor_loss_sum_gpu = torch.zeros((), dtype=torch.float64, device=device)
            step_count = 0
            skipped_scaler_steps = 0
            epoch_train_truncated = 0
            num_batches = len(epoch_batches)
            epoch_last_lambda = float(gips_reg_lambda)
            optimizer.zero_grad(set_to_none=True)

            # Precompute accumulation-window normalizers so BS*accum matches single combined batch (F09)
            window_normalizers: dict[int, float] = {}
            for w_start in range(0, num_batches, grad_accum_steps):
                w_end = min(num_batches, w_start + grad_accum_steps)
                if ex_weight_table is not None:
                    w_sum = sum(
                        ex_weight_table[idx]
                        for b_i in range(w_start, w_end)
                        for idx in epoch_batches[b_i]
                    )
                else:
                    w_sum = float(sum(len(epoch_batches[b_i]) for b_i in range(w_start, w_end)))
                window_normalizers[w_start] = max(1e-8, float(w_sum))

            train_pbar = _progress(
                epoch_batches,
                desc=f"Epoch {epoch}/{epochs} [train]",
                total=num_batches,
                leave=True,
            )
            window_loss_ok = torch.ones((), dtype=torch.bool, device=device)
            for batch_idx, batch_indices in enumerate(train_pbar):
                batch = [train_examples[index] for index in batch_indices]
                if use_feature_cache and cached_train is not None:
                    embeddings, spans, labels, mask, sentence_lengths = _collate_cached_batch(
                        [cached_train[index] for index in batch_indices], device
                    )
                elif prefix_train_reader is not None and suffix_runner is not None:
                    cached_h, lengths, spans, labels, mask, sentence_lengths, trunc_flags, _ = (
                        prefix_train_reader.fetch_batch(batch, device)
                    )
                    epoch_train_truncated += sum(1 for fl in trunc_flags if fl)
                    embeddings = suffix_runner.forward_suffix(
                        cached_h,
                        lengths,
                        require_grad=use_backbone_adapters,
                        amp_dtype=amp_dtype,
                    )
                else:
                    embeddings, spans, labels, mask, _ = _encode_batch(
                        batch,
                        tokenizer,
                        encoder,
                        max_length=max_length,
                        device=device,
                        include_labels=True,
                        require_encoder_grad=use_backbone_adapters,
                        drop_truncated_sentences=drop_truncated_sentences,
                        amp_dtype=amp_dtype,
                    )
                    sentence_lengths = [[len(s) for s in ex.sentences[:len(row_spans)]] for ex, row_spans in zip(batch, spans)]
                    for ex, row_spans in zip(batch, spans):
                        if len(row_spans) < len(ex.sentences):
                            epoch_train_truncated += 1

                window_start = (batch_idx // grad_accum_steps) * grad_accum_steps
                window_size = min(grad_accum_steps, num_batches - window_start)
                window_norm = window_normalizers[window_start] if grad_accum_steps > 1 else None
                sample_weights = (
                    torch.tensor([ex_weight_table[index] for index in batch_indices], dtype=torch.float32, device=device)
                    if ex_weight_table is not None
                    else None
                )
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    output = detector(
                        embeddings,
                        spans,
                        labels=labels,
                        mask=mask,
                        sample_weights=sample_weights,
                        sentence_lengths=sentence_lengths,
                        decode=False,
                        weight_normalizer=window_norm,
                    )
                assert output.loss is not None
                crf_loss_det = output.loss.detach()
                window_loss_ok = window_loss_ok & torch.isfinite(crf_loss_det)
                if scaler is not None:
                    scaler.scale(output.loss).backward()
                else:
                    output.loss.backward()

                display_scale = float(window_size) if grad_accum_steps > 1 else 1.0
                crf_loss_sum_gpu += crf_loss_det.to(dtype=torch.float64) * display_scale
                loss_sum_gpu += crf_loss_det.to(dtype=torch.float64) * display_scale
                step_count += 1

                is_opt_step = ((batch_idx + 1) % grad_accum_steps == 0) or (batch_idx + 1 == num_batches)
                if is_opt_step:
                    realized_lambda = compute_scheduled_anchor_lambda(
                        gips_reg_lambda,
                        opt_updates_done,
                        total_opt_steps,
                        schedule=anchor_schedule,
                        warmup_ratio=anchor_warmup_ratio,
                        min_ratio=anchor_min_ratio,
                    )
                    epoch_last_lambda = realized_lambda
                    if adapter_mode == "gips_dora_soft" and realized_lambda > 0.0:
                        anchor_term = compute_gips_anchor_loss(
                            detector, encoder if use_backbone_adapters else None
                        )
                        anchor_weighted = float(realized_lambda) * anchor_term
                        if scaler is not None:
                            scaler.scale(anchor_weighted).backward()
                        else:
                            anchor_weighted.backward()
                        anc_det = anchor_term.detach().to(dtype=torch.float64)
                        anchor_loss_sum_gpu += anc_det * display_scale
                        loss_sum_gpu += (float(realized_lambda) * anc_det) * display_scale
                        window_loss_ok = window_loss_ok & torch.isfinite(anc_det)

                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    # Single combined device reduction per optimizer step (F15)
                    finite_flags = (
                        window_loss_ok
                        if scaler is not None
                        else (window_loss_ok & torch.isfinite(grad_norm))
                    )
                    if not bool(finite_flags.item()):
                        raise RuntimeError(
                            f"Non-finite CRF loss, anchor, or gradient detected at epoch {epoch}, batch {step_count}"
                        )
                    window_loss_ok = torch.ones((), dtype=torch.bool, device=device)

                    if scaler is not None:
                        scale_before = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        opt_stepped = scaler.get_scale() >= scale_before
                    else:
                        optimizer.step()
                        opt_stepped = True

                    if opt_stepped:
                        scheduler.step()
                        opt_updates_done += 1
                    else:
                        skipped_scaler_steps += 1
                    optimizer.zero_grad(set_to_none=True)

                    if hasattr(train_pbar, "set_postfix") and (opt_updates_done % 50 == 0 or (batch_idx + 1) == num_batches):
                        train_pbar.set_postfix(
                            loss=f"{float(loss_sum_gpu.item()) / step_count:.4f}",
                            lr=f"{optimizer.param_groups[0]['lr']:.1e}",
                            refresh=False,
                        )

            if any(not torch.isfinite(p).all() for p in trainable_params):
                raise RuntimeError(f"Non-finite trainable parameter detected at end of epoch {epoch}")

            if use_prefix_cache:
                truncated_counts["train"] = max(truncated_counts["train"], epoch_train_truncated)
            elif not use_feature_cache:
                truncated_counts["train"] = max(truncated_counts["train"], epoch_train_truncated)

            if use_backbone_adapters:
                encoder.eval()
            dev_metrics, dev_trunc = _evaluate(
                detector,
                dev_examples,
                tokenizer,
                encoder,
                batch_size=resolved_eval_bs,
                max_length=max_length,
                device=device,
                drop_truncated_sentences=drop_truncated_sentences,
                cached_items=cached_dev if use_feature_cache else None,
                prefix_reader=prefix_dev_reader,
                suffix_runner=suffix_runner,
                amp_dtype=amp_dtype,
                progress_desc=f"Epoch {epoch}/{epochs} [dev]",
            )
            truncated_counts["dev"] = max(truncated_counts["dev"], dev_trunc)
            loss_sum = float(loss_sum_gpu.item())
            crf_loss_sum = float(crf_loss_sum_gpu.item())
            anchor_loss_sum = float(anchor_loss_sum_gpu.item())
            epoch_record = {
                "epoch": epoch,
                "train_loss": loss_sum / max(1, step_count),
                "train_crf_loss": crf_loss_sum / max(1, step_count),
                "train_gips_anchor_loss": anchor_loss_sum / max(1, step_count),
                "realized_lambda": float(epoch_last_lambda),
                "opt_updates_done": int(opt_updates_done),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "head_lr": float(optimizer.param_groups[-1]["lr"]) if len(optimizer.param_groups) > 1 else float(optimizer.param_groups[0]["lr"]),
                "skipped_scaler_steps": int(skipped_scaler_steps),
                "dev": dev_metrics,
            }
            history.append(epoch_record)
            logger.info(
                "epoch %d/%d train_loss=%.4f crf=%.4f anchor=%.4f lam=%.4f lr=%.2e dev_macro_f1=%.4f dev_accuracy=%.4f",
                epoch, epochs, epoch_record["train_loss"], epoch_record["train_crf_loss"],
                epoch_record["train_gips_anchor_loss"], epoch_record["realized_lambda"],
                epoch_record["lr"], dev_metrics["macro_f1"], dev_metrics["accuracy"],
            )

            if dev_metrics["macro_f1"] > best_macro_f1:
                best_macro_f1 = float(dev_metrics["macro_f1"])
                best_epoch = int(epoch)
                best_realized_lambda = float(epoch_last_lambda)
                best_state = {name: value.detach().cpu().clone() for name, value in detector.state_dict().items()}
                if use_backbone_adapters:
                    best_encoder_adapter_state = _extract_encoder_adapter_state(encoder, injected_modules)
                stale_epochs = 0
                best_payload: dict[str, Any] = {
                    "model_state_dict": best_state,
                    "encoder_model": encoder_model,
                    "config": config,
                    "best_epoch": int(best_epoch),
                    "best_dev_macro_f1": float(best_macro_f1),
                    "best_realized_lambda": float(best_realized_lambda),
                }
                if best_encoder_adapter_state is not None:
                    best_payload["encoder_adapter_state_dict"] = best_encoder_adapter_state
                _atomic_torch_save(best_payload, best_ckpt_path)
            else:
                if epoch >= min_epochs:
                    stale_epochs += 1
                    if stale_epochs >= patience:
                        early_stopped = True
                else:
                    stale_epochs = 0

            latest_payload: dict[str, Any] = {
                "epoch": int(epoch),
                "model_state_dict": {name: value.detach().cpu().clone() for name, value in detector.state_dict().items()},
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_epoch": int(best_epoch),
                "best_macro_f1": float(best_macro_f1),
                "best_realized_lambda": float(best_realized_lambda),
                "stale_epochs": int(stale_epochs),
                "early_stopped": bool(early_stopped),
                "opt_updates_done": int(opt_updates_done),
                "history": history,
                "encoder_model": encoder_model,
                "config": config,
                "geometry_analysis": geometry_analysis,
                "generator_pair_counts": {str(k): int(v) for k, v in generator_pair_counts.items()},
                "rng_state": {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                },
            }
            if scaler is not None:
                latest_payload["scaler_state_dict"] = scaler.state_dict()
            if use_backbone_adapters:
                latest_payload["encoder_adapter_state_dict"] = _extract_encoder_adapter_state(encoder, injected_modules)
            _atomic_torch_save(latest_payload, latest_ckpt_path)

            partial_manifest = {
                **data_manifest,
                "config": config,
                "geometry_analysis": geometry_analysis,
                "best_epoch": best_epoch,
                "best_dev_macro_f1": best_macro_f1,
                "best_realized_lambda": best_realized_lambda,
                "truncated_examples": truncated_counts,
                "history": history,
                "test_metrics": None,
                "completed": False,
                "gips_basis_file": "gips_basis.npy" if basis_path.is_file() else None,
                "checkpoint_file": "checkpoint.pt",
            }
            _atomic_json_write(partial_manifest, output_dir / "training_manifest.json")
            if early_stopped:
                break

        if best_state is None:
            raise RuntimeError("Training did not produce a selectable checkpoint")
        detector.load_state_dict(best_state)
        if use_backbone_adapters and best_encoder_adapter_state is not None:
            encoder.load_state_dict(best_encoder_adapter_state, strict=False)
        test_metrics = None
        if evaluate_test:
            test_metrics, test_trunc = _evaluate(
                detector,
                test_examples,
                tokenizer,
                encoder,
                batch_size=resolved_eval_bs,
                max_length=max_length,
                device=device,
                drop_truncated_sentences=drop_truncated_sentences,
                prefix_reader=prefix_test_reader,
                suffix_runner=suffix_runner,
                amp_dtype=amp_dtype,
                progress_desc="Eval test",
            )
            truncated_counts["test"] = test_trunc

        ckpt_payload = {
            "model_state_dict": best_state,
            "encoder_model": encoder_model,
            "config": config,
            "best_epoch": int(best_epoch),
            "best_dev_macro_f1": float(best_macro_f1),
            "best_realized_lambda": float(best_realized_lambda),
        }
        if best_encoder_adapter_state is not None:
            ckpt_payload["encoder_adapter_state_dict"] = best_encoder_adapter_state
        _atomic_torch_save(ckpt_payload, best_ckpt_path)
        manifest = {
            **data_manifest,
            "config": config,
            "geometry_analysis": geometry_analysis,
            "best_epoch": best_epoch,
            "best_dev_macro_f1": best_macro_f1,
            "best_realized_lambda": best_realized_lambda,
            "truncated_examples": truncated_counts,
            "history": history,
            "test_metrics": test_metrics,
            "completed": True,
            "gips_basis_file": "gips_basis.npy" if basis_path.is_file() else None,
            "checkpoint_file": "checkpoint.pt",
        }
        _atomic_json_write(manifest, output_dir / "training_manifest.json")
        if cleanup_latest_on_complete and latest_ckpt_path.is_file():
            latest_ckpt_path.unlink()
        return manifest
    finally:
        for rdr in (prefix_train_reader, prefix_dev_reader, prefix_test_reader):
            if rdr is not None:
                rdr.close()


class GIPSDoRATextPipeline:
    """Text-facing wrapper that pairs a detector with its configured frozen encoder."""

    def __init__(
        self,
        detector: GIPSDoRADetector,
        tokenizer: Any,
        encoder: Any,
        *,
        max_length: int = 512,
        device: str | torch.device = "cpu",
        amp_mode: str = "auto",
    ):
        self.detector = detector
        self.tokenizer = tokenizer
        self.encoder = encoder
        self.max_length = max_length
        self.device = torch.device(device)
        self.amp_mode = amp_mode
        self.amp_dtype = _resolve_amp_dtype(self.device, amp_mode)
        self.detector.to(self.device).eval()
        if not getattr(self.encoder, "is_loaded_in_4bit", False):
            self.encoder.to(self.device)
        self.encoder.eval()

    def predict_passage(self, sentences: Sequence[str]) -> dict[str, Any]:
        clean_sentences = tuple(sentence.strip() for sentence in sentences if sentence and sentence.strip())
        if not clean_sentences:
            raise ValueError("predict_passage needs at least one non-empty sentence")
        text = " ".join(clean_sentences)
        example = PassageExample(
            passage_id="inference",
            document_id="inference",
            split="test",
            label=LABELS["H"],
            text=text,
            sentences=clean_sentences,
            source_passage_id="inference",
        )
        sentence_lengths = [[len(s) for s in clean_sentences]]
        amp_enabled = self.amp_dtype is not None and self.device.type == "cuda"
        with torch.no_grad():
            embeddings, spans, _, _, _ = _encode_batch(
                [example],
                self.tokenizer,
                self.encoder,
                max_length=self.max_length,
                device=self.device,
                include_labels=False,
                amp_dtype=self.amp_dtype,
            )
            with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=amp_enabled):
                output = self.detector.predict_embeddings(
                    embeddings,
                    spans,
                    sentence_lengths=sentence_lengths,
                )
        predictions = output["predictions"][0]
        return {
            "sentences": [
                {"ordinal": index, "text": sentence, "label_id": label, "label": LABEL_NAMES[label]}
                for index, (sentence, label) in enumerate(zip(clean_sentences, predictions))
            ],
            "ai_ratio_g": output["ai_ratio_g"][0],
            "ai_ratio_assisted": output["ai_ratio_assisted"][0],
            "ratio_weight_unit": "unicode_chars",
        }


def load_text_pipeline(checkpoint_path: Path, *, device: str = "cpu") -> GIPSDoRATextPipeline:
    """Load a trained text pipeline from its checkpoint and configured HF model id."""
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    encoder_name = checkpoint["encoder_model"]
    state = checkpoint["model_state_dict"]
    adapter_mode = config.get("adapter_mode", "gips_dora")
    quantization = str(config.get("quantization", "none"))
    amp_mode = str(config.get("amp_mode", "auto"))
    basis_rows = state.get("dora_proj.A_gips") if "dora_proj.A_gips" in state else state.get("dora_proj.Q_gips")
    detector = GIPSDoRADetector(
        hidden_dim=int(config["hidden_dim"]),
        rank=int(config["effective_rank"]),
        num_tags=3,
        a_gips=basis_rows,
        adapter_mode=adapter_mode,
        adapter_seed=int(config.get("seed", 42)),
        sent_nhead=int(config.get("sent_nhead", 4)),
        sent_norm_first=bool(config.get("sent_norm_first", False)),
    )
    detector.load_state_dict(state)
    resolved_dev = torch.device(device)
    tokenizer, encoder = load_hf_tokenizer_and_backbone(
        encoder_name,
        device=resolved_dev,
        quantization=quantization,
    )
    adapt_layers = int(config.get("adapt_backbone_layers", 0))
    if adapt_layers > 0:
        adapter_state = checkpoint.get("encoder_adapter_state_dict")
        a_gips_by_layer: dict[int, torch.Tensor] = {}
        a_gips_by_module: dict[str, torch.Tensor] = {}
        if isinstance(adapter_state, dict):
            for key, tensor in adapter_state.items():
                mod_match = re.search(r"(?:^|\.)layers?\.(\d+)\.(.+?)\.(?:Q_gips|A_gips)$", key)
                if mod_match:
                    idx = int(mod_match.group(1))
                    sub_name = mod_match.group(2)
                    a_gips_by_module[f"layer.{idx}.{sub_name}"] = tensor
                    if idx not in a_gips_by_layer:
                        a_gips_by_layer[idx] = tensor
        inject_gips_dora_into_backbone(
            encoder,
            basis_rows,
            rank=int(config["effective_rank"]),
            num_layers=adapt_layers,
            adapter_mode=adapter_mode,
            seed=int(config.get("seed", 42)),
            a_gips_by_layer=a_gips_by_layer or None,
            a_gips_by_module=a_gips_by_module or None,
        )
        if isinstance(adapter_state, dict) and adapter_state:
            encoder.load_state_dict(adapter_state, strict=False)
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    resolved_max_len = resolve_effective_max_length(encoder.config, int(config["max_length"]))
    return GIPSDoRATextPipeline(
        detector,
        tokenizer,
        encoder,
        max_length=resolved_max_len,
        device=device,
        amp_mode=amp_mode,
    )
