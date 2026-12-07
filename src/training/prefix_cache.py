"""Split-backbone NVMe prefix cache and suffix runner for fast parity-preserving training and eval."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
import json
import logging
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..models.dora import _locate_transformer_layers

logger = logging.getLogger(__name__)


class _EarlyStopPrefixPass(Exception):
    """Internal control-flow signal raised by prefix pre-hook to skip suffix layers."""

    def __init__(self, hidden_states: torch.Tensor):
        super().__init__("early_stop_prefix_pass")
        self.hidden_states = hidden_states


@dataclass(frozen=True)
class BoundaryProbeInfo:
    """Verified split boundary metadata probed on the active encoder/device/dtype context."""

    split_layer_idx: int
    total_layers: int
    boundary_dtype: str
    storage_dtype: str
    layer0_returns_tuple: bool
    hidden_dim: int
    vocab_size: int
    pad_token_id: int
    non_pad_token_id: int


def _torch_dtype_to_name(dtype: torch.dtype) -> str:
    if dtype == torch.float32:
        return "float32"
    if dtype == torch.bfloat16:
        return "bfloat16"
    if dtype == torch.float16:
        return "float16"
    raise ValueError(f"Unsupported boundary tensor dtype for prefix cache: {dtype}")


def _name_to_torch_dtype(name: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype name in prefix cache: {name!r}")
    return mapping[name]


def _storage_dtype_for_boundary(boundary_dtype: str) -> tuple[str, np.dtype, int]:
    """Return lossless NumPy disk storage dtype name, np.dtype, and itemsize."""
    if boundary_dtype == "float32":
        return "float32", np.dtype(np.float32), 4
    if boundary_dtype == "bfloat16":
        return "uint16_bf16", np.dtype(np.uint16), 2
    if boundary_dtype == "float16":
        return "float16", np.dtype(np.float16), 2
    raise ValueError(f"Unsupported boundary dtype: {boundary_dtype!r}")


def _tensor_to_numpy_storage(tensor: torch.Tensor, storage_dtype: str) -> np.ndarray:
    t = tensor.detach().contiguous()
    if storage_dtype == "float32":
        return t.to(dtype=torch.float32).cpu().numpy()
    if storage_dtype == "uint16_bf16":
        return t.to(dtype=torch.bfloat16).view(torch.uint16).cpu().numpy()
    if storage_dtype == "float16":
        return t.to(dtype=torch.float16).cpu().numpy()
    raise ValueError(f"Unsupported storage_dtype: {storage_dtype!r}")


def _numpy_storage_to_tensor(arr: np.ndarray, storage_dtype: str) -> torch.Tensor:
    contiguous = np.ascontiguousarray(arr)
    if storage_dtype == "float32":
        return torch.from_numpy(contiguous).to(dtype=torch.float32)
    if storage_dtype == "uint16_bf16":
        return torch.from_numpy(contiguous.view(np.uint16)).view(torch.bfloat16)
    if storage_dtype == "float16":
        return torch.from_numpy(contiguous).to(dtype=torch.float16)
    raise ValueError(f"Unsupported storage_dtype: {storage_dtype!r}")


def _prepare_encoder_model_inputs(
    encoder: nn.Module,
    encoded: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, Any]:
    accepted_inputs = inspect.signature(encoder.forward).parameters
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in accepted_inputs.values()
    )
    model_inputs: Dict[str, Any] = {
        name: value.to(device)
        for name, value in encoded.items()
        if name in accepted_inputs or (accepts_kwargs and name in ("input_ids", "attention_mask"))
    }
    if "use_cache" in accepted_inputs or hasattr(getattr(encoder, "config", None), "use_cache"):
        model_inputs["use_cache"] = False
    return model_inputs


def set_backbone_adapter_train_mode(encoder: nn.Module, adapt_backbone_layers: int) -> None:
    """Keep embeddings, final norm, and frozen prefix layers in .eval() while training only suffix layers."""
    encoder.eval()
    if adapt_backbone_layers <= 0:
        return
    layers = _locate_transformer_layers(encoder)
    if layers is None:
        encoder.train()
        return
    split_idx = max(0, len(layers) - int(adapt_backbone_layers))
    for layer in list(layers)[split_idx:]:
        layer.train()


def _resolve_pad_and_nonpad_ids(encoder: nn.Module, tokenizer: Any) -> tuple[int, int, int]:
    cfg = getattr(encoder, "config", None)
    vocab_size = int(getattr(cfg, "vocab_size", 0) or getattr(tokenizer, "vocab_size", 32000) or 32000)
    raw_pad = getattr(tokenizer, "pad_token_id", None)
    if raw_pad is None:
        raw_pad = getattr(cfg, "pad_token_id", 0)
    pad_id = int(raw_pad if raw_pad is not None else 0)
    if vocab_size < 2:
        pad_id = 0
        non_pad_id = 0
        vocab_size = max(1, vocab_size)
    else:
        pad_id = max(0, min(pad_id, vocab_size - 1))
        non_pad_id = (pad_id + 1) % vocab_size
    return vocab_size, pad_id, non_pad_id


def probe_split_boundary(
    encoder: nn.Module,
    tokenizer: Any,
    *,
    adapt_backbone_layers: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
) -> BoundaryProbeInfo:
    """Probe exact hidden_states dtype at split_layer_idx and transformer layer return structure."""
    if adapt_backbone_layers <= 0:
        raise ValueError("Split-backbone prefix cache requires adapt_backbone_layers > 0")
    layers = _locate_transformer_layers(encoder)
    if layers is None:
        raise ValueError("Cannot enable split-backbone prefix cache: encoder transformer layers not found")
    total_layers = len(layers)
    split_idx = total_layers - int(adapt_backbone_layers)
    if split_idx < 1 or split_idx >= total_layers:
        raise ValueError(
            f"Cannot split encoder with total_layers={total_layers} and adapt_backbone_layers={adapt_backbone_layers}"
        )

    vocab_size, pad_id, non_pad_id = _resolve_pad_and_nonpad_ids(encoder, tokenizer)
    probe_ids = torch.full((1, 4), non_pad_id, dtype=torch.long, device=device)
    probe_ids[0, 3] = pad_id
    probe_mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.long, device=device)
    probe_inputs = _prepare_encoder_model_inputs(
        encoder,
        {"input_ids": probe_ids, "attention_mask": probe_mask},
        device,
    )

    captured: Dict[str, Any] = {}

    def _layer0_hook(_mod: nn.Module, _args: Any, output: Any) -> None:
        captured["layer0_returns_tuple"] = isinstance(output, tuple)

    def _split_pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        h = args[0] if args else kwargs.get("hidden_states")
        if isinstance(h, torch.Tensor):
            captured["h_split"] = h.detach()
        raise _EarlyStopPrefixPass(h)

    was_training = encoder.training
    encoder.eval()
    h0 = layers[0].register_forward_hook(_layer0_hook)
    hs = layers[split_idx].register_forward_pre_hook(_split_pre_hook, with_kwargs=True)
    amp_enabled = amp_dtype is not None and device.type == "cuda"
    try:
        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                try:
                    encoder(**probe_inputs)
                except _EarlyStopPrefixPass:
                    pass
    finally:
        hs.remove()
        h0.remove()
        if was_training:
            set_backbone_adapter_train_mode(encoder, adapt_backbone_layers)

    h_split = captured.get("h_split")
    if not isinstance(h_split, torch.Tensor) or h_split.ndim != 3:
        raise RuntimeError(f"Prefix probe at layer {split_idx} failed to capture 3D hidden states")
    b_dtype = _torch_dtype_to_name(h_split.dtype)
    s_dtype, _, _ = _storage_dtype_for_boundary(b_dtype)
    return BoundaryProbeInfo(
        split_layer_idx=split_idx,
        total_layers=total_layers,
        boundary_dtype=b_dtype,
        storage_dtype=s_dtype,
        layer0_returns_tuple=bool(captured.get("layer0_returns_tuple", False)),
        hidden_dim=int(h_split.shape[-1]),
        vocab_size=vocab_size,
        pad_token_id=pad_id,
        non_pad_token_id=non_pad_id,
    )


def capture_prefix_states(
    encoder: nn.Module,
    model_inputs: Dict[str, Any],
    *,
    split_layer_idx: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Run frozen prefix layers [0..split_layer_idx-1] only and return split hidden states [B, S, D]."""
    layers = _locate_transformer_layers(encoder)
    if layers is None:
        raise ValueError("Encoder layers not found during prefix capture")
    captured: Dict[str, torch.Tensor] = {}

    def _split_pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        h = args[0] if args else kwargs.get("hidden_states")
        if isinstance(h, torch.Tensor):
            captured["h_split"] = h.detach()
        raise _EarlyStopPrefixPass(h)

    encoder.eval()
    hook = layers[split_layer_idx].register_forward_pre_hook(_split_pre_hook, with_kwargs=True)
    amp_enabled = amp_dtype is not None and device.type == "cuda"
    try:
        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                try:
                    encoder(**model_inputs)
                except _EarlyStopPrefixPass as stop_exc:
                    if "h_split" not in captured and isinstance(stop_exc.hidden_states, torch.Tensor):
                        captured["h_split"] = stop_exc.hidden_states.detach()
    finally:
        hook.remove()

    if "h_split" not in captured:
        raise RuntimeError(f"Prefix capture hook at layer {split_layer_idx} did not fire")
    return captured["h_split"]


class SuffixBackboneRunner:
    """Executes only suffix layers [split_layer_idx .. total_layers-1] through encoder's native forward."""

    def __init__(
        self,
        encoder: nn.Module,
        probe: BoundaryProbeInfo,
        *,
        adapt_backbone_layers: int,
    ):
        self.encoder = encoder
        self.probe = probe
        self.adapt_backbone_layers = int(adapt_backbone_layers)
        self.layers = _locate_transformer_layers(encoder)
        if self.layers is None:
            raise ValueError("Transformer layers not found for SuffixBackboneRunner")
        self.accepted_inputs = inspect.signature(encoder.forward).parameters
        self.accepts_kwargs = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in self.accepted_inputs.values()
        )
        self.supports_use_cache = (
            "use_cache" in self.accepted_inputs
            or hasattr(getattr(encoder, "config", None), "use_cache")
        )

    def forward_suffix(
        self,
        cached_hidden: torch.Tensor,
        lengths: Sequence[int],
        *,
        require_grad: bool,
        amp_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Forward [B, S_max, D] cached split hidden states through adapted suffix layers only."""
        batch_size, seq_len, _ = cached_hidden.shape
        device = cached_hidden.device
        synth_ids = torch.full(
            (batch_size, seq_len),
            self.probe.pad_token_id,
            dtype=torch.long,
            device=device,
        )
        attn_mask = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
        for row, length in enumerate(lengths):
            valid_len = max(0, min(seq_len, int(length)))
            if valid_len > 0:
                synth_ids[row, :valid_len] = self.probe.non_pad_token_id
                attn_mask[row, :valid_len] = 1

        model_inputs: Dict[str, Any] = {
            "input_ids": synth_ids,
            "attention_mask": attn_mask,
        }
        if self.supports_use_cache:
            model_inputs["use_cache"] = False
        # Filter unsupported keys only if encoder does not accept them
        if not self.accepts_kwargs:
            model_inputs = {k: v for k, v in model_inputs.items() if k in self.accepted_inputs}

        split_idx = self.probe.split_layer_idx
        returns_tuple = self.probe.layer0_returns_tuple
        layers_list = list(self.layers)
        saved_forwards: list[tuple[nn.Module, Any]] = []

        def _make_bypass_forward() -> Callable[..., Any]:
            def _bypass_forward(*args: Any, **kwargs: Any) -> Any:
                h = args[0] if args else kwargs["hidden_states"]
                return (h,) if returns_tuple else h
            return _bypass_forward

        def _inject_cached_pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: Dict[str, Any]):
            if args:
                return (cached_hidden, *args[1:]), kwargs
            new_kwargs = dict(kwargs)
            new_kwargs["hidden_states"] = cached_hidden
            return args, new_kwargs

        for prefix_layer in layers_list[:split_idx]:
            saved_forwards.append((prefix_layer, prefix_layer.forward))
            prefix_layer.forward = _make_bypass_forward()
        inject_hook = layers_list[split_idx].register_forward_pre_hook(
            _inject_cached_pre_hook, with_kwargs=True
        )
        amp_enabled = amp_dtype is not None and device.type == "cuda"
        try:
            if require_grad:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out = self.encoder(**model_inputs).last_hidden_state
            else:
                with torch.no_grad():
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        out = self.encoder(**model_inputs).last_hidden_state
        finally:
            inject_hook.remove()
            for mod, orig_fn in saved_forwards:
                mod.forward = orig_fn
        return out


def verify_split_backbone_parity(
    encoder: nn.Module,
    tokenizer: Any,
    *,
    adapt_backbone_layers: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
    tokenize_fn: Callable[[Any, Sequence[str], int], tuple[Dict[str, Any], torch.Tensor]],
    max_length: int = 512,
) -> Dict[str, Any]:
    """Verify cached prefix+suffix path reproduces uncached encoder hidden states on mixed padded lengths."""
    probe = probe_split_boundary(
        encoder,
        tokenizer,
        adapt_backbone_layers=adapt_backbone_layers,
        device=device,
        amp_dtype=amp_dtype,
    )
    runner = SuffixBackboneRunner(encoder, probe, adapt_backbone_layers=adapt_backbone_layers)
    sample_texts = [
        "Đây là câu kiểm tra ngắn đầu tiên.",
        "Hệ thống phân tích văn bản tiếng Việt dài hơn một chút để kiểm tra phần đệm trong cùng batch trên GPU.",
    ]
    encoded, _ = tokenize_fn(tokenizer, sample_texts, max_length)
    model_inputs = _prepare_encoder_model_inputs(encoder, encoded, device)
    lengths = [int(row.sum().item()) for row in encoded["attention_mask"]]

    was_training = encoder.training
    encoder.eval()
    amp_enabled = amp_dtype is not None and device.type == "cuda"
    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            full_out = encoder(**model_inputs).last_hidden_state
        h_split = capture_prefix_states(
            encoder,
            model_inputs,
            split_layer_idx=probe.split_layer_idx,
            device=device,
            amp_dtype=amp_dtype,
        )
        # Round-trip through exact disk storage representation to verify lossless bit view
        raw_np = _tensor_to_numpy_storage(h_split, probe.storage_dtype)
        restored = _numpy_storage_to_tensor(raw_np, probe.storage_dtype).to(device=device)
        suffix_out = runner.forward_suffix(
            restored,
            lengths,
            require_grad=False,
            amp_dtype=amp_dtype,
        )
    if was_training:
        set_backbone_adapter_train_mode(encoder, adapt_backbone_layers)

    diffs = []
    for row_idx, vlen in enumerate(lengths):
        diff = (full_out[row_idx, :vlen].float() - suffix_out[row_idx, :vlen].float()).abs().max().item()
        diffs.append(float(diff))
    max_diff = max(diffs) if diffs else 0.0
    tol = 5e-3 if probe.boundary_dtype in ("bfloat16", "float16") else 1e-4
    if max_diff > tol:
        raise RuntimeError(
            f"Split-backbone parity check FAILED (max_abs_diff={max_diff:.6g} > tol={tol}, "
            f"boundary_dtype={probe.boundary_dtype}, storage_dtype={probe.storage_dtype})"
        )
    return {
        "max_abs_diff": max_diff,
        "boundary_dtype": probe.boundary_dtype,
        "storage_dtype": probe.storage_dtype,
        "split_layer_idx": probe.split_layer_idx,
        "total_layers": probe.total_layers,
        "layer0_returns_tuple": probe.layer0_returns_tuple,
    }


def compute_split_content_digest(examples: Sequence[Any]) -> str:
    """Canonical SHA256 digest over split content, ordering-independent, including text & labels."""
    seen_ids: set[str] = set()
    hasher = hashlib.sha256()
    for ex in sorted(examples, key=lambda item: str(item.passage_id)):
        pid = str(ex.passage_id)
        if pid in seen_ids:
            raise ValueError(f"Duplicate passage_id {pid!r} inside split {ex.split!r}")
        seen_ids.add(pid)
        payload = json.dumps(
            [
                str(ex.split),
                pid,
                str(ex.document_id),
                str(ex.source_passage_id),
                str(ex.model_name),
                int(ex.label),
                list(ex.sentence_labels),
                list(ex.sentences),
                str(ex.text),
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        hasher.update(payload.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def verify_cache_mount_and_space(cache_root: Path, required_bytes: int) -> None:
    """Refuse writing large NVMe caches onto an unmounted boot disk."""
    cache_abs = str(cache_root.resolve()) if cache_root.exists() else str(cache_root)
    norm_str = cache_abs.replace("\\", "/")
    if norm_str == "/mnt/nvme" or norm_str.startswith("/mnt/nvme/"):
        if not os.path.ismount("/mnt/nvme"):
            raise RuntimeError(
                "/mnt/nvme is NOT mounted! Refusing to write multi-GB prefix cache onto boot disk."
            )
    probe_dir = cache_root
    while not probe_dir.exists() and probe_dir.parent != probe_dir:
        probe_dir = probe_dir.parent
    usage = shutil.disk_usage(probe_dir)
    min_free = int(required_bytes) + 2 * 1024 * 1024 * 1024
    if usage.free < min_free and required_bytes > 64 * 1024 * 1024:
        raise RuntimeError(
            f"Insufficient free space at {probe_dir}: free={usage.free / (1024**3):.2f} GiB, "
            f"required={required_bytes / (1024**3):.2f} GiB + 2 GiB headroom"
        )


def _model_revision_fingerprint(encoder: nn.Module, encoder_model: str) -> str:
    rev = getattr(encoder, "_gips_model_revision", None)
    if rev:
        return str(rev)
    cfg = getattr(encoder, "config", None)
    commit = getattr(cfg, "_commit_hash", None)
    if commit:
        return str(commit)
    return str(encoder_model)


def compute_split_cache_dir(
    cache_root: Path,
    *,
    split_name: str,
    encoder_model: str,
    encoder: nn.Module,
    quantization: str,
    amp_dtype: Optional[torch.dtype],
    probe: BoundaryProbeInfo,
    max_length: int,
    drop_truncated_sentences: bool,
    split_digest: str,
) -> tuple[Path, Dict[str, Any]]:
    meta_spec = {
        "schema_version": 1,
        "split_name": str(split_name),
        "encoder_model": str(encoder_model),
        "model_revision": _model_revision_fingerprint(encoder, encoder_model),
        "quantization": str(quantization),
        "amp_dtype": _torch_dtype_to_name(amp_dtype) if amp_dtype is not None else "fp32",
        "boundary_dtype": probe.boundary_dtype,
        "storage_dtype": probe.storage_dtype,
        "split_layer_idx": int(probe.split_layer_idx),
        "total_layers": int(probe.total_layers),
        "hidden_dim": int(probe.hidden_dim),
        "max_length": int(max_length),
        "drop_truncated_sentences": bool(drop_truncated_sentences),
        "split_content_digest": str(split_digest),
    }
    key_hash = hashlib.sha256(
        json.dumps(meta_spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:20]
    safe_model = str(encoder_model).replace("/", "__").replace(":", "_")
    cache_dir = cache_root / f"{safe_model}_{quantization}_L{probe.total_layers - probe.split_layer_idx}_{split_name}_{key_hash}"
    return cache_dir, meta_spec


class PrefixSplitReader:
    """Memory-mapped reader for one split's precomputed prefix hidden states indexed strictly by passage_id."""

    def __init__(self, cache_dir: Path, examples: Sequence[Any]):
        self.cache_dir = Path(cache_dir)
        self.meta: Dict[str, Any] = json.loads((self.cache_dir / "cache_meta.json").read_text(encoding="utf-8"))
        self.records: List[Dict[str, Any]] = json.loads(
            (self.cache_dir / "examples_index.json").read_text(encoding="utf-8")
        )
        self.id_to_record: Dict[str, Dict[str, Any]] = {}
        for rec in self.records:
            pid = str(rec["passage_id"])
            self.id_to_record[pid] = rec

        # Verify every active example exists and matches content/label metadata
        for ex in examples:
            pid = str(ex.passage_id)
            rec = self.id_to_record.get(pid)
            if rec is None:
                raise KeyError(f"Prefix cache {self.cache_dir} missing passage_id={pid!r}")
            if str(rec["split"]) != str(ex.split) or int(rec["label"]) != int(ex.label):
                raise ValueError(
                    f"Prefix cache record mismatch for passage_id={pid!r}: "
                    f"cache=({rec['split']},{rec['label']}) vs example=({ex.split},{ex.label})"
                )

        storage_dtype = str(self.meta["storage_dtype"])
        _, np_dtype, _ = _storage_dtype_for_boundary(str(self.meta["boundary_dtype"]))
        total_tokens = int(self.meta["total_tokens"])
        hidden_dim = int(self.meta["hidden_dim"])
        self.storage_dtype = storage_dtype
        self.total_tokens = total_tokens
        self.hidden_dim = hidden_dim

        hs_path = self.cache_dir / "hidden_states.bin"
        cm_path = self.cache_dir / "content_mask.bin"
        expected_hs_bytes = total_tokens * hidden_dim * np_dtype.itemsize
        if hs_path.stat().st_size != expected_hs_bytes:
            raise ValueError(
                f"Corrupted hidden_states.bin byte size ({hs_path.stat().st_size} != {expected_hs_bytes})"
            )
        if cm_path.stat().st_size != total_tokens:
            raise ValueError(
                f"Corrupted content_mask.bin byte size ({cm_path.stat().st_size} != {total_tokens})"
            )
        self.hidden_mmap = np.memmap(hs_path, mode="r", dtype=np_dtype, shape=(total_tokens, hidden_dim))
        self.content_mask_mmap = np.memmap(cm_path, mode="r", dtype=np.uint8, shape=(total_tokens,))

    def close(self) -> None:
        for attr in ("hidden_mmap", "content_mask_mmap"):
            arr = getattr(self, attr, None)
            if arr is not None:
                mm = getattr(arr, "_mmap", None)
                if mm is not None:
                    mm.close()
                setattr(self, attr, None)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def token_length_of(self, passage_id: str) -> int:
        return int(self.id_to_record[str(passage_id)]["tok_len"])

    def truncated_count(self, examples: Optional[Sequence[Any]] = None) -> int:
        if examples is None:
            return sum(1 for r in self.records if r.get("truncated"))
        return sum(1 for ex in examples if self.id_to_record[str(ex.passage_id)].get("truncated"))

    def fetch_batch(
        self,
        batch_examples: Sequence[Any],
        device: torch.device,
        *,
        include_content_mask: bool = False,
    ) -> tuple[
        torch.Tensor,
        list[int],
        list[list[tuple[int, int]]],
        torch.Tensor,
        torch.Tensor,
        list[list[int]],
        list[bool],
        Optional[torch.Tensor],
    ]:
        recs = [self.id_to_record[str(ex.passage_id)] for ex in batch_examples]
        lengths = [int(r["tok_len"]) for r in recs]
        max_toks = max(lengths)
        max_sents = max(len(r["sentence_spans"]) for r in recs)
        bsz = len(recs)
        _, np_dtype, _ = _storage_dtype_for_boundary(str(self.meta["boundary_dtype"]))
        batch_np = np.zeros((bsz, max_toks, self.hidden_dim), dtype=np_dtype)
        cmask_np = np.zeros((bsz, max_toks), dtype=np.uint8) if include_content_mask else None
        labels = torch.zeros((bsz, max_sents), dtype=torch.long)
        mask = torch.zeros((bsz, max_sents), dtype=torch.bool)
        spans: list[list[tuple[int, int]]] = []
        sent_lens: list[list[int]] = []
        truncated_flags: list[bool] = []

        for row, r in enumerate(recs):
            s = int(r["tok_start"])
            tlen = int(r["tok_len"])
            e = s + tlen
            batch_np[row, :tlen] = self.hidden_mmap[s:e]
            if cmask_np is not None:
                cmask_np[row, :tlen] = self.content_mask_mmap[s:e]
            row_spans = [tuple(sp) for sp in r["sentence_spans"]]
            spans.append(row_spans)
            row_lbls = [int(v) for v in r["sentence_labels"]]
            n_s = len(row_spans)
            labels[row, :n_s] = torch.tensor(row_lbls[:n_s], dtype=torch.long)
            mask[row, :n_s] = True
            sent_lens.append([int(v) for v in r["sentence_lengths"][:n_s]])
            truncated_flags.append(bool(r.get("truncated", False)))

        hidden_cpu = _numpy_storage_to_tensor(batch_np, self.storage_dtype)
        non_blocking = device.type == "cuda"
        if non_blocking and hasattr(hidden_cpu, "pin_memory"):
            hidden_cpu = hidden_cpu.pin_memory()
        hidden_dev = hidden_cpu.to(device=device, non_blocking=non_blocking)
        labels_dev = labels.to(device=device, non_blocking=non_blocking)
        mask_dev = mask.to(device=device, non_blocking=non_blocking)
        cmask_dev = (
            torch.from_numpy(cmask_np).to(device=device, non_blocking=non_blocking)
            if cmask_np is not None
            else None
        )
        return hidden_dev, lengths, spans, labels_dev, mask_dev, sent_lens, truncated_flags, cmask_dev


def ensure_split_prefix_cache(
    *,
    cache_root: Path,
    split_name: str,
    examples: Sequence[Any],
    tokenizer: Any,
    encoder: nn.Module,
    encoder_model: str,
    quantization: str,
    adapt_backbone_layers: int,
    max_length: int,
    batch_size: int,
    device: torch.device,
    drop_truncated_sentences: bool,
    amp_dtype: Optional[torch.dtype],
    tokenize_fn: Callable[[Any, Sequence[str], int], tuple[Dict[str, Any], torch.Tensor]],
    span_fn: Callable[[Any], list[tuple[int, int]]],
    progress_fn: Optional[Callable[..., Any]] = None,
) -> tuple[PrefixSplitReader, BoundaryProbeInfo, Dict[str, Any]]:
    """Build (atomically into .tmp) or reuse validated NVMe prefix cache for one split."""
    if not examples:
        raise ValueError(f"Cannot build prefix cache for empty split {split_name!r}")
    probe = probe_split_boundary(
        encoder,
        tokenizer,
        adapt_backbone_layers=adapt_backbone_layers,
        device=device,
        amp_dtype=amp_dtype,
    )
    split_digest = compute_split_content_digest(examples)
    cache_dir, meta_spec = compute_split_cache_dir(
        cache_root,
        split_name=split_name,
        encoder_model=encoder_model,
        encoder=encoder,
        quantization=quantization,
        amp_dtype=amp_dtype,
        probe=probe,
        max_length=max_length,
        drop_truncated_sentences=drop_truncated_sentences,
        split_digest=split_digest,
    )
    meta_file = cache_dir / "cache_meta.json"
    idx_file = cache_dir / "examples_index.json"
    hs_file = cache_dir / "hidden_states.bin"
    cm_file = cache_dir / "content_mask.bin"
    if meta_file.is_file() and idx_file.is_file() and hs_file.is_file() and cm_file.is_file():
        try:
            existing_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            all_match = all(existing_meta.get(k) == v for k, v in meta_spec.items())
            if all_match:
                reader = PrefixSplitReader(cache_dir, examples)
                return reader, probe, {"cache_hit": True, "cache_dir": str(cache_dir), "build_seconds": 0.0}
        except Exception as exc:
            logger.warning("Ignoring invalid/corrupted prefix cache at %s (%s); rebuilding", cache_dir, exc)

    t0 = time.perf_counter()
    cache_root.mkdir(parents=True, exist_ok=True)

    # Pass 1 (CPU fast tokenization): compute exact token lengths, sentence spans, labels, and content mask
    cpu_bs = max(64, int(batch_size) * 4)
    n_ex = len(examples)
    pre_records: List[Optional[Dict[str, Any]]] = [None] * n_ex
    pre_cmasks: List[Optional[np.ndarray]] = [None] * n_ex
    sorted_indices = sorted(range(n_ex), key=lambda i: len(examples[i].text), reverse=True)

    for start in range(0, n_ex, cpu_bs):
        idx_chunk = sorted_indices[start:start + cpu_bs]
        chunk_ex = [examples[i] for i in idx_chunk]
        encoded, offsets = tokenize_fn(tokenizer, [ex.text for ex in chunk_ex], max_length)
        attn_cpu = encoded["attention_mask"].tolist()
        offsets_cpu = offsets.tolist()
        for local_i, (orig_i, ex) in enumerate(zip(idx_chunk, chunk_ex)):
            mask_row = attn_cpu[local_i]
            tok_len = sum(1 for v in mask_row if int(v) == 1)
            if tok_len < 1:
                raise ValueError(f"Example {ex.passage_id!r} tokenized to 0 tokens")
            tok_offsets = offsets_cpu[local_i][:tok_len]
            non_empty_toks = sum(1 for s, e in tok_offsets if e > s)
            hit_max_len = non_empty_toks >= max(1, int(max_length) - 4)
            char_spans = span_fn(ex)
            sentence_spans: list[list[int]] = []
            for char_start, char_end in char_spans:
                indices = [
                    ti
                    for ti, (ts, te) in enumerate(tok_offsets)
                    if te > ts and ts < char_end and te > char_start
                ]
                is_partial = (
                    bool(indices)
                    and hit_max_len
                    and bool(ex.text[int(tok_offsets[indices[-1]][1]):int(char_end)].strip())
                )
                if not indices or is_partial:
                    if drop_truncated_sentences:
                        if sentence_spans:
                            break
                        if not indices:
                            raise ValueError(
                                f"First sentence in passage {ex.passage_id!r} has no tokens at --max-length={max_length}"
                            )
                    else:
                        raise ValueError(
                            f"Sentence in passage {ex.passage_id!r} truncated at --max-length={max_length}"
                        )
                sentence_spans.append([int(indices[0]), int(indices[-1]) + 1])

            n_kept = len(sentence_spans)
            if ex.sentence_labels:
                if len(ex.sentence_labels) < n_kept or (
                    not drop_truncated_sentences and len(ex.sentence_labels) != n_kept
                ):
                    raise ValueError(f"Passage {ex.passage_id!r} has misaligned sentence labels")
                s_labels = [int(v) for v in ex.sentence_labels[:n_kept]]
            else:
                s_labels = [int(ex.label)] * n_kept
            s_lengths = [max(1, len(s)) for s in ex.sentences[:n_kept]]
            cmask = np.asarray([1 if e > s else 0 for s, e in tok_offsets], dtype=np.uint8)
            pre_cmasks[orig_i] = cmask
            pre_records[orig_i] = {
                "passage_id": str(ex.passage_id),
                "document_id": str(ex.document_id),
                "split": str(ex.split),
                "label": int(ex.label),
                "source_passage_id": str(ex.source_passage_id),
                "model_name": str(ex.model_name),
                "tok_len": int(tok_len),
                "tok_start": 0,  # filled sequentially below
                "sentence_spans": sentence_spans,
                "sentence_labels": s_labels,
                "sentence_lengths": s_lengths,
                "truncated": bool(n_kept < len(ex.sentences)),
            }

    total_tokens = 0
    for rec in pre_records:
        assert rec is not None
        rec["tok_start"] = total_tokens
        total_tokens += int(rec["tok_len"])

    _, np_dtype, itemsize = _storage_dtype_for_boundary(probe.boundary_dtype)
    required_bytes = total_tokens * probe.hidden_dim * itemsize + total_tokens
    verify_cache_mount_and_space(cache_root, required_bytes)

    tmp_dir = cache_dir.with_name(f"{cache_dir.name}.tmp.{os.getpid()}")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        hs_mmap = np.memmap(tmp_dir / "hidden_states.bin", mode="w+", dtype=np_dtype, shape=(total_tokens, probe.hidden_dim))
        cm_mmap = np.memmap(tmp_dir / "content_mask.bin", mode="w+", dtype=np.uint8, shape=(total_tokens,))
        for orig_i, rec in enumerate(pre_records):
            assert rec is not None
            cm = pre_cmasks[orig_i]
            assert cm is not None
            s = int(rec["tok_start"])
            tlen = int(rec["tok_len"])
            cm_mmap[s:s + tlen] = cm
        cm_mmap.flush()
        if hasattr(cm_mmap, "_mmap") and cm_mmap._mmap is not None:
            cm_mmap._mmap.close()
        del cm_mmap

        # Pass 2 (GPU frozen prefix inference in length-sorted batches)
        infer_bs = max(int(batch_size), 16)
        iter_starts: Any = range(0, n_ex, infer_bs)
        if progress_fn is not None:
            iter_starts = progress_fn(
                iter_starts,
                desc=f"Build NVMe prefix cache [{split_name}]",
                total=math.ceil(n_ex / infer_bs),
                leave=True,
            )
        encoder.eval()
        for start in iter_starts:
            idx_chunk = sorted_indices[start:start + infer_bs]
            chunk_ex = [examples[i] for i in idx_chunk]
            encoded, _ = tokenize_fn(tokenizer, [ex.text for ex in chunk_ex], max_length)
            model_inputs = _prepare_encoder_model_inputs(encoder, encoded, device)
            h_split = capture_prefix_states(
                encoder,
                model_inputs,
                split_layer_idx=probe.split_layer_idx,
                device=device,
                amp_dtype=amp_dtype,
            )
            h_np = _tensor_to_numpy_storage(h_split, probe.storage_dtype)
            for local_i, orig_i in enumerate(idx_chunk):
                rec = pre_records[orig_i]
                assert rec is not None
                s = int(rec["tok_start"])
                tlen = int(rec["tok_len"])
                hs_mmap[s:s + tlen] = h_np[local_i, :tlen]
        hs_mmap.flush()
        if hasattr(hs_mmap, "_mmap") and hs_mmap._mmap is not None:
            hs_mmap._mmap.close()
        del hs_mmap

        # Validate monotone token offsets and exact file byte sizes before atomic publish
        cur = 0
        for rec in pre_records:
            assert rec is not None
            assert int(rec["tok_start"]) == cur and int(rec["tok_len"]) >= 1
            cur += int(rec["tok_len"])
        assert cur == total_tokens

        final_meta = {
            **meta_spec,
            "example_count": int(n_ex),
            "total_tokens": int(total_tokens),
            "payload_bytes": int(required_bytes),
        }
        (tmp_dir / "examples_index.json").write_text(
            json.dumps(pre_records, ensure_ascii=False), encoding="utf-8"
        )
        (tmp_dir / "cache_meta.json").write_text(
            json.dumps(final_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)
        os.replace(tmp_dir, cache_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    build_seconds = time.perf_counter() - t0
    reader = PrefixSplitReader(cache_dir, examples)
    return reader, probe, {
        "cache_hit": False,
        "cache_dir": str(cache_dir),
        "build_seconds": round(build_seconds, 2),
        "payload_gib": round(required_bytes / (1024**3), 3),
    }


def extract_cached_module_and_head_means(
    examples: Sequence[Any],
    suffix_runner: SuffixBackboneRunner,
    split_reader: PrefixSplitReader,
    *,
    target_modules: dict[str, tuple[int, str, torch.nn.Module]],
    batch_size: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
    progress_fn: Optional[Callable[..., Any]] = None,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """Capture true per-module inputs and head hidden state via cached suffix + persisted content_mask."""
    head_results: dict[str, np.ndarray] = {}
    mod_results: dict[str, dict[str, np.ndarray]] = {mk: {} for mk in target_modules}
    if not examples or not target_modules:
        return head_results, mod_results

    ordered = sorted(examples, key=lambda ex: split_reader.token_length_of(ex.passage_id), reverse=True)
    suffix_runner.encoder.eval()
    batch_state: dict[str, Any] = {"mask": None, "counts": None, "captured": {}}

    def _make_pre_hook(mkey: str):
        def _hook(_mod: Any, args: tuple[Any, ...]) -> None:
            mask_3d = batch_state["mask"]
            counts = batch_state["counts"]
            if mask_3d is None or counts is None or not args:
                return
            inp = args[0]
            if isinstance(inp, torch.Tensor) and inp.ndim == 3:
                means = ((inp.detach().float() * mask_3d).sum(dim=1) / counts).cpu().numpy()
                batch_state["captured"][mkey] = means
        return _hook

    handles = [mod.register_forward_pre_hook(_make_pre_hook(mk)) for mk, (_, _, mod) in target_modules.items()]
    infer_bs = max(1, int(batch_size))
    iter_starts: Any = range(0, len(ordered), infer_bs)
    if progress_fn is not None:
        iter_starts = progress_fn(
            iter_starts,
            desc="Cached Module-aligned PairDiff",
            total=math.ceil(len(ordered) / infer_bs),
            leave=False,
        )
    try:
        with torch.no_grad():
            for start in iter_starts:
                batch = ordered[start:start + infer_bs]
                cached_h, lengths, _, _, _, _, _, cmask = split_reader.fetch_batch(
                    batch, device, include_content_mask=True
                )
                assert cmask is not None
                cmask_f = cmask.to(dtype=torch.float32)
                counts = cmask_f.sum(dim=1).clamp_min(1.0).unsqueeze(-1)
                batch_state["mask"] = cmask_f.unsqueeze(-1)
                batch_state["counts"] = counts
                batch_state["captured"].clear()

                h_head = suffix_runner.forward_suffix(
                    cached_h,
                    lengths,
                    require_grad=False,
                    amp_dtype=amp_dtype,
                ).float()
                head_means = ((h_head * batch_state["mask"]).sum(dim=1) / counts).cpu().numpy()
                for ex, mean in zip(batch, head_means):
                    head_results[ex.passage_id] = mean
                for mk, means in batch_state["captured"].items():
                    for ex, mean in zip(batch, means):
                        mod_results[mk][ex.passage_id] = mean
                batch_state["captured"].clear()
    finally:
        for h in handles:
            h.remove()

    return head_results, mod_results
