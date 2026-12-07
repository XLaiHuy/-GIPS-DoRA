"""GIPS-DoRA Weight-Decomposed Low-Rank Adaptation Layer."""

import math
from typing import Any, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseAdapter

VALID_ADAPTER_MODES = ("gips_dora", "gips_dora_soft", "random_fixed_dora", "dora", "lora")


def make_random_orthonormal_basis(
    in_features: int,
    rank: int,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Return a deterministic [rank, in_features] matrix with orthonormal rows."""
    if rank < 1 or rank > in_features:
        raise ValueError(f"rank={rank} must be in [1, {in_features}]")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    mat = torch.randn((in_features, rank), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat, mode="reduced")
    return q.transpose(0, 1).to(dtype=dtype, device=device).contiguous()


def _is_bnb_4bit_weight(weight: torch.Tensor) -> bool:
    return getattr(weight, "quant_state", None) is not None


def _base_compute_dtype(weight: torch.Tensor) -> torch.dtype:
    if _is_bnb_4bit_weight(weight):
        qstate = getattr(weight, "quant_state", None)
        return getattr(qstate, "dtype", torch.bfloat16) or torch.bfloat16
    return weight.dtype


def _dequantized_weight(weight: torch.Tensor, target_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    qstate = getattr(weight, "quant_state", None)
    if qstate is not None:
        import bitsandbytes as bnb
        deq = bnb.functional.dequantize_4bit(weight.data, qstate)
        return deq.to(dtype=target_dtype) if target_dtype is not None else deq
    return weight.to(dtype=target_dtype) if (target_dtype is not None and weight.dtype != target_dtype) else weight


class _EvalWeightCacheMixin(BaseAdapter):
    """Eval-only (no-grad) effective weight cache with version and context invalidation."""

    def __init__(self) -> None:
        super().__init__()
        self._eval_weight_cache: Optional[tuple[tuple[Any, ...], torch.Tensor]] = None
        self.register_load_state_dict_post_hook(self._invalidate_eval_cache_hook)

    @staticmethod
    def _invalidate_eval_cache_hook(module: nn.Module, _incompatible_keys: Any) -> None:
        if hasattr(module, "_eval_weight_cache"):
            module._eval_weight_cache = None

    def invalidate_eval_cache(self) -> None:
        self._eval_weight_cache = None

    def train(self, mode: bool = True):
        self._eval_weight_cache = None
        return super().train(mode)

    def _apply(self, fn):
        self._eval_weight_cache = None
        return super()._apply(fn)

    def _tracked_tensors_for_cache(self) -> tuple[torch.Tensor, ...]:
        raise NotImplementedError

    def _make_eval_cache_key(self, target_dtype: torch.dtype) -> tuple[Any, ...]:
        dev = self.weight.device
        autocast_on = (
            torch.is_autocast_enabled(dev.type)
            if hasattr(torch, "is_autocast_enabled")
            else False
        )
        autocast_dtype = (
            torch.get_autocast_dtype(dev.type)
            if (autocast_on and hasattr(torch, "get_autocast_dtype"))
            else None
        )
        versions = tuple((id(t), getattr(t, "_version", -1)) for t in self._tracked_tensors_for_cache())
        return (str(dev), target_dtype, bool(autocast_on), autocast_dtype, versions)

    def _forward_with_cached_weight(self, x: torch.Tensor) -> torch.Tensor:
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        if (not self.training) and (not torch.is_grad_enabled()):
            key = self._make_eval_cache_key(x.dtype)
            cached = self._eval_weight_cache
            if cached is not None and cached[0] == key:
                return F.linear(x, cached[1], bias)
            w_final = self.compute_effective_weight().to(dtype=x.dtype).detach()
            self._eval_weight_cache = (key, w_final)
            return F.linear(x, w_final, bias)
        if self._eval_weight_cache is not None:
            self._eval_weight_cache = None
        w_final = self.compute_effective_weight().to(dtype=x.dtype)
        return F.linear(x, w_final, bias)


class GIPSDoRALinear(_EvalWeightCacheMixin):
    """DoRA Linear Layer with fixed GIPS directional subspace A and trainable B, m.

    Implements: W' = m * normalize(V + (B @ A_GIPS) * scaling, dim=1)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        a_gips: Optional[torch.Tensor] = None,  # Consensus basis [in_features, rank] or adapter basis [rank, in_features]
        scaling: float = 1.0,
        base_layer: Optional[nn.Linear] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scaling = scaling
        if not (isinstance(rank, int) and 1 <= rank <= min(in_features, out_features)):
            raise ValueError("rank must be a positive integer no larger than in_features or out_features")
        if in_features < 1 or out_features < 1:
            raise ValueError("in_features and out_features must be positive")

        # Initialize base weight
        if base_layer is not None:
            if (base_layer.in_features, base_layer.out_features) != (in_features, out_features):
                raise ValueError("base_layer dimensions do not match in_features/out_features")
            self.weight = base_layer.weight
            self.bias = base_layer.bias
            self.weight.requires_grad = False
            if self.bias is not None:
                self.bias.requires_grad = False
            # Keep trainable adapter parameters and buffers in FP32 to prevent AdamW FP16 NaN/Inf underflow
            adapter_dtype = torch.float32
            w_float = _dequantized_weight(self.weight, adapter_dtype)
            initial_norm = w_float.float().norm(p=2, dim=1).to(dtype=adapter_dtype)
            self.magnitude = nn.Parameter(initial_norm.clone().detach())
        else:
            self.weight = nn.Parameter(torch.empty(out_features, in_features), requires_grad=False)
            nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
            adapter_dtype = torch.float32
            initial_norm = self.weight.float().norm(p=2, dim=1)
            self.magnitude = nn.Parameter(initial_norm.clone().detach())
            self.bias = nn.Parameter(torch.zeros(out_features))

        # Fixed consensus subspace branch (frozen buffer, no gradient)
        if a_gips is None:
            raise ValueError("a_gips must be supplied from compute_consensus_subspace; random bases are not valid")
        basis = torch.as_tensor(a_gips, dtype=adapter_dtype, device=self.weight.device)
        if tuple(basis.shape) == (in_features, rank):
            basis = basis.transpose(0, 1)
        elif tuple(basis.shape) != (rank, in_features):
            raise ValueError(
                f"a_gips shape {tuple(basis.shape)} must be [in_features={in_features}, rank={rank}] "
                f"or [rank={rank}, in_features={in_features}]"
            )
        if not torch.isfinite(basis).all():
            raise ValueError("a_gips must contain only finite values")
        gram = basis.float() @ basis.float().transpose(0, 1)
        identity = torch.eye(rank, dtype=torch.float32, device=basis.device)
        if not torch.allclose(gram, identity, atol=1e-2, rtol=1e-2):
            raise ValueError("a_gips rows must be orthonormal")
        self.register_buffer("A_gips", basis.clone().detach())

        # Trainable low-rank adaptation matrix B
        self.B = nn.Parameter(torch.zeros(out_features, rank, dtype=adapter_dtype, device=self.weight.device))

    def compute_effective_weight(self) -> torch.Tensor:
        """Computes the effective weight W' using magnitude and directional decomposition."""
        adapter_dtype = self.B.dtype
        w_base = _dequantized_weight(self.weight, adapter_dtype)
        delta_w = (self.B @ self.A_gips.to(dtype=adapter_dtype)) * self.scaling
        w_composed = (w_base + delta_w).float()
        # Euclidean norm along input dimension (dim=1) in fp32 for AMP stability
        w_norm = w_composed.norm(p=2, dim=1, keepdim=True)
        w_directional = w_composed / (w_norm + 1e-8)
        w_final = self.magnitude.float().unsqueeze(1) * w_directional
        return w_final.to(dtype=adapter_dtype)

    def _tracked_tensors_for_cache(self) -> tuple[torch.Tensor, ...]:
        return (self.weight, self.A_gips, self.B, self.magnitude)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_with_cached_weight(x)


def _init_frozen_base(
    adapter: nn.Module,
    in_features: int,
    out_features: int,
    base_layer: Optional[nn.Linear],
) -> torch.dtype:
    if base_layer is not None:
        if (base_layer.in_features, base_layer.out_features) != (in_features, out_features):
            raise ValueError("base_layer dimensions do not match in_features/out_features")
        adapter.weight = base_layer.weight
        adapter.bias = base_layer.bias
        adapter.weight.requires_grad = False
        if adapter.bias is not None:
            adapter.bias.requires_grad = False
        return torch.float32
    else:
        adapter.weight = nn.Parameter(torch.empty(out_features, in_features), requires_grad=False)
        nn.init.kaiming_uniform_(adapter.weight, a=math.sqrt(5))
        adapter.bias = nn.Parameter(torch.zeros(out_features))
        return torch.float32


class StandardDoRALinear(_EvalWeightCacheMixin):
    """Standard DoRA ablation layer with trainable A, B, and magnitude vector."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        scaling: float = 1.0,
        base_layer: Optional[nn.Linear] = None,
    ):
        super().__init__()
        if not (isinstance(rank, int) and 1 <= rank <= min(in_features, out_features)):
            raise ValueError("rank must be a positive integer no larger than in_features or out_features")
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scaling = scaling
        adapter_dtype = _init_frozen_base(self, in_features, out_features, base_layer)
        w_float = _dequantized_weight(self.weight, adapter_dtype)
        self.magnitude = nn.Parameter(w_float.float().norm(p=2, dim=1).to(dtype=adapter_dtype).clone().detach())
        self.A = nn.Parameter(torch.empty(rank, in_features, dtype=adapter_dtype, device=self.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(out_features, rank, dtype=adapter_dtype, device=self.weight.device))

    def compute_effective_weight(self) -> torch.Tensor:
        adapter_dtype = self.B.dtype
        w_base = _dequantized_weight(self.weight, adapter_dtype)
        delta_w = (self.B @ self.A) * self.scaling
        w_composed = (w_base + delta_w).float()
        w_norm = w_composed.norm(p=2, dim=1, keepdim=True)
        w_final = self.magnitude.float().unsqueeze(1) * (w_composed / (w_norm + 1e-8))
        return w_final.to(dtype=adapter_dtype)

    def _tracked_tensors_for_cache(self) -> tuple[torch.Tensor, ...]:
        return (self.weight, self.A, self.B, self.magnitude)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_with_cached_weight(x)


class GIPSAnchoredDoRALinear(_EvalWeightCacheMixin):
    """GIPS-Anchored Soft DoRA layer: initializes A in span(Q_GIPS) and regularizes orthogonal drift."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        a_gips: Optional[torch.Tensor] = None,
        scaling: float = 1.0,
        base_layer: Optional[nn.Linear] = None,
    ):
        super().__init__()
        if not (isinstance(rank, int) and 1 <= rank <= min(in_features, out_features)):
            raise ValueError("rank must be a positive integer no larger than in_features or out_features")
        if in_features < 1 or out_features < 1:
            raise ValueError("in_features and out_features must be positive")
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scaling = scaling
        adapter_dtype = _init_frozen_base(self, in_features, out_features, base_layer)
        w_float = _dequantized_weight(self.weight, adapter_dtype)
        self.magnitude = nn.Parameter(w_float.float().norm(p=2, dim=1).to(dtype=adapter_dtype).clone().detach())

        if a_gips is None:
            raise ValueError("a_gips must be supplied from compute_consensus_subspace; random bases are not valid")
        basis = torch.as_tensor(a_gips, dtype=adapter_dtype, device=self.weight.device)
        if tuple(basis.shape) == (in_features, rank):
            basis = basis.transpose(0, 1)
        elif tuple(basis.shape) != (rank, in_features):
            raise ValueError(
                f"a_gips shape {tuple(basis.shape)} must be [in_features={in_features}, rank={rank}] "
                f"or [rank={rank}, in_features={in_features}]"
            )
        if not torch.isfinite(basis).all():
            raise ValueError("a_gips must contain only finite values")
        gram = basis.float() @ basis.float().transpose(0, 1)
        identity = torch.eye(rank, dtype=torch.float32, device=basis.device)
        if not torch.allclose(gram, identity, atol=1e-2, rtol=1e-2):
            raise ValueError("a_gips rows must be orthonormal")
        self.register_buffer("Q_gips", basis.clone().detach())

        # Match Kaiming uniform expected row norm (1/sqrt(3)) while lying 100% inside span(Q_gips)
        init_scale = 1.0 / math.sqrt(3.0)
        self.A = nn.Parameter((basis * init_scale).clone().detach())
        self.B = nn.Parameter(torch.zeros(out_features, rank, dtype=adapter_dtype, device=self.weight.device))

    def compute_effective_weight(self) -> torch.Tensor:
        adapter_dtype = self.B.dtype
        w_base = _dequantized_weight(self.weight, adapter_dtype)
        delta_w = (self.B @ self.A) * self.scaling
        w_composed = (w_base + delta_w).float()
        w_norm = w_composed.norm(p=2, dim=1, keepdim=True)
        w_final = self.magnitude.float().unsqueeze(1) * (w_composed / (w_norm + 1e-8))
        return w_final.to(dtype=adapter_dtype)

    def _tracked_tensors_for_cache(self) -> tuple[torch.Tensor, ...]:
        return (self.weight, self.A, self.B, self.magnitude)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_with_cached_weight(x)

    def subspace_anchor_loss(self) -> torch.Tensor:
        """Normalized Frobenius penalty ||A (I - Q^T Q)||_F^2 / rank against orthogonal drift."""
        a_f = self.A.float()
        q_f = self.Q_gips.float()
        proj = (a_f @ q_f.transpose(0, 1)) @ q_f
        ortho = a_f - proj
        return ortho.pow(2).sum() / float(self.rank)


def compute_gips_anchor_loss(*modules: Optional[nn.Module]) -> torch.Tensor:
    """Compute mean subspace anchor loss across all GIPSAnchoredDoRALinear adapters."""
    losses = []
    ref_device: Optional[torch.device] = None
    for root in modules:
        if root is None:
            continue
        if ref_device is None:
            for p in root.parameters():
                ref_device = p.device
                break
        for mod in root.modules():
            if isinstance(mod, GIPSAnchoredDoRALinear):
                losses.append(mod.subspace_anchor_loss())
    if not losses:
        return torch.zeros((), dtype=torch.float32, device=ref_device or torch.device("cpu"))
    return torch.stack(losses).mean()


class LoRALinear(BaseAdapter):
    """Standard LoRA ablation layer with trainable A and B (no magnitude decoupling)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        scaling: float = 1.0,
        base_layer: Optional[nn.Linear] = None,
    ):
        super().__init__()
        if not (isinstance(rank, int) and 1 <= rank <= min(in_features, out_features)):
            raise ValueError("rank must be a positive integer no larger than in_features or out_features")
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scaling = scaling
        adapter_dtype = _init_frozen_base(self, in_features, out_features, base_layer)
        self.A = nn.Parameter(torch.empty(rank, in_features, dtype=adapter_dtype, device=self.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(out_features, rank, dtype=adapter_dtype, device=self.weight.device))

    def compute_effective_weight(self) -> torch.Tensor:
        adapter_dtype = self.B.dtype
        w_base = _dequantized_weight(self.weight, adapter_dtype)
        return w_base + (self.B @ self.A) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        w_base = _dequantized_weight(self.weight, x.dtype)
        base_out = F.linear(x, w_base, bias)
        lora_out = F.linear(
            F.linear(x, self.A.to(dtype=x.dtype)),
            self.B.to(dtype=x.dtype),
        ) * self.scaling
        return base_out + lora_out


def build_adapter_linear(
    adapter_mode: str,
    in_features: int,
    out_features: int,
    rank: int,
    a_gips: Optional[torch.Tensor] = None,
    scaling: float = 1.0,
    base_layer: Optional[nn.Linear] = None,
    seed: int = 42,
) -> BaseAdapter:
    """Instantiate one of the 4 ablation adapter linear modules."""
    if adapter_mode not in VALID_ADAPTER_MODES:
        raise ValueError(f"Unsupported adapter_mode {adapter_mode!r}; expected one of {VALID_ADAPTER_MODES}")
    if adapter_mode == "gips_dora":
        return GIPSDoRALinear(
            in_features=in_features,
            out_features=out_features,
            rank=rank,
            a_gips=a_gips,
            scaling=scaling,
            base_layer=base_layer,
        )
    if adapter_mode == "gips_dora_soft":
        return GIPSAnchoredDoRALinear(
            in_features=in_features,
            out_features=out_features,
            rank=rank,
            a_gips=a_gips,
            scaling=scaling,
            base_layer=base_layer,
        )
    if adapter_mode == "random_fixed_dora":
        ref_dtype = torch.float32
        ref_device = base_layer.weight.device if base_layer is not None else None
        basis = (
            a_gips
            if a_gips is not None
            else make_random_orthonormal_basis(in_features, rank, seed=seed, dtype=ref_dtype, device=ref_device)
        )
        return GIPSDoRALinear(
            in_features=in_features,
            out_features=out_features,
            rank=rank,
            a_gips=basis,
            scaling=scaling,
            base_layer=base_layer,
        )
    if adapter_mode == "dora":
        return StandardDoRALinear(
            in_features=in_features,
            out_features=out_features,
            rank=rank,
            scaling=scaling,
            base_layer=base_layer,
        )
    return LoRALinear(
        in_features=in_features,
        out_features=out_features,
        rank=rank,
        scaling=scaling,
        base_layer=base_layer,
    )


def _locate_transformer_layers(encoder: nn.Module) -> Optional[nn.ModuleList]:
    for attr_path in (
        ("encoder", "layer"),
        ("layers",),
        ("transformer", "layer"),
        ("model", "layers"),
        ("base_model", "encoder", "layer"),
    ):
        cur: Any = encoder
        ok = True
        for attr in attr_path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList) and len(cur) > 0:
            return cur
    return None


def locate_target_linear_modules(
    encoder: nn.Module,
    num_layers: int,
    target_module_names: tuple = ("query", "key", "value", "q_proj", "k_proj", "v_proj", "o_proj"),
    *,
    required_in_features: Optional[int] = None,
    min_out_features: int = 1,
) -> dict[str, tuple[int, str, nn.Module]]:
    """Locate target attention Linear modules across the last `num_layers` transformer blocks."""
    if num_layers <= 0:
        return {}
    layers = _locate_transformer_layers(encoder)
    if layers is None:
        return {}
    target_layers = list(layers)[-num_layers:]
    start_idx = max(0, len(layers) - len(target_layers))
    found: dict[str, tuple[int, str, nn.Module]] = {}
    for offset, layer in enumerate(target_layers):
        layer_idx = start_idx + offset
        for sub_name, sub_mod in layer.named_modules():
            if not sub_name:
                continue
            leaf = sub_name.rsplit(".", 1)[-1]
            if leaf not in target_module_names or not isinstance(sub_mod, nn.Linear):
                continue
            if required_in_features is not None and sub_mod.in_features != required_in_features:
                continue
            if sub_mod.out_features < min_out_features:
                continue
            found[f"layer.{layer_idx}.{sub_name}"] = (layer_idx, sub_name, sub_mod)
    return found


def inject_gips_dora_into_backbone(
    encoder: nn.Module,
    a_gips: Optional[torch.Tensor],
    rank: int,
    num_layers: int = 0,
    target_module_names: tuple = ("query", "key", "value", "q_proj", "k_proj", "v_proj", "o_proj"),
    adapter_mode: str = "gips_dora",
    seed: int = 42,
    a_gips_by_layer: Optional[Mapping[int, torch.Tensor]] = None,
    a_gips_by_module: Optional[Mapping[str, torch.Tensor]] = None,
) -> list[str]:
    """Wrap the last `num_layers` square attention projections with the chosen adapter."""
    if num_layers <= 0:
        return []
    if adapter_mode not in VALID_ADAPTER_MODES:
        raise ValueError(f"Unsupported adapter_mode {adapter_mode!r}; expected one of {VALID_ADAPTER_MODES}")
    layers = _locate_transformer_layers(encoder)
    if layers is None:
        raise ValueError("Could not locate transformer layer list in encoder for GIPS-DoRA injection")

    target_layers = list(layers)[-num_layers:]
    start_idx = max(0, len(layers) - len(target_layers))
    injected: list[str] = []

    for offset, layer in enumerate(target_layers):
        layer_idx = start_idx + offset
        layer_basis = (
            a_gips_by_layer[layer_idx]
            if a_gips_by_layer is not None and layer_idx in a_gips_by_layer
            else a_gips
        )
        replacements = []
        for sub_name, sub_mod in layer.named_modules():
            if not sub_name:
                continue
            leaf = sub_name.rsplit(".", 1)[-1]
            if leaf not in target_module_names or not isinstance(sub_mod, nn.Linear):
                continue
            module_key = f"layer.{layer_idx}.{sub_name}"
            module_basis = (
                a_gips_by_module[module_key]
                if a_gips_by_module is not None and module_key in a_gips_by_module
                else layer_basis
            )
            basis_dim: Optional[int] = None
            if module_basis is not None:
                basis_dim = module_basis.shape[0] if module_basis.shape[1] == rank else module_basis.shape[1]
            if basis_dim is not None and sub_mod.in_features != basis_dim:
                continue
            if sub_mod.out_features < rank:
                continue
            replacements.append((sub_name, sub_mod, module_basis, module_key))
        for sub_name, sub_mod, module_basis, module_key in replacements:
            adapter = build_adapter_linear(
                adapter_mode=adapter_mode,
                in_features=sub_mod.in_features,
                out_features=sub_mod.out_features,
                rank=rank,
                a_gips=module_basis,
                base_layer=sub_mod,
                seed=seed,
            )
            parent = layer
            parts = sub_name.split(".")
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], adapter)
            injected.append(module_key)

    return injected
