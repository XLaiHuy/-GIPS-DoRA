"""Generator-Invariant Provenance Subspace (GIPS) computation and pair differences."""

from typing import Any, Dict, Optional

import numpy as np


def _validate_matrix(matrix: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(matrix)
    if value.ndim != 2 or min(value.shape, default=0) < 1:
        raise ValueError(f"{name} must be a non-empty 2D matrix, got shape {value.shape}")
    if not np.isrealobj(value):
        raise ValueError(f"{name} must contain real-valued features")
    if not np.issubdtype(value.dtype, np.floating):
        value = value.astype(np.float64)
    elif value.dtype.itemsize < 4:
        value = value.astype(np.float32)
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")
    return value


def _require_numerical_rank(singular_values: np.ndarray, rank: int, shape: tuple[int, int], name: str) -> None:
    if singular_values.size < rank or singular_values[0] <= 0:
        raise ValueError(f"{name} has no usable variation for rank={rank}")
    tolerance = np.finfo(singular_values.dtype).eps * max(shape) * singular_values[0]
    if singular_values[rank - 1] <= tolerance:
        raise ValueError(
            f"{name} has numerical rank below requested rank={rank}; lower --rank or add paired data"
        )


def _numerical_rank_count(singular_values: np.ndarray, shape: tuple[int, int]) -> int:
    if singular_values.size == 0 or singular_values[0] <= 0:
        return 0
    tolerance = np.finfo(singular_values.dtype).eps * max(shape) * singular_values[0]
    return int(np.sum(singular_values > tolerance))


def normalize_pair_diff_rows(
    matrix: np.ndarray,
    *,
    directional: bool = False,
    damping_ratio: float = 0.1,
    min_tau: float = 1e-6,
    name: str = "diff_matrix",
) -> tuple[np.ndarray, Dict[str, Any]]:
    """Apply zero-safe Tikhonov-damped spherical row normalization in float64."""
    val = _validate_matrix(matrix, name)
    val64 = val.astype(np.float64, copy=False)
    norms = np.linalg.norm(val64, axis=1, keepdims=True)
    zero_mask = norms[:, 0] <= 1e-12
    zero_count = int(np.sum(zero_mask))
    zero_frac = float(zero_count / max(1, val64.shape[0]))
    if not directional:
        return val.astype(np.float32, copy=False), {
            "directional": False,
            "zero_row_count": zero_count,
            "zero_row_fraction": zero_frac,
            "tau": 0.0,
        }
    pos_norms = norms[~zero_mask, 0]
    if pos_norms.size == 0:
        raise ValueError(f"{name} has all zero paired-difference rows; cannot compute directional GIPS subspace")
    median_pos = float(np.median(pos_norms))
    tau = float(max(float(damping_ratio) * median_pos, float(min_tau)))
    denom = np.sqrt(norms * norms + tau * tau)
    normed = np.zeros_like(val64)
    nonzero_mask = ~zero_mask
    normed[nonzero_mask] = val64[nonzero_mask] / denom[nonzero_mask]
    if not np.isfinite(normed).all():
        raise ValueError(f"{name} produced non-finite values after directional normalization")
    return normed.astype(np.float32), {
        "directional": True,
        "zero_row_count": zero_count,
        "zero_row_fraction": zero_frac,
        "median_positive_norm": median_pos,
        "tau": tau,
    }


def _top_right_singular_vectors(
    matrix: np.ndarray,
    rank: int,
    *,
    oversamples: int = 10,
    power_iterations: int = 2,
    random_state: int = 42,
) -> np.ndarray:
    """Return a [features, rank] right-singular basis with bounded workspace."""
    value = _validate_matrix(matrix, "diff_matrix")
    rows, features = value.shape
    if rank < 1 or rank > min(rows, features):
        raise ValueError(
            f"Matrix shape {value.shape} cannot support rank {rank}; rank must be in [1, min(shape)={min(rows, features)}], got {rank} for {value.shape}"
        )

    # Exact SVD is cheaper and deterministic for small matrices. For large
    # training matrices, the randomized range finder avoids a full d x d U/V.
    if min(rows, features) <= max(64, rank + oversamples):
        _, singular_values, vh = np.linalg.svd(value, full_matrices=False)
        _require_numerical_rank(singular_values, rank, value.shape, "diff_matrix")
        return vh[:rank].T

    sample_rank = min(min(rows, features), rank + max(0, oversamples))
    rng = np.random.default_rng(random_state)
    omega = rng.standard_normal((features, sample_rank)).astype(value.dtype, copy=False)
    q, _ = np.linalg.qr(value @ omega, mode="reduced")

    for _ in range(max(0, power_iterations)):
        z, _ = np.linalg.qr(value.T @ q, mode="reduced")
        q, _ = np.linalg.qr(value @ z, mode="reduced")

    compressed = q.T @ value
    _, singular_values, vh = np.linalg.svd(compressed, full_matrices=False)
    _require_numerical_rank(singular_values, rank, compressed.shape, "randomized diff_matrix")
    return vh[:rank].T


class PairDiffExtractor:
    """Extract representation difference vectors between human and counterfactual text."""

    def __init__(self, encoder: Optional[Any] = None):
        self.encoder = encoder

    def extract_pair_diff(
        self,
        human_embedding: np.ndarray,
        counterfactual_embedding: np.ndarray,
    ) -> np.ndarray:
        human = np.asarray(human_embedding)
        counterfactual = np.asarray(counterfactual_embedding)
        if human.shape != counterfactual.shape:
            raise ValueError(f"Embedding shape mismatch: {human.shape} vs {counterfactual.shape}")
        if not np.isfinite(human).all() or not np.isfinite(counterfactual).all():
            raise ValueError("Embeddings must contain only finite values")
        return counterfactual - human

    def extract_diff_matrix(
        self,
        human_embeddings: np.ndarray,
        counterfactual_embeddings: np.ndarray,
    ) -> np.ndarray:
        human = np.asarray(human_embeddings)
        counterfactual = np.asarray(counterfactual_embeddings)
        if human.shape != counterfactual.shape:
            raise ValueError(f"Embedding shape mismatch: {human.shape} vs {counterfactual.shape}")
        if human.ndim != 2 or human.shape[0] < 1 or human.shape[1] < 1:
            raise ValueError(f"Embeddings must be non-empty 2D matrices, got {human.shape}")
        if not np.isfinite(human).all() or not np.isfinite(counterfactual).all():
            raise ValueError("Embeddings must contain only finite values")
        return counterfactual - human


class GIPSSubspaceComputer:
    """Computes generator-specific and consensus bases without dense projectors."""

    def __init__(
        self,
        rank: int = 16,
        oversamples: int = 10,
        power_iterations: int = 2,
        random_state: int = 42,
        center: bool = False,
        directional: bool = False,
    ):
        if not isinstance(rank, int) or rank < 1:
            raise ValueError("rank must be a positive integer")
        if oversamples < 0 or power_iterations < 0:
            raise ValueError("oversamples and power_iterations must be non-negative")
        self.rank = rank
        self.oversamples = oversamples
        self.power_iterations = power_iterations
        self.random_state = random_state
        self.center = center
        self.directional = bool(directional)

    def compute_generator_subspace(self, diff_matrix: np.ndarray) -> np.ndarray:
        """Compute top-r right singular vectors using randomized truncated SVD."""
        value, _ = normalize_pair_diff_rows(diff_matrix, directional=self.directional, name="diff_matrix")
        if self.center:
            value = value - value.mean(axis=0, keepdims=True)
        return _top_right_singular_vectors(
            value,
            self.rank,
            oversamples=self.oversamples,
            power_iterations=self.power_iterations,
            random_state=self.random_state,
        )

    def compute_consensus(self, diff_matrices: Dict[str, np.ndarray]) -> np.ndarray:
        """Compute the consensus basis across generator families."""
        return compute_consensus_subspace(
            diff_matrices,
            rank=self.rank,
            oversamples=self.oversamples,
            power_iterations=self.power_iterations,
            random_state=self.random_state,
            center=self.center,
            directional=self.directional,
        )


def compute_consensus_subspace(
    diff_matrices: Dict[str, np.ndarray],
    rank: int = 16,
    *,
    oversamples: int = 10,
    power_iterations: int = 2,
    random_state: int = 42,
    center: bool = False,
    directional: bool = False,
) -> np.ndarray:
    """Compute principal consensus directions without allocating d x d projectors.

    For each generator matrix, its top-r right singular basis is Q_g. Concatenating
    Q_g / sqrt(G) gives A where A A^T equals the mean projector. The leading left
    singular vectors of A are therefore the same consensus directions as the
    eigenvectors of the mean projector, at a fraction of the memory cost.
    """
    if not diff_matrices:
        raise ValueError("diff_matrices must contain at least one generator matrix")
    if not isinstance(rank, int) or rank < 1:
        raise ValueError("rank must be a positive integer")

    bases = []
    hidden_dim = None
    for index, (generator_name, matrix) in enumerate(diff_matrices.items()):
        value, _ = normalize_pair_diff_rows(
            matrix, directional=directional, name=f"Matrix for {generator_name}"
        )
        if center:
            value = value - value.mean(axis=0, keepdims=True)
        if hidden_dim is None:
            hidden_dim = value.shape[1]
        elif hidden_dim != value.shape[1]:
            raise ValueError(
                f"Inconsistent hidden dimension: expected {hidden_dim}, got {value.shape[1]}"
            )
        basis = _top_right_singular_vectors(
            value,
            rank,
            oversamples=oversamples,
            power_iterations=power_iterations,
            random_state=random_state + index,
        )
        bases.append(basis)

    combined = np.concatenate(bases, axis=1) / np.sqrt(len(bases))
    left_vectors, singular_values, _ = np.linalg.svd(combined, full_matrices=False)
    if singular_values.size < rank or singular_values[rank - 1] <= (
        np.finfo(singular_values.dtype).eps * max(combined.shape) * singular_values[0]
    ):
        raise ValueError(
            f"Generator subspaces have numerical consensus rank below requested rank={rank}"
        )
    return left_vectors[:, :rank]


def analyze_subspace_geometry(
    diff_matrices: Dict[str, np.ndarray],
    consensus_basis: np.ndarray,
    rank: int,
    *,
    center: bool = False,
    directional: bool = False,
    unseen_diff_matrices: Optional[Dict[str, np.ndarray]] = None,
    n_random_trials: int = 50,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compute singular spectra, pairwise principal angles, random baseline, and consensus energy."""
    q_gips = _validate_matrix(consensus_basis, "consensus_basis")
    hidden_dim = q_gips.shape[0]
    eff_rank = q_gips.shape[1]
    random_baseline = float(eff_rank / hidden_dim)

    def _inspect_group(mats: Dict[str, np.ndarray]) -> tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        gen_bases: Dict[str, np.ndarray] = {}
        metrics: Dict[str, Any] = {}
        for name, mat in mats.items():
            val, norm_stats = normalize_pair_diff_rows(
                mat, directional=directional, name=f"Matrix for {name}"
            )
            if center:
                val = val - val.mean(axis=0, keepdims=True)
            total_energy = float(np.sum(val * val))
            proj = val @ q_gips
            proj_energy = float(np.sum(proj * proj))
            energy_ratio = float(proj_energy / total_energy) if total_energy > 0 else 0.0
            _, sv, vh = np.linalg.svd(val, full_matrices=False)
            sv_sq = sv * sv
            sv_total = float(np.sum(sv_sq))
            explained_r = float(np.sum(sv_sq[:eff_rank]) / sv_total) if sv_total > 0 else 0.0
            gen_bases[name] = vh[:eff_rank].T
            metrics[name] = {
                "pair_count": int(val.shape[0]),
                "supported_numerical_rank": _numerical_rank_count(sv, val.shape),
                "zero_row_fraction": norm_stats["zero_row_fraction"],
                "damping_tau": norm_stats["tau"],
                "top_singular_values": [float(x) for x in sv[: min(10, sv.size)]],
                "top_rank_explained_variance": explained_r,
                "consensus_energy_ratio": energy_ratio,
                "gain_over_random": float(energy_ratio / random_baseline) if random_baseline > 0 else 0.0,
            }
        return gen_bases, metrics

    # Monte-Carlo random orthonormal subspace baseline for principal-angle hypothesis testing
    random_principal_angle_baseline: Dict[str, Any] = {}
    rand_mean_deg = 0.0
    rand_std_deg = 1.0
    if int(n_random_trials) > 0:
        rng = np.random.default_rng(random_state)
        rand_means: list[float] = []
        rand_mins: list[float] = []
        rand_cosines: list[float] = []
        for _ in range(int(n_random_trials)):
            qa, _ = np.linalg.qr(rng.standard_normal((hidden_dim, eff_rank)), mode="reduced")
            qb, _ = np.linalg.qr(rng.standard_normal((hidden_dim, eff_rank)), mode="reduced")
            cosines = np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), -1.0, 1.0)
            angles_deg = np.degrees(np.arccos(cosines))
            rand_means.append(float(np.mean(angles_deg)))
            rand_mins.append(float(np.min(angles_deg)))
            rand_cosines.append(float(np.mean(cosines)))

        rand_mean_deg = float(np.mean(rand_means))
        rand_std_deg = float(np.std(rand_means))
        random_principal_angle_baseline = {
            "n_trials": int(n_random_trials),
            "mean_deg": rand_mean_deg,
            "std_deg": rand_std_deg,
            "min_deg": float(np.mean(rand_mins)),
            "mean_cos_similarity": float(np.mean(rand_cosines)),
        }

    seen_bases, seen_metrics = _inspect_group(diff_matrices)
    pairwise_angles: Dict[str, Any] = {}
    seen_names = sorted(seen_bases.keys())
    for i in range(len(seen_names)):
        for j in range(i + 1, len(seen_names)):
            a, b = seen_names[i], seen_names[j]
            cosines = np.linalg.svd(seen_bases[a].T @ seen_bases[b], compute_uv=False)
            cosines = np.clip(cosines, -1.0, 1.0)
            angles_deg = np.degrees(np.arccos(cosines))
            pair_mean = float(np.mean(angles_deg))
            reduction = float(rand_mean_deg - pair_mean) if int(n_random_trials) > 0 else 0.0
            pairwise_angles[f"{a}__vs__{b}"] = {
                "mean_principal_angle_deg": pair_mean,
                "min_principal_angle_deg": float(np.min(angles_deg)),
                "max_principal_angle_deg": float(np.max(angles_deg)),
                "mean_cos_similarity": float(np.mean(cosines)),
                "angle_reduction_vs_random_deg": reduction,
                "z_score_vs_random": float(reduction / max(rand_std_deg, 1e-6)) if int(n_random_trials) > 0 else 0.0,
            }

    unseen_metrics: Dict[str, Any] = {}
    if unseen_diff_matrices:
        _, unseen_metrics = _inspect_group(unseen_diff_matrices)

    return {
        "center": center,
        "directional": bool(directional),
        "hidden_dim": int(hidden_dim),
        "rank": int(eff_rank),
        "random_subspace_baseline": random_baseline,
        "random_principal_angle_baseline": random_principal_angle_baseline,
        "seen_generators": seen_metrics,
        "pairwise_principal_angles": pairwise_angles,
        "unseen_generators": unseen_metrics,
    }
