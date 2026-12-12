"""Evaluation metrics and paired significance utilities."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import TypeVar

import numpy as np


DocId = TypeVar("DocId", int, str)


def ndcg_at_k(
    ranked_doc_ids: Sequence[DocId],
    relevant_doc_ids: Collection[DocId],
    k: int = 10,
) -> float:
    """Compute binary-relevance nDCG at k."""
    if k <= 0:
        raise ValueError("k harus lebih besar dari nol.")
    relevant = set(relevant_doc_ids)
    if not relevant:
        return 0.0

    discounts = 1.0 / np.log2(np.arange(2, min(k, len(ranked_doc_ids)) + 2))
    dcg = sum(
        float(discounts[position])
        for position, doc_id in enumerate(ranked_doc_ids[:k])
        if doc_id in relevant
    )
    ideal_hits = min(k, len(relevant))
    ideal_dcg = float(np.sum(1.0 / np.log2(np.arange(2, ideal_hits + 2))))
    return dcg / ideal_dcg


def _paired_differences(
    reference: Sequence[float],
    candidate: Sequence[float],
) -> np.ndarray:
    reference_values = np.asarray(reference, dtype=np.float64)
    candidate_values = np.asarray(candidate, dtype=np.float64)
    if reference_values.ndim != 1 or candidate_values.ndim != 1:
        raise ValueError("Nilai berpasangan harus berupa array 1D.")
    if reference_values.shape != candidate_values.shape or not reference_values.size:
        raise ValueError("Jumlah pasangan harus sama dan tidak boleh kosong.")
    if not np.isfinite(reference_values).all() or not np.isfinite(candidate_values).all():
        raise ValueError("Nilai berpasangan harus finite.")
    return candidate_values - reference_values


def paired_randomization_test(
    reference: Sequence[float],
    candidate: Sequence[float],
    n_permutations: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Two-sided paired sign-flip randomization test on per-query metric values."""
    if n_permutations <= 0:
        raise ValueError("n_permutations harus lebih besar dari nol.")
    differences = _paired_differences(reference, candidate)
    observed = abs(float(differences.mean()))
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, differences.size))
    permuted_means = np.abs((signs * differences).mean(axis=1))
    exceedances = int(np.count_nonzero(permuted_means >= observed))
    p_value = (exceedances + 1) / (n_permutations + 1)
    return {
        "mean_difference": float(differences.mean()),
        "p_value": float(p_value),
    }


def bootstrap_mean_difference_ci(
    reference: Sequence[float],
    candidate: Sequence[float],
    n_bootstrap: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Percentile bootstrap confidence interval for the paired mean difference."""
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap harus lebih besar dari nol.")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level harus berada di antara 0 dan 1.")
    differences = _paired_differences(reference, candidate)
    rng = np.random.default_rng(seed)
    sample_indexes = rng.integers(0, differences.size, size=(n_bootstrap, differences.size))
    bootstrap_means = differences[sample_indexes].mean(axis=1)
    tail = (1.0 - confidence_level) / 2.0
    lower, upper = np.quantile(bootstrap_means, [tail, 1.0 - tail])
    return {
        "mean_difference": float(differences.mean()),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
    }


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Return Holm-Bonferroni adjusted p-values, preserving NaN entries."""
    values = np.asarray(p_values, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("p_values harus berupa array 1D.")
    valid_mask = np.isfinite(values)
    valid_values = values[valid_mask]
    if np.any((valid_values < 0.0) | (valid_values > 1.0)):
        raise ValueError("p-value harus berada pada rentang 0 sampai 1.")

    adjusted = np.full(values.shape, np.nan, dtype=np.float64)
    if not valid_values.size:
        return adjusted
    order = np.argsort(valid_values, kind="stable")
    sorted_values = valid_values[order]
    factors = valid_values.size - np.arange(valid_values.size)
    sorted_adjusted = np.maximum.accumulate(np.minimum(1.0, factors * sorted_values))
    valid_positions = np.flatnonzero(valid_mask)
    adjusted[valid_positions[order]] = sorted_adjusted
    return adjusted
