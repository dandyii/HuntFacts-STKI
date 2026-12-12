import numpy as np
import pytest

from evaluation_stats import (
    bootstrap_mean_difference_ci,
    holm_adjust,
    ndcg_at_k,
    paired_randomization_test,
)


def test_ndcg_at_k_uses_binary_relevance_and_ideal_order():
    score = ndcg_at_k(["a", "x", "b"], {"a", "b", "c"}, k=3)
    expected = (1.0 + 1.0 / np.log2(4)) / (
        1.0 + 1.0 / np.log2(3) + 1.0 / np.log2(4)
    )

    assert score == pytest.approx(expected)


def test_paired_randomization_is_two_sided_and_reproducible():
    reference = [0.0, 0.0]
    candidate = [1.0, 1.0]

    first = paired_randomization_test(reference, candidate, n_permutations=10_000, seed=7)
    second = paired_randomization_test(reference, candidate, n_permutations=10_000, seed=7)

    assert first == second
    assert first["mean_difference"] == 1.0
    assert 0.0 < first["p_value"] <= 1.0


def test_bootstrap_interval_contains_mean_difference():
    result = bootstrap_mean_difference_ci(
        [0.1, 0.2, 0.3],
        [0.2, 0.4, 0.5],
        n_bootstrap=2_000,
        seed=3,
    )

    assert result["ci_lower"] <= result["mean_difference"] <= result["ci_upper"]


def test_holm_adjustment_preserves_comparison_order_and_nan():
    adjusted = holm_adjust([0.01, 0.04, 0.03, np.nan])

    np.testing.assert_allclose(adjusted[:3], [0.03, 0.06, 0.06])
    assert np.isnan(adjusted[3])
