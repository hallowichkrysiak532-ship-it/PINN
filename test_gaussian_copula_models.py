import numpy as np
import pytest

from gaussian_copula_models import (
    blend_correlations,
    fit_shrunk_correlation,
    gaussian_copula_log_density,
    select_global_blend_alpha,
)


def scores(n=30, d=4, seed=1):
    rng = np.random.default_rng(seed)
    value = rng.standard_normal((n, d))
    return (value - value.mean(0)) / value.std(0)


def corr(rho):
    return np.array([[1.0, rho], [rho, 1.0]])


def test_fit_is_correlation_and_does_not_mutate():
    value = scores()
    original = value.copy()
    fitted = fit_shrunk_correlation(value)
    assert np.array_equal(value, original)
    assert np.allclose(fitted, fitted.T)
    assert np.array_equal(np.diag(fitted), np.ones(4))
    assert np.linalg.eigvalsh(fitted).min() > 0


def test_fit_rejects_constant_nonfinite_and_shapes():
    value = scores()
    value[:, 0] = 2.0
    with pytest.raises(ValueError):
        fit_shrunk_correlation(value)
    value = scores()
    value[0, 0] = np.nan
    with pytest.raises(ValueError):
        fit_shrunk_correlation(value)
    with pytest.raises(ValueError):
        fit_shrunk_correlation(np.ones((3, 3)))
    with pytest.raises(ValueError):
        fit_shrunk_correlation(np.ones((10, 1)))


def test_identity_log_density_is_zero():
    assert np.allclose(gaussian_copula_log_density(scores(), np.eye(4)), 0.0)


def test_log_density_matches_direct_formula():
    correlation = corr(0.5)
    value = np.array([[0.3, -1.2], [2.0, 0.4], [-0.7, 0.9]])
    expected = -0.5 * np.linalg.slogdet(correlation)[1] - 0.5 * np.einsum(
        "ij,jk,ik->i", value, np.linalg.inv(correlation) - np.eye(2), value
    )
    assert np.allclose(gaussian_copula_log_density(value, correlation), expected)


@pytest.mark.parametrize(
    "bad",
    [
        np.array([[1.0, 0.9], [0.1, 1.0]]),
        np.array([[1.5, 0.1], [0.1, 1.0]]),
        np.array([[1.0, 1.2], [1.2, 1.0]]),
        np.array([[1.0, np.nan], [np.nan, 1.0]]),
    ],
)
def test_log_density_rejects_invalid_correlations(bad):
    with pytest.raises(ValueError):
        gaussian_copula_log_density(np.ones((2, 2)), bad)


def test_blend_endpoints_and_interior():
    low, high = corr(0.2), corr(0.8)
    assert np.allclose(blend_correlations(low, high, 0.0), low)
    assert np.allclose(blend_correlations(low, high, 1.0), high)
    assert np.allclose(blend_correlations(low, high, 0.5), corr(0.5))


@pytest.mark.parametrize("alpha", [-0.1, 1.1, np.nan, np.inf])
def test_blend_rejects_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        blend_correlations(np.eye(2), np.eye(2), alpha)


def test_selector_tie_chooses_smallest_alpha():
    specific = {"A": np.eye(2), "B": np.eye(2)}
    validation = {"A": scores(10, 2, 2), "B": scores(12, 2, 3)}
    selected, diagnostic = select_global_blend_alpha(
        np.eye(2), specific, validation, [0.0, 0.5, 1.0]
    )
    assert selected == 0.0
    assert diagnostic["total_validation_rows"] == 22


def test_selector_can_choose_source_specific_structure():
    rng = np.random.default_rng(5)
    base_a = rng.multivariate_normal([0, 0], corr(0.8), size=200)
    base_b = rng.multivariate_normal([0, 0], corr(-0.8), size=200)
    specific = {"A": corr(0.8), "B": corr(-0.8)}
    selected, diagnostic = select_global_blend_alpha(
        np.eye(2), specific, {"A": base_a, "B": base_b}, [0.0, 0.5, 1.0]
    )
    assert selected > 0.0
    assert diagnostic["mean_scores"][1] > diagnostic["mean_scores"][0]


@pytest.mark.parametrize(
    "grid", [[], [0.5, 0.5], [0.7, 0.2], [-0.1, 0.5], [0.5, 1.2], [np.nan, 0.5]]
)
def test_selector_rejects_bad_grid(grid):
    with pytest.raises(ValueError):
        select_global_blend_alpha(
            np.eye(2), {"A": np.eye(2)}, {"A": scores(10, 2)}, grid
        )


def test_selector_rejects_key_and_dimension_mismatch():
    with pytest.raises(ValueError):
        select_global_blend_alpha(
            np.eye(2), {"A": np.eye(2)}, {"B": scores(10, 2)}, [0, 1]
        )
    with pytest.raises(ValueError):
        select_global_blend_alpha(
            np.eye(3), {"A": np.eye(2)}, {"A": scores(10, 2)}, [0, 1]
        )
