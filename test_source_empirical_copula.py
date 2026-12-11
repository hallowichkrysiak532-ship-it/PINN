"""Focused tests for source_empirical_copula."""

import inspect
import numpy as np
import pytest
from scipy.special import ndtri
from scipy.stats import rankdata, spearmanr
from source_empirical_copula import (
    apply_reference_ecdf, fit_reference_ecdf, normal_scores,
    offdiagonal_dependence, pseudo_observations)


def _sample():
    return np.array([[.5, 1, 2], [1.5, 2, 1], [2.5, 1.5, 3], [3.5, 3, 2.5],
                     [4.5, 2.5, 4], [5.5, 4, 1.5], [6.5, 3.5, 3.5], [7.5, 5, 5]])


def test_pseudo_observations_grid_ties_and_invariance():
    x = np.arange(8.).reshape(-1, 1)*1.7+.3
    np.testing.assert_allclose(np.sort(pseudo_observations(x)[:, 0]), (np.arange(8)+.5)/8)
    np.testing.assert_allclose(pseudo_observations([[1], [2], [2], [3]])[:, 0], [.125, .5, .5, .875])
    x = _sample()
    transformed = np.column_stack([3*x[:, 0]+1, np.exp(x[:, 1]), x[:, 2]**3])
    np.testing.assert_allclose(pseudo_observations(x), pseudo_observations(transformed))


@pytest.mark.parametrize("bad", [np.ones(5), np.ones((2, 3, 4)), np.ones((3, 2)),
    np.array([[np.nan, 1], [2, 3], [4, 5], [6, 7]]),
    np.array([[np.inf, 1], [2, 3], [4, 5], [6, 7]])])
def test_pseudo_observations_rejects_invalid(bad):
    with pytest.raises((ValueError, TypeError)):
        pseudo_observations(bad)


def test_reference_fit_is_single_argument_sorted_copy():
    assert len(inspect.signature(fit_reference_ecdf).parameters) == 1
    ref = np.array([[3., 5], [1, 2], [4, 4], [2, 3]])
    original = ref.copy()
    fitted = fit_reference_ecdf(ref)
    np.testing.assert_array_equal(fitted, np.sort(ref, axis=0))
    fitted[0, 0] = -999
    np.testing.assert_array_equal(ref, original)


def test_reference_ecdf_hand_computed_affine_and_no_mutation():
    ref = fit_reference_ecdf(np.tile(np.array([5., 2, 1, 2])[:, None], (1, 2)))
    evaluation = np.array([[0., 0], [2, 2], [3, 3], [6, 6]])
    expected = np.tile(np.array([.1, .5, .7, .9])[:, None], (1, 2))
    np.testing.assert_allclose(apply_reference_ecdf(evaluation, ref), expected)
    before = ref.copy()
    u = apply_reference_ecdf(evaluation, ref)
    u2 = apply_reference_ecdf(2*evaluation+3, fit_reference_ecdf(2*ref+3))
    np.testing.assert_allclose(u, u2)
    np.testing.assert_array_equal(ref, before)


@pytest.mark.parametrize("evaluation,ref", [
    (np.ones((2, 3)), np.ones((5, 2))),
    (np.ones((2, 2)), np.array([[2., 1], [1, 2], [3, 3], [4, 4]])),
    (np.ones((2, 2)), np.ones((3, 2))),
    (np.array([[np.nan, 1], [2, 3]]), np.array([[1., 1], [2, 2], [3, 3], [4, 4]])),
    (np.ones((2, 2)), np.array([[1., np.inf], [2, 2], [3, 3], [4, 4]])),
    (np.ones(3), np.ones((4, 3))), (np.ones((2, 2)), np.ones(4))])
def test_reference_ecdf_rejects_invalid(evaluation, ref):
    with pytest.raises((ValueError, TypeError)):
        apply_reference_ecdf(evaluation, ref)


def test_normal_scores_and_boundaries():
    u = np.array([[.05, .25], [.5, .75], [.9, .999], [.001, .6]])
    np.testing.assert_allclose(normal_scores(u), ndtri(u))
    for bad in (np.array([[0., .5], [.25, .75]]), np.array([[1., .5], [.25, .75]]),
                np.array([[np.nan, .5], [.25, .75]]), np.ones(4)*.5):
        with pytest.raises(ValueError):
            normal_scores(bad)


def test_dependence_matches_independent_calculation_and_rejects_constant():
    x = np.array([[1., 2, 5], [1, 4, 3], [3, 1, 4], [2, 3, 5], [4, 5, 1], [0, 2, 2]])
    out = offdiagonal_dependence(x)
    iu = np.triu_indices(3, 1)
    np.testing.assert_allclose(out['pearson'], np.corrcoef(x, rowvar=False)[iu])
    np.testing.assert_allclose(out['spearman'], spearmanr(x).correlation[iu])
    ranked = np.column_stack([rankdata(x[:, j], method='average') for j in range(3)])
    np.testing.assert_allclose(out['spearman'], np.corrcoef(ranked, rowvar=False)[iu])
    with pytest.raises(ValueError):
        offdiagonal_dependence(np.array([[1., 2], [1, 3], [1, 4], [1, 5]]))
