"""Statistical contracts for the local source-only magnitude audit."""
import numpy as np
import pytest
from scipy import integrate, stats

import source_distribution_step1 as audit


def test_logit_density_preserves_probability_mass_and_quantiles():
    params = (.4, 1.2)
    mass = integrate.quad(lambda x: np.exp(audit.logpdf(x, "logit_normal", params)), 0, 1)[0]
    assert mass == pytest.approx(1, abs=1e-8)
    q = np.array([.01, .2, .5, .8, .99])
    np.testing.assert_allclose(audit.cdf(audit.ppf(q, "logit_normal", params), "logit_normal", params), q)


def test_gof_refits_every_bootstrap_sample(monkeypatch):
    original = audit.fit_family
    seen = []

    def counted(x, family):
        seen.append(np.asarray(x).copy())
        return original(x, family)

    x = stats.gamma.rvs(2.5, size=80, random_state=np.random.default_rng(24))
    params = original(x, "gamma")
    monkeypatch.setattr(audit, "fit_family", counted)
    statistic, p = audit.bootstrap_gof(x, "gamma", params, 19, np.random.default_rng(42))
    assert len(seen) == 19
    assert all(not np.array_equal(x, draw) for draw in seen)
    assert 0 <= statistic <= 1 and .05 <= p <= 1


def test_sample_folds_survive_reordering_and_do_not_depend_on_values():
    ids = np.array([f"source_{i:03d}" for i in range(53)])
    first = audit.folds_for_ids(ids, 0)
    order = np.random.default_rng(8).permutation(len(ids))
    second = audit.folds_for_ids(ids[order], 0)
    np.testing.assert_array_equal(second, first[order])
    assert np.ptp(np.bincount(first)) <= 1
    assert not np.array_equal(first, audit.folds_for_ids(ids, 1))


def test_boundary_mass_is_not_silently_clipped():
    x = np.linspace(0, .9, 20)
    with pytest.raises(ValueError, match="Boundary mass"):
        audit.fit_family(x, "beta")
    with pytest.raises(ValueError, match="zero/negative"):
        audit.fit_family(x, "lognormal")


def test_fixed_family_cv_prefers_lognormal_on_known_heavy_tail_sample():
    x = np.random.default_rng(10).lognormal(.3, 1.1, 1500)
    ids = np.arange(len(x)).astype(str)
    good = audit.cross_validate(x, ids, "lognormal", repeats=1)
    other = audit.cross_validate(x, ids, "gamma", repeats=1)
    assert good["cv_mean_logpdf"] > other["cv_mean_logpdf"] + .05
    assert .86 < good["cv_central90_coverage"] < .94


def test_no_label_or_error_columns_in_read_allowlist():
    assert not any(name.startswith(("label_", "abs_error_")) for name in audit.READ_COLUMNS)
