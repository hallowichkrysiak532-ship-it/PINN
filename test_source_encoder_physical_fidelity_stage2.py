import importlib.util

import numpy as np
import pandas as pd

if importlib.util.find_spec("torch") is None or importlib.util.find_spec("torchrtm") is None:
    import pytest

    pytest.skip("Stage-2 tests require the existing CUDA/PyTorch environment", allow_module_level=True)

from source_encoder_physical_fidelity_stage2 import (
    ACQUISITION_FAMILIES,
    FAMILIES,
    SEEDS,
    adaptive_state_target,
    evaluate_fingerprints,
    physical_metrics,
    project_components,
    spaced_indices,
)


def test_spaced_indices_are_deterministic_and_cover_edges():
    assert np.array_equal(spaced_indices(10, 4), [0, 3, 6, 9])
    assert np.array_equal(spaced_indices(3, 5), [0, 1, 2])


def test_adaptive_target_stays_inside_and_chooses_available_sign():
    state = np.array([[0.99, 0.5], [0.01, 0.5]])
    target = adaptive_state_target(state, np.array([0.1, 0.0]))
    assert np.all((target >= 0) & (target <= 1))
    assert target[0, 0] < state[0, 0]
    assert target[1, 0] > state[1, 0]


def test_projection_reconstructs_and_is_orthogonal():
    rng = np.random.default_rng(4)
    jacobian = rng.normal(size=(5, 30, 4))
    value = rng.normal(size=(5, 30))
    tangent, normal, rank = project_components(jacobian, value)
    assert np.allclose(tangent + normal, value)
    assert np.max(np.abs(np.sum(tangent * normal, axis=1))) < 1e-8
    assert np.all(rank == 4)


def test_physical_metrics_are_ideal_for_exact_state_tracking():
    rng = np.random.default_rng(5)
    observed = rng.normal(size=(4, 20))
    state = rng.uniform(.2, .8, size=(4, 8))
    target = state.copy(); target[:, 1] += .05
    delta = rng.normal(scale=.01, size=(4, 20))
    baseline = {"observed": observed, "reconstructed": observed, "residual": np.zeros_like(observed), "state": state}
    changed = {"observed": observed + delta, "reconstructed": observed + delta, "residual": np.zeros_like(observed), "state": target}
    metric = physical_metrics(baseline, changed, target, np.ones(8))
    assert np.allclose(metric["target_state_cosine"], 1)
    assert np.allclose(metric["target_state_gain"], 1)
    assert np.allclose(metric["target_state_relative_error"], 0)
    assert np.allclose(metric["residual_change_ratio"], 0)


def test_classifier_holds_out_seed_and_development_domain():
    rng = np.random.default_rng(7)
    rows, vectors = [], []
    domains = (("d1", "development"), ("d2", "development"), ("x", "external_test"))
    for seed in SEEDS:
        for dataset, role in domains:
            for family_index, family in enumerate(FAMILIES):
                vector = np.zeros(len(FAMILIES) + 2)
                vector[family_index] = 1
                vector += rng.normal(0, .001, len(vector))
                vectors.append(vector)
                rows.append({"seed": seed, "dataset": dataset, "role": role, "family": family,
                             "mechanism": "acquisition" if family in ACQUISITION_FAMILIES else "state"})
    performance, prediction = evaluate_fingerprints(np.asarray(vectors), pd.DataFrame(rows), "synthetic")
    assert (performance.balanced_accuracy > .99).all()
    assert prediction.correct_family.all()
    assert prediction.correct_mechanism.all()
