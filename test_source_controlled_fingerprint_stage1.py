import numpy as np
import pandas as pd

from source_controlled_fingerprint_stage1 import (
    EXTERNAL_TEST,
    FAMILIES,
    TRAIN,
    VALIDATION,
    acquisition_delta,
    balanced_accuracy,
    energy_match,
    evaluate_representation,
    low_mode_attribution,
    moving_average,
    project_basis,
    project_increment,
    shifted_spectra,
)


def test_projection_splits_and_reconstructs():
    rng = np.random.default_rng(4)
    jacobian = rng.normal(size=(3, 20, 4))
    delta = rng.normal(size=(3, 20))
    tangent, normal = project_increment(jacobian, delta)
    assert np.allclose(tangent + normal, delta)
    assert np.max(np.abs(np.sum(tangent * normal, axis=1))) < 1e-9
    basis = np.stack([np.linalg.qr(value)[0] for value in jacobian])
    tangent_cached, normal_cached = project_basis(basis, delta)
    assert np.allclose(tangent_cached, tangent)
    assert np.allclose(normal_cached, normal)


def test_spectral_operators_have_expected_invariants():
    x = np.tile(np.linspace(0.1, 0.7, 31), (2, 1))
    assert shifted_spectra(x, 0).shape == x.shape
    assert np.allclose(shifted_spectra(x, 0), x)
    assert moving_average(x, 5).shape == x.shape
    assert np.allclose(acquisition_delta(x, "offset", 0.01, "plus", seed=1), 0.01)
    assert np.allclose(acquisition_delta(x, "scale", 0.02, "minus", seed=1), -0.02 * x)
    assert acquisition_delta(x, "noise", 0.005, "draw_1", seed=9).shape == x.shape


def test_energy_matching_is_exact():
    rng = np.random.default_rng(7)
    delta = rng.normal(size=(5, 12))
    target = np.linspace(0.5, 2.5, 5)
    matched, error = energy_match(delta, target)
    assert np.allclose(np.linalg.norm(matched, axis=1), target)
    assert error.max() < 1e-12


def test_low_mode_attribution_reconstructs_selected_modes():
    rng = np.random.default_rng(11)
    raw = rng.normal(size=(8, 8))
    correlation = np.corrcoef(raw, rowvar=False)
    correlation = 0.8 * correlation + 0.2 * np.eye(8)
    z = rng.normal(size=(6, 8))
    mode, band, eigenvalue = low_mode_attribution(z, correlation)
    assert mode.shape == band.shape == z.shape
    assert np.allclose(mode.sum(axis=1), band.sum(axis=1))
    assert np.all(mode[:, eigenvalue >= 1.0 - 1e-12] == 0)


def test_train_only_templates_classify_separated_families():
    rng = np.random.default_rng(17)
    rows, vectors = [], []
    domains = [*(zip(TRAIN, ["train"] * len(TRAIN))),
               *(zip(VALIDATION, ["validation"] * len(VALIDATION))),
               (EXTERNAL_TEST[0], "external_test")]
    dimension = len(FAMILIES) + 2
    for dataset, role in domains:
        for index, family in enumerate(FAMILIES):
            vector = np.zeros(dimension)
            vector[index] = 1.0
            vector += rng.normal(scale=0.005, size=dimension)
            vectors.append(vector)
            rows.append({
                "dataset": dataset,
                "role": role,
                "family": family,
                "mechanism": "acquisition" if index < 6 else "state",
            })
    performance, prediction = evaluate_representation(
        np.asarray(vectors), pd.DataFrame(rows), "synthetic"
    )
    assert (performance.balanced_accuracy > 0.99).all()
    assert prediction.correct_family.all()
    assert prediction.correct_mechanism.all()


def test_balanced_accuracy_weights_classes_equally():
    truth = np.array(["a", "a", "a", "b"])
    prediction = np.array(["a", "a", "a", "a"])
    assert balanced_accuracy(truth, prediction) == 0.5
