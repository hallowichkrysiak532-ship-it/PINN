import numpy as np
import pandas as pd

from source_residual_distribution_risk_stress import (
    DISTRIBUTION, MECHANISMS, add_energy_shuffled_distribution,
    acquisition_pair, finite_matrix, model_columns,
)


def test_model_nesting_and_trait_specific_point_feature():
    point = set(model_columns("R2_point_geometry", "Cw"))
    full = set(model_columns("R4_point_plus_distribution", "Cw"))
    shuffled = set(model_columns("R5_energy_shuffled_distribution", "Cw"))
    assert "state_leakage_Cw" in point and "state_leakage_Cab" not in point
    assert point < full and set(DISTRIBUTION) <= full
    assert all(f"shuffled_{item}" in shuffled for item in DISTRIBUTION)


def test_energy_matched_controls_before_clipping():
    observed = np.linspace(0.2, 0.6, 2001)[None].repeat(3, axis=0)
    scale_plus, _ = acquisition_pair(observed, "scale", 0.05)
    target = np.linalg.norm(scale_plus - observed, axis=1)
    for mechanism in MECHANISMS[1:]:
        plus, minus = acquisition_pair(observed, mechanism, 0.05)
        assert np.allclose(np.linalg.norm(plus - observed, axis=1), target, rtol=1e-5)
        assert np.allclose(np.linalg.norm(minus - observed, axis=1), target, rtol=1e-5)


def test_energy_stratified_shuffle_preserves_distribution_multiset():
    rows = []
    for index in range(32):
        row = {"seed": 11, "domain": "A", "mechanism": "scale", "dose": 0.05,
               "residual_delta_rms": float(index)}
        row.update({item: float(index * 10 + offset) for offset, item in enumerate(DISTRIBUTION)})
        rows.append(row)
    frame = pd.DataFrame(rows)
    changed = add_energy_shuffled_distribution(frame)
    for item in DISTRIBUTION:
        assert sorted(changed[f"shuffled_{item}"].tolist()) == sorted(frame[item].tolist())
    assert not np.allclose(changed[f"shuffled_{DISTRIBUTION[0]}"], frame[DISTRIBUTION[0]])


def test_finite_matrix_uses_training_median():
    train, medians = finite_matrix(np.array([[1.0, np.nan], [3.0, 4.0]]))
    test, _ = finite_matrix(np.array([[np.nan, 9.0]]), medians)
    assert np.allclose(train, [[1.0, 4.0], [3.0, 4.0]])
    assert np.allclose(test, [[2.0, 9.0]])
