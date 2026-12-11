import numpy as np
import pandas as pd

import source_shared_copula_transfer as transfer


def test_role_registry_is_disjoint_and_complete():
    train = set(transfer.TRAIN)
    validation = set(transfer.VALIDATION)
    test = set(transfer.EXTERNAL_TEST)
    assert not train & validation
    assert not train & test
    assert not validation & test
    assert len(train | validation | test) == 14
    assert all(transfer._role(value) == "train" for value in train)
    assert all(transfer._role(value) == "validation" for value in validation)
    assert all(transfer._role(value) == "external_test" for value in test)


def test_balanced_halves_are_disjoint_complete_and_order_invariant():
    ids = np.array([f"sample:{index}" for index in range(128)])
    left, right = transfer.balanced_half_indices(ids, 7)
    assert len(left) == len(right) == 64
    assert not set(left) & set(right)
    assert set(left) | set(right) == set(range(128))
    reversed_ids = ids[::-1]
    reversed_left, reversed_right = transfer.balanced_half_indices(reversed_ids, 7)
    assert set(ids[left]) == set(reversed_ids[reversed_left])
    assert set(ids[right]) == set(reversed_ids[reversed_right])


def test_probe_folds_are_balanced_and_order_invariant():
    ids = np.array([f"source:{index}" for index in range(128)])
    folds = transfer._balanced_probe_folds(ids)
    assert sorted(np.bincount(folds)) == [25, 25, 26, 26, 26]
    reversed_ids = ids[::-1]
    reversed_folds = transfer._balanced_probe_folds(reversed_ids)
    assert {item: fold for item, fold in zip(ids, folds)} == {
        item: fold for item, fold in zip(reversed_ids, reversed_folds)
    }


def test_source_identity_probe_detects_separated_frozen_scores():
    rows = []
    datasets = (*transfer.VALIDATION, *transfer.EXTERNAL_TEST)
    for source_index, dataset in enumerate(datasets):
        for sample in range(20):
            for component_index, component in enumerate(transfer.COMPONENTS):
                rows.append(
                    {
                        "component": component, "role": transfer._role(dataset),
                        "dataset": dataset, "sample_id": f"{dataset}:{sample}",
                        "model": "validation_selected", "rank": 3,
                        "log_density_per_dim": source_index * 20 + component_index + sample / 100,
                    }
                )
    summary, predictions = transfer.source_identity_probe(pd.DataFrame(rows))
    assert set(summary.scope) == {
        "validation_only", "external_test_only", "validation_and_external"
    }
    assert (summary.accuracy > 0.95).all()
    assert len(predictions) == 20 * (2 + 8 + 10)


def test_frozen_transform_depends_only_on_training_reference():
    rng = np.random.default_rng(4)
    train = rng.normal(size=(32, 6))
    evaluation = rng.normal(size=(12, 6))
    reference = transfer.fit_reference_ecdf(train)
    z_a, diagnostics_a = transfer.transform_frozen(evaluation, reference)
    z_b, diagnostics_b = transfer.transform_frozen(evaluation.copy(), reference.copy())
    assert np.array_equal(z_a, z_b)
    assert diagnostics_a == diagnostics_b
    shifted, shifted_diagnostics = transfer.transform_frozen(evaluation + 100, reference)
    assert not np.array_equal(z_a, shifted)
    assert shifted_diagnostics["outside_train_range_fraction"] > 0.99


def test_pattern_diagnostic_excludes_only_constant_target_coordinates():
    rng = np.random.default_rng(14)
    z = rng.normal(size=(40, 5))
    z[:, 1] = 2.0
    shared = np.eye(5)
    shared[0, 2] = shared[2, 0] = 0.2
    shared[3, 4] = shared[4, 3] = -0.1
    result = transfer.estimable_pattern_diagnostics(z, shared)
    assert result["pattern_band_count"] == 4
    assert result["constant_band_count"] == 1
    assert np.isfinite([result["pattern_r"], result["rmse"], result["sign_agreement"]]).all()


def test_fit_frozen_component_uses_only_registered_training_keys(monkeypatch):
    rng = np.random.default_rng(8)
    bank = {
        dataset: {"normal": rng.normal(size=(16, 5))}
        for dataset in transfer.TRAIN
    }
    bank["external_sentinel"] = {"normal": np.full((16, 5), np.nan)}
    monkeypatch.setattr(transfer, "RANKS", (0, 5))
    reference, shared, models = transfer.fit_frozen_component(bank, "normal")
    assert reference.shape == (64, 5)
    assert shared.shape == (5, 5)
    assert set(models) == {0, 5}


def test_full_historical_bank_has_expected_rows_and_orthogonal_components():
    bank, inputs = transfer.load_full_bank()
    assert len(bank) == 14
    assert len(inputs) == 2
    for dataset, values in bank.items():
        assert values["residual"].shape == (128, 80)
        assert values["tangent"].shape == (128, 80)
        assert values["normal"].shape == (128, 80)
        assert len(set(values["ids"])) == 128
        assert np.isfinite(values["residual"]).all(), dataset
