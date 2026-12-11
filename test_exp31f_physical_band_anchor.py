from __future__ import annotations

import numpy as np
import pandas as pd

from exp31f_physical_band_anchor import (
    COMPARATORS,
    Exp31FConfig,
    Exp31FPhysicalBandAnchor,
    _mask_runs,
    mask_metrics,
    random_equal_width_masks,
    registered_trait_masks,
    shifted_masks,
)


def test_registered_masks_match_frozen_exp28a_windows() -> None:
    masks = registered_trait_masks()
    assert tuple(masks) == ("N", "Cab", "Car", "Cw", "Prot", "CBC")
    assert {trait: int(mask.sum()) for trait, mask in masks.items()} == {
        "N": 16,
        "Cab": 16,
        "Car": 4,
        "Cw": 32,
        "Prot": 2,
        "CBC": 13,
    }
    assert _mask_runs(masks["Cw"]) == (20, 12)
    assert np.all(masks["Car"][:4])
    assert np.all(masks["Prot"][69:71])


def test_equal_width_nulls_preserve_support_and_limit_overlap() -> None:
    physical = registered_trait_masks()["Cw"]
    bank = random_equal_width_masks(
        physical, count=32, seed=17, maximum_jaccard=0.10
    )
    assert bank.shape == (32, 80)
    assert np.all(bank.sum(axis=1) == physical.sum())
    for mask in bank:
        assert sorted(_mask_runs(mask)) == sorted(_mask_runs(physical))
        jaccard = np.logical_and(mask, physical).sum() / np.logical_or(mask, physical).sum()
        assert jaccard <= 0.10 + 1e-12


def test_mask_metrics_recover_local_alignment_and_jacobian_support() -> None:
    physical = registered_trait_masks()["Car"]
    r2 = np.ones((3, 80), dtype=np.float64)
    j2 = np.repeat(physical[None].astype(np.float64), 3, axis=0)
    rj = j2.copy()
    result = mask_metrics(r2, j2, rj, physical)
    np.testing.assert_allclose(result["energy"], 0.0, atol=1e-7)
    np.testing.assert_allclose(result["alignment"], 1.0, atol=1e-7)
    np.testing.assert_allclose(result["jsupport"], 1.0, atol=1e-7)


def test_shifted_and_risk_arms_are_capacity_matched() -> None:
    physical = registered_trait_masks()["N"]
    shifted = shifted_masks(physical, (-12, -6, 6, 12))
    assert shifted.shape == (4, 80)
    assert np.all(shifted.sum(axis=1) == physical.sum())

    models = Exp31FPhysicalBandAnchor._feature_models("Cw")
    assert tuple(models)[:2] == ("M0_covariate", "M1_covariate_signed_dres")
    assert len(models["M0_covariate"]) == 4
    assert len(models["M1_covariate_signed_dres"]) == 7
    for name in (
        "M2_physical_anchor",
        "M3_wrong_trait_anchor",
        "M4_shifted_anchor",
        "M5_equal_width_random",
        "M6_sensitivity_matched_random",
    ):
        assert len(models[name]) == 10
        assert models[name][:7] == models["M1_covariate_signed_dres"]


def test_terminal_gate_requires_both_metrics_for_every_registered_comparator() -> None:
    protocol = object.__new__(Exp31FPhysicalBandAnchor)
    protocol.config = Exp31FConfig(
        random_mask_count=32,
        sensitivity_mask_count=56,
        bootstrap_repeats=10,
    )
    rows = []
    for trait in registered_trait_masks():
        for comparator in COMPARATORS:
            for seed in (11, 22):
                rows.append({
                    "seed": seed,
                    "trait": trait,
                    "held_out_domain": "D1" if seed == 11 else "D2",
                    "comparator": comparator,
                    "rho_gain_physical": 0.10,
                    "mae_gain_physical": 0.05,
                })
    gains = pd.DataFrame(rows)
    supported = protocol._trait_gain_gate(gains)
    assert supported.physical_increment_supported.all()

    gains.loc[
        (gains.trait == "Cw")
        & (gains.comparator == "M1_covariate_signed_dres"),
        "mae_gain_physical",
    ] = -0.05
    stopped = protocol._trait_gain_gate(gains).set_index("trait")
    assert not bool(stopped.loc["Cw", "physical_increment_supported"])
