import numpy as np
import pandas as pd

from source_encoder_scorecard_error_linkage import (
    MODELS, evaluate_predictions, finite_matrix, gain_summary, model_columns,
    paired_gains, source_oof_and_target_predictions,
)


def test_trait_specific_scale_feature_is_selected():
    assert "scale_leakage_Cw" in model_columns("M2_scale_leakage", "Cw")
    assert "scale_leakage_Cab" not in model_columns("M2_scale_leakage", "Cw")
    assert set(model_columns("M1_conventional", "Cw")).isdisjoint(
        {"scale_leakage_total", "scale_leakage_Cw"}
    )


def test_finite_matrix_uses_training_medians():
    train, medians = finite_matrix(np.array([[1.0, np.nan], [3.0, 4.0]]))
    test, _ = finite_matrix(np.array([[np.nan, 100.0]]), medians)
    assert np.allclose(medians, [2.0, 4.0])
    assert np.allclose(train, [[1.0, 4.0], [3.0, 4.0]])
    assert np.allclose(test, [[2.0, 100.0]])


def _synthetic_tables():
    rng = np.random.default_rng(4)
    rows = []
    for seed in (11, 22, 33, 44, 55):
        for domain_index, domain in enumerate(("a", "b", "c")):
            for index in range(24):
                leakage = rng.normal() + domain_index * 0.1
                row = {"seed": seed, "domain": domain, "sample_id": f"{domain}_{index}"}
                for feature in set(sum((list(model_columns(model, "Cw")) for model in MODELS), [])):
                    row[feature] = rng.normal()
                row["scale_leakage_total"] = leakage
                row["scale_leakage_Cw"] = leakage
                for trait in ("N", "Cab", "Car", "Anth", "Brown", "Cw", "Prot", "CBC"):
                    row[f"abs_error_{trait}"] = np.nan
                row["abs_error_Cw"] = np.exp(0.8 * leakage + rng.normal(scale=0.1))
                rows.append(row)
    source = pd.DataFrame(rows)
    target = source.groupby("seed", as_index=False).head(5).copy()
    target["domain"] = "target"
    return source, target


def test_grouped_oof_and_gain_direction():
    source, target = _synthetic_tables()
    oof, predictions, coefficients = source_oof_and_target_predictions(source, target)
    assert set(oof.domain) == {"a", "b", "c"}
    assert len(predictions) > 0 and len(coefficients) > 0
    units, _ = evaluate_predictions(oof)
    gains = paired_gains(units)
    scale = gain_summary(gains, "M2_scale_leakage")
    assert scale["mean_rho_gain"] > 0
    assert scale["mean_log_mae_gain"] > 0
