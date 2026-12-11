"""Paired acquisition stress test for residual-distribution risk validity.

The primary contrast asks whether frozen copula-shape changes add prediction of
symmetrically perturbed trait RMSE beyond conventional diagnostics and
Jacobian tangent/normal point geometry. Source-only models and target features
are locked before external labels are read. No network weights are modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output_source_signed_residual_distribution/residual_distribution_risk_stress_v1"
EXP31E = ROOT / "output_exp31e/exp31e_full_reproducibility/exp31e_current_state_jacobian_v1"
SOURCE_SCALE = ROOT / "experiment_v3_20260724/exp20a_jacobian_geometry_v1/source_wavelength_scale.npy"
PINN_ROOT = ROOT / "pinn_data_submission"
DATA_ROOT = ROOT / "prospectpro_datasets"

SCHEMA = "paired_residual_distribution_risk_stress_v1"
SEEDS = (11, 22, 33, 44, 55)
TRAITS = ("N", "Cab", "Car", "Anth", "Brown", "Cw", "Prot", "CBC")
MECHANISMS = ("scale", "offset_energy_matched", "wavelength_energy_matched")
DOSES = (0.02, 0.05, 0.10)
WAVELENGTH_SHIFTS = {0.02: 1.0, 0.05: 2.0, 0.10: 4.0}
ERROR_FLOOR = 1e-4
RIDGE_ALPHA = 10.0
MINIMUM_LABELS = 20
MINIMUM_TRAIN_DOMAINS = 2
POSITIVE_FRACTION_GATE = 0.60
EPS = 1e-8

BASE = (
    "dose", "closure_rms", "residual_anomaly_rms", "spectral_ood",
    "state_ood", "encoder_uncertainty", "clip_fraction",
)
POINT = (
    "state_leakage_total", "input_tangent_fraction",
    "residual_delta_rms", "residual_delta_tangent_rms",
    "residual_delta_normal_rms", "residual_delta_normal_fraction",
)
DISTRIBUTION = (
    "constraint_signed_change", "constraint_abs_change",
    "mode_change_rms", "band_change_rms",
)
MODELS = (
    "R0_constant", "R1_conventional", "R2_point_geometry",
    "R3_distribution_only", "R4_point_plus_distribution",
    "R5_energy_shuffled_distribution",
)


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def safe_spearman(left, right) -> float:
    x, y = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 5 or np.ptp(x[valid]) < EPS or np.ptp(y[valid]) < EPS:
        return math.nan
    return float(spearmanr(x[valid], y[valid]).statistic)


def finite_matrix(value: np.ndarray, medians: np.ndarray | None = None):
    matrix = np.asarray(value, dtype=np.float64)
    if medians is None:
        medians = np.nanmedian(np.where(np.isfinite(matrix), matrix, np.nan), axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
    return np.where(np.isfinite(matrix), matrix, medians[None]), np.asarray(medians)


def model_columns(model: str, trait: str) -> tuple[str, ...]:
    trait_point = (*POINT, f"state_leakage_{trait}")
    shuffled = tuple(f"shuffled_{item}" for item in DISTRIBUTION)
    registry = {
        "R0_constant": (),
        "R1_conventional": BASE,
        "R2_point_geometry": (*BASE, *trait_point),
        "R3_distribution_only": (*BASE, *DISTRIBUTION),
        "R4_point_plus_distribution": (*BASE, *trait_point, *DISTRIBUTION),
        "R5_energy_shuffled_distribution": (*BASE, *trait_point, *shuffled),
    }
    return tuple(registry[model])


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, response: np.ndarray,
                columns: Sequence[str]) -> np.ndarray:
    if not columns:
        return np.full(len(test), np.median(response), dtype=float)
    x_train, medians = finite_matrix(train.loc[:, list(columns)].to_numpy(float))
    x_test, _ = finite_matrix(test.loc[:, list(columns)].to_numpy(float), medians)
    scaler = StandardScaler().fit(x_train)
    estimator = Ridge(alpha=RIDGE_ALPHA).fit(scaler.transform(x_train), response)
    return estimator.predict(scaler.transform(x_test))


def fit_source_models(source: pd.DataFrame, target: pd.DataFrame):
    oof_rows, target_rows = [], []
    for mechanism in MECHANISMS:
        for seed in SEEDS:
            source_seed = source[(source.seed == seed) & (source.mechanism == mechanism)].copy()
            target_seed = target[(target.seed == seed) & (target.mechanism == mechanism)].copy()
            for trait in TRAITS:
                outcome = f"perturbed_rmse_{trait}"
                valid = np.isfinite(source_seed[outcome].to_numpy(float))
                labeled = source_seed.loc[valid].copy()
                if len(labeled) < MINIMUM_LABELS or labeled.domain.nunique() < 2:
                    continue
                response = np.log(labeled[outcome].to_numpy(float) + ERROR_FLOOR)
                for model in MODELS:
                    columns = model_columns(model, trait)
                    for heldout in sorted(labeled.domain.unique()):
                        train = labeled.domain != heldout
                        test = ~train
                        if (
                            train.sum() < MINIMUM_LABELS or test.sum() < MINIMUM_LABELS
                            or labeled.loc[train, "domain"].nunique() < MINIMUM_TRAIN_DOMAINS
                        ):
                            continue
                        prediction = fit_predict(
                            labeled.loc[train], labeled.loc[test], response[train.to_numpy()], columns
                        )
                        for (_, item), truth, estimate in zip(
                            labeled.loc[test, ["domain", "sample_id", "dose"]].iterrows(),
                            response[test.to_numpy()], prediction,
                        ):
                            oof_rows.append({
                                "seed": seed, "domain": str(item.domain),
                                "sample_id": str(item.sample_id), "dose": float(item.dose),
                                "mechanism": mechanism, "trait": trait, "model": model,
                                "truth_log_risk": float(truth), "predicted_log_risk": float(estimate),
                            })
                    prediction = fit_predict(labeled, target_seed, response, columns)
                    for (_, item), estimate in zip(target_seed.iterrows(), prediction):
                        target_rows.append({
                            "seed": seed, "domain": str(item.domain), "sample_id": str(item.sample_id),
                            "dose": float(item.dose), "mechanism": mechanism, "trait": trait,
                            "model": model, "predicted_log_risk": float(estimate),
                            "predicted_risk": float(max(math.exp(float(estimate)) - ERROR_FLOOR, 0.0)),
                        })
    oof = pd.DataFrame(oof_rows)
    oof["absolute_log_error"] = np.abs(oof.predicted_log_risk - oof.truth_log_risk)
    return oof, pd.DataFrame(target_rows)


def evaluate(table: pd.DataFrame):
    rows = []
    for keys, part in table.groupby(["seed", "domain", "mechanism", "trait", "model"], sort=True):
        if len(part) < MINIMUM_LABELS:
            continue
        truth = part.truth_log_risk.to_numpy(float)
        predicted = part.predicted_log_risk.to_numpy(float)
        truth_risk = np.maximum(np.exp(truth) - ERROR_FLOOR, 0.0)
        predicted_risk = np.maximum(np.exp(predicted) - ERROR_FLOOR, 0.0)
        high = predicted_risk >= np.quantile(predicted_risk, 0.80)
        rows.append({
            "seed": int(keys[0]), "domain": str(keys[1]), "mechanism": str(keys[2]),
            "trait": str(keys[3]), "model": str(keys[4]), "n": int(len(part)),
            "sample_spearman": safe_spearman(predicted, truth),
            "log_risk_mae": float(np.mean(np.abs(predicted - truth))),
            "top20_risk_lift": float(np.mean(truth_risk[high]) / max(np.mean(truth_risk), EPS)),
        })
    units = pd.DataFrame(rows)
    summary = units.groupby(["mechanism", "trait", "model"], as_index=False).agg(
        macro_spearman=("sample_spearman", "mean"),
        macro_log_mae=("log_risk_mae", "mean"),
        macro_top20_lift=("top20_risk_lift", "mean"),
        seed_domain_units=("domain", "size"), domains=("domain", "nunique"),
    )
    return units, summary


def paired_gains(units: pd.DataFrame, baseline: str) -> pd.DataFrame:
    index = ["seed", "domain", "mechanism", "trait"]
    rho = units.pivot_table(index=index, columns="model", values="sample_spearman")
    mae = units.pivot_table(index=index, columns="model", values="log_risk_mae")
    if baseline not in rho or "R4_point_plus_distribution" not in rho:
        return pd.DataFrame()
    common = rho[[baseline, "R4_point_plus_distribution"]].dropna().index.intersection(
        mae[[baseline, "R4_point_plus_distribution"]].dropna().index
    )
    rows = []
    for key in common:
        rows.append({
            "seed": int(key[0]), "domain": str(key[1]), "mechanism": str(key[2]),
            "trait": str(key[3]), "baseline": baseline,
            "rho_gain": float(rho.loc[key, "R4_point_plus_distribution"] - rho.loc[key, baseline]),
            "log_mae_gain": float(mae.loc[key, baseline] - mae.loc[key, "R4_point_plus_distribution"]),
        })
    return pd.DataFrame(rows)


def gain_summary(gains: pd.DataFrame, mechanism: str) -> dict:
    current = gains[gains.mechanism == mechanism]
    if current.empty:
        return {"units": 0, "supported": False}
    rho, mae = current.rho_gain.to_numpy(float), current.log_mae_gain.to_numpy(float)
    return {
        "units": int(len(current)), "domains": int(current.domain.nunique()),
        "traits": int(current.trait.nunique()), "mean_rho_gain": float(rho.mean()),
        "mean_log_mae_gain": float(mae.mean()),
        "positive_rho_fraction": float(np.mean(rho > 0)),
        "positive_log_mae_fraction": float(np.mean(mae > 0)),
        "supported": bool(
            rho.mean() > 0 and mae.mean() > 0
            and np.mean(rho > 0) >= POSITIVE_FRACTION_GATE
            and np.mean(mae > 0) >= POSITIVE_FRACTION_GATE
        ),
    }


def _basis(jacobian_w: np.ndarray) -> np.ndarray:
    output = np.zeros((len(jacobian_w), jacobian_w.shape[1], 8), dtype=np.float32)
    for index, matrix in enumerate(jacobian_w):
        left, singular, _ = np.linalg.svd(np.asarray(matrix, dtype=np.float64), full_matrices=False)
        rank = int(np.sum(singular > 1e-4 * max(float(singular[0]), EPS)))
        output[index, :, :rank] = left[:, :rank]
    return output


def _projection_metrics(basis: np.ndarray, value: np.ndarray):
    value = np.asarray(value, dtype=np.float64)
    scores = np.einsum("nwr,nw->nr", basis, value, optimize=True)
    tangent = np.einsum("nwr,nr->nw", basis, scores, optimize=True)
    normal = value - tangent
    total_energy = np.sum(value**2, axis=1)
    return {
        "rms": np.sqrt(np.mean(value**2, axis=1)),
        "tangent_rms": np.sqrt(np.mean(tangent**2, axis=1)),
        "normal_rms": np.sqrt(np.mean(normal**2, axis=1)),
        "tangent_fraction": np.sum(tangent**2, axis=1) / np.maximum(total_energy, EPS),
        "normal_fraction": np.sum(normal**2, axis=1) / np.maximum(total_energy, EPS),
    }


def _distribution(residual_w: np.ndarray, model):
    from source_controlled_fingerprint_stage1 import low_mode_attribution
    from source_shared_copula_transfer import blocks, transform_frozen

    z, _ = transform_frozen(blocks(residual_w), model["ecdf"])
    mode, band, eigenvalue = low_mode_attribution(z, model["correlation"])
    low = eigenvalue < 1.0 - 1e-12
    penalty = np.log1p(np.maximum(-mode[:, low], 0.0).sum(axis=1) / 80.0)
    return penalty, mode.astype(np.float32), band.astype(np.float32)


def _energy_match(delta: np.ndarray, target: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(delta, axis=1)
    target_norm = np.linalg.norm(target, axis=1)
    return delta * (target_norm / np.maximum(norm, EPS))[:, None]


def acquisition_pair(observed: np.ndarray, mechanism: str, dose: float):
    from source_controlled_fingerprint_stage1 import shifted_spectra

    scale_plus = np.clip(observed * (1.0 + dose), 0.0, 1.0)
    scale_minus = np.clip(observed * (1.0 - dose), 0.0, 1.0)
    target_plus, target_minus = scale_plus - observed, scale_minus - observed
    if mechanism == "scale":
        return scale_plus, scale_minus
    if mechanism == "offset_energy_matched":
        plus_direction = np.ones_like(observed)
        minus_direction = -np.ones_like(observed)
    elif mechanism == "wavelength_energy_matched":
        shift = WAVELENGTH_SHIFTS[dose]
        plus_direction = shifted_spectra(observed, shift) - observed
        minus_direction = shifted_spectra(observed, -shift) - observed
    else:
        raise ValueError(mechanism)
    plus = np.clip(observed + _energy_match(plus_direction, target_plus), 0.0, 1.0)
    minus = np.clip(observed + _energy_match(minus_direction, target_minus), 0.0, 1.0)
    return plus, minus


def _aligned_spectra(parent, table: pd.DataFrame, role: str):
    import torch

    output = [None] * len(table)
    for domain, positions in table.groupby("domain", sort=False).indices.items():
        part = table.iloc[positions]
        if role == "source_validation":
            source = parent.source_validation[str(domain)][0]
            indices = [int(str(item).rsplit("_", 1)[1]) for item in part.sample_id]
        else:
            source, ids = parent.targets[str(domain)]
            lookup = {str(item): index for index, item in enumerate(np.asarray(ids).astype(str))}
            indices = [lookup[str(item)] for item in part.sample_id]
        selected = source[torch.as_tensor(indices)]
        for position, spectrum in zip(positions, selected):
            output[position] = spectrum
    return torch.stack(output)


def _baseline_context(parent, encoder, decoder, spectra, seed: int,
                      source_scale: np.ndarray, residual_model) -> dict:
    base = parent._base(encoder, decoder, spectra)
    reference_path = EXP31E / f"seed_cache/seed_{seed}/reference.npz"
    with np.load(reference_path) as reference:
        state_scale = np.maximum(reference["state_scale"].astype(float), 0.02)
    jacobian = parent._jacobian(decoder, base["state"], 0.01)[:, :2000]
    basis = _basis(jacobian / source_scale[None, :, None])
    residual0_w = base["residual"][:, :2000] / source_scale[None]
    penalty0, mode0, band0 = _distribution(residual0_w, residual_model)
    return {
        "base": base, "state_scale": state_scale, "basis": basis,
        "penalty0": penalty0, "mode0": mode0, "band0": band0,
    }


def _pair_rows(parent, encoder, decoder, baseline: pd.DataFrame, context: Mapping,
               role: str, mechanism: str, dose: float, source_scale: np.ndarray,
               residual_model) -> pd.DataFrame:
    from source_encoder_physical_fidelity_stage2 import spectrum_tensor

    base = context["base"]
    state_scale = context["state_scale"]
    basis = context["basis"]
    penalty0, mode0, band0 = context["penalty0"], context["mode0"], context["band0"]
    plus_spectrum, minus_spectrum = acquisition_pair(base["observed"], mechanism, dose)
    arms = []
    for observed in (plus_spectrum, minus_spectrum):
        changed = parent._base(encoder, decoder, spectrum_tensor(observed))
        input_delta = (changed["observed"][:, :2000] - base["observed"][:, :2000]) / source_scale[None]
        residual_delta = (changed["residual"][:, :2000] - base["residual"][:, :2000]) / source_scale[None]
        input_metric = _projection_metrics(basis, input_delta)
        residual_metric = _projection_metrics(basis, residual_delta)
        penalty, mode, band = _distribution(changed["residual"][:, :2000] / source_scale[None], residual_model)
        state_delta = (changed["state"] - base["state"]) / state_scale[None]
        arms.append({
            "mu": changed["mu"], "state_delta": state_delta,
            "input": input_metric, "residual": residual_metric,
            "penalty": penalty, "mode": mode, "band": band,
        })
    plus, minus = arms
    keep = ["seed", "domain", "sample_id", *BASE[1:]]
    result = baseline.loc[:, keep].copy()
    result["role"] = role
    result["mechanism"] = mechanism
    result["dose"] = float(dose)
    result["state_leakage_total"] = np.sqrt(
        0.5 * (np.sum(plus["state_delta"]**2, axis=1) + np.sum(minus["state_delta"]**2, axis=1))
    )
    result["input_tangent_fraction"] = 0.5 * (
        plus["input"]["tangent_fraction"] + minus["input"]["tangent_fraction"]
    )
    result["residual_delta_rms"] = 0.5 * (plus["residual"]["rms"] + minus["residual"]["rms"])
    result["residual_delta_tangent_rms"] = 0.5 * (
        plus["residual"]["tangent_rms"] + minus["residual"]["tangent_rms"]
    )
    result["residual_delta_normal_rms"] = 0.5 * (
        plus["residual"]["normal_rms"] + minus["residual"]["normal_rms"]
    )
    result["residual_delta_normal_fraction"] = 0.5 * (
        plus["residual"]["normal_fraction"] + minus["residual"]["normal_fraction"]
    )
    signed_plus, signed_minus = plus["penalty"] - penalty0, minus["penalty"] - penalty0
    result["constraint_signed_change"] = 0.5 * (signed_plus + signed_minus)
    result["constraint_abs_change"] = 0.5 * (np.abs(signed_plus) + np.abs(signed_minus))
    result["mode_change_rms"] = np.sqrt(0.5 * (
        np.mean((plus["mode"] - mode0) ** 2, axis=1)
        + np.mean((minus["mode"] - mode0) ** 2, axis=1)
    ))
    result["band_change_rms"] = np.sqrt(0.5 * (
        np.mean((plus["band"] - band0) ** 2, axis=1)
        + np.mean((minus["band"] - band0) ** 2, axis=1)
    ))
    for trait_index, trait in enumerate(TRAITS):
        result[f"state_leakage_{trait}"] = np.sqrt(0.5 * (
            plus["state_delta"][:, trait_index] ** 2 + minus["state_delta"][:, trait_index] ** 2
        ))
        result[f"mu_plus_{trait}"] = plus["mu"][:, trait_index]
        result[f"mu_minus_{trait}"] = minus["mu"][:, trait_index]
        if role == "source_validation":
            truth = baseline[f"label_{trait}"].to_numpy(float)
            risk = np.sqrt(0.5 * (
                (plus["mu"][:, trait_index] - truth) ** 2
                + (minus["mu"][:, trait_index] - truth) ** 2
            ))
            base_error2 = (baseline[f"mu_{trait}"].to_numpy(float) - truth) ** 2
            result[f"perturbed_rmse_{trait}"] = risk
            result[f"excess_mse_{trait}"] = risk**2 - base_error2
    return result


def add_energy_shuffled_distribution(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    for column in DISTRIBUTION:
        output[f"shuffled_{column}"] = np.nan
    for keys, positions in output.groupby(["seed", "domain", "mechanism", "dose"], sort=True).indices.items():
        positions = np.asarray(positions)
        energy = output.iloc[positions].residual_delta_rms.to_numpy(float)
        order = positions[np.argsort(energy, kind="stable")]
        token = hashlib.sha256((SCHEMA + "|" + "|".join(map(str, keys))).encode()).digest()
        rng = np.random.default_rng(int.from_bytes(token[:8], "little"))
        for start in range(0, len(order), 16):
            block = order[start:start + 16]
            permutation = rng.permutation(block)
            if len(block) > 1 and np.all(permutation == block):
                permutation = np.roll(block, 1)
            output.loc[block, [f"shuffled_{item}" for item in DISTRIBUTION]] = (
                output.loc[permutation, list(DISTRIBUTION)].to_numpy()
            )
    return output


def load_baseline_tables():
    source, target = [], []
    for seed in SEEDS:
        source.append(pd.read_csv(
            EXP31E / f"seed_cache/seed_{seed}/source_validation_features.csv.gz",
            dtype={"sample_id": str},
        ))
        for path in sorted((EXP31E / "target_sample_features").glob(f"seed_{seed}__*.csv.gz")):
            target.append(pd.read_csv(path, dtype={"sample_id": str}))
    return pd.concat(source, ignore_index=True), pd.concat(target, ignore_index=True)


def _hashes(paths: Sequence[Path]) -> dict[str, str]:
    return {str(path.relative_to(OUTPUT)).replace("\\", "/"): sha256(path) for path in paths}


def run_label_free(device_name: str = "cuda") -> dict:
    import torch
    from source_controlled_fingerprint_stage1 import _load_models
    from source_encoder_physical_fidelity_stage2 import build_parent

    OUTPUT.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_name if device_name != "cuda" or torch.cuda.is_available() else "cpu")
    parent = build_parent(device)
    source_base, target_base = load_baseline_tables()
    source_scale = np.load(SOURCE_SCALE).astype(np.float64)
    residual_model = _load_models()["residual"]
    source_rows, target_rows = [], []
    for seed in SEEDS:
        encoder, decoder, _ = parent._load_models(seed)
        for role, baseline, collector in (
            ("source_validation", source_base[source_base.seed == seed].reset_index(drop=True), source_rows),
            ("external_test", target_base[target_base.seed == seed].reset_index(drop=True), target_rows),
        ):
            spectra_all = _aligned_spectra(parent, baseline, role)
            for domain, positions in baseline.groupby("domain", sort=True).indices.items():
                positions = np.asarray(positions)
                current = baseline.iloc[positions].reset_index(drop=True)
                spectra = spectra_all[torch.as_tensor(positions)]
                context = _baseline_context(
                    parent, encoder, decoder, spectra, seed, source_scale, residual_model
                )
                for mechanism in MECHANISMS:
                    for dose in DOSES:
                        collector.append(_pair_rows(
                            parent, encoder, decoder, current, context, role,
                            mechanism, dose, source_scale, residual_model,
                        ))
                print(f"completed {role} seed={seed} domain={domain}", flush=True)
        del encoder, decoder
        if device.type == "cuda":
            torch.cuda.empty_cache()
    source = add_energy_shuffled_distribution(pd.concat(source_rows, ignore_index=True))
    target = add_energy_shuffled_distribution(pd.concat(target_rows, ignore_index=True))
    source_path = OUTPUT / "source_paired_risk_features.csv.gz"
    target_path = OUTPUT / "target_paired_risk_features.csv.gz"
    source.to_csv(source_path, index=False, compression="gzip")
    target.to_csv(target_path, index=False, compression="gzip")
    oof, predictions = fit_source_models(source, target)
    oof_path = OUTPUT / "source_oof_predictions.csv.gz"
    predictions_path = OUTPUT / "target_risk_predictions.csv.gz"
    oof.to_csv(oof_path, index=False, compression="gzip")
    predictions.to_csv(predictions_path, index=False, compression="gzip")
    units, comparison = evaluate(oof)
    units_path, comparison_path = OUTPUT / "source_unit_evaluation.csv", OUTPUT / "source_model_comparison.csv"
    units.to_csv(units_path, index=False)
    comparison.to_csv(comparison_path, index=False)
    point_gains = paired_gains(units, "R2_point_geometry")
    shuffled_gains = paired_gains(units, "R5_energy_shuffled_distribution")
    point_path, shuffled_path = OUTPUT / "source_gain_over_point.csv", OUTPUT / "source_gain_over_shuffled.csv"
    point_gains.to_csv(point_path, index=False)
    shuffled_gains.to_csv(shuffled_path, index=False)
    manifest = {
        "schema": SCHEMA, "phase": "E1_label_free", "seeds": list(SEEDS),
        "traits": list(TRAITS), "mechanisms": list(MECHANISMS), "doses": list(DOSES),
        "outcome": "log(sqrt(mean squared trait error over symmetric +/- acquisition pair)+1e-4)",
        "primary_contrast": "R4_point_plus_distribution versus R2_point_geometry",
        "negative_control": "R4 versus energy-stratified within-domain/dose shuffled distribution features",
        "outer_split": "within seed leave-one-source-domain-out; repeated doses remain inside held domain",
        "ridge_alpha": RIDGE_ALPHA, "positive_fraction_gate": POSITIVE_FRACTION_GATE,
        "target_labels_read": False, "model_training": False,
        "source_rows": int(len(source)), "target_rows": int(len(target)),
        "input_sha256": {
            "exp31e_lock": sha256(EXP31E / "target_label_free_lock.json"),
            "source_scale": sha256(SOURCE_SCALE), "code": sha256(Path(__file__)),
        },
    }
    manifest_path = OUTPUT / "protocol_manifest.json"
    write_json(manifest_path, manifest)
    locked = [source_path, target_path, oof_path, predictions_path, units_path,
              comparison_path, point_path, shuffled_path, manifest_path]
    lock = {"schema": SCHEMA, "status": "frozen_before_target_labels",
            "target_labels_read": False, "artifact_sha256": _hashes(locked)}
    write_json(OUTPUT / "target_label_free_lock.json", lock)
    status = {
        "schema": SCHEMA, "status": "complete_label_free",
        "source_scale_distribution_over_point": gain_summary(point_gains, "scale"),
        "source_scale_distribution_over_shuffled": gain_summary(shuffled_gains, "scale"),
        "target_predictions_frozen": True, "target_labels_read": False,
    }
    write_json(OUTPUT / "label_free_status.json", status)
    return status


def verify_lock():
    path = OUTPUT / "target_label_free_lock.json"
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock.get("target_labels_read") is not False:
        raise RuntimeError("Invalid label-free lock")
    for relative, expected in lock["artifact_sha256"].items():
        item = OUTPUT / relative
        if not item.is_file() or sha256(item) != expected:
            raise RuntimeError(f"Locked artifact changed: {relative}")
    return lock


def load_target_labels():
    from source_encoder_physical_fidelity_stage2 import row_ids, trait_tensor

    labels = {}
    bel = pd.read_csv(PINN_ROOT / "bel_traits.csv", index_col=0)
    labels["Bel"] = (trait_tensor(bel).numpy(), bel.index.astype(str).to_numpy())
    fft = pd.read_csv(PINN_ROOT / "fft_traits.csv", index_col=0)
    labels["FFT"] = (trait_tensor(fft).numpy(), row_ids(len(fft)))
    clean = DATA_ROOT / "testing_cleaned_by_source"
    for domain in ("BNL", "japan", "NGEE_arctic", "NGEE_panama", "QGRAD"):
        frame = pd.read_csv(clean / domain / "all_traits.csv", index_col=0)
        labels[domain] = (trait_tensor(frame).numpy(), frame.index.astype(str).to_numpy())
    return labels


def target_truth(features: pd.DataFrame, labels) -> pd.DataFrame:
    rows = []
    for domain, part in features.groupby("domain", sort=True):
        values, ids = labels[str(domain)]
        truth = pd.DataFrame({"sample_id": np.asarray(ids).astype(str)})
        for index, trait in enumerate(TRAITS):
            truth[f"label_{trait}"] = values[:, index]
        joined = part.merge(truth, on="sample_id", how="left", validate="many_to_one", indicator=True)
        if (joined._merge != "both").any():
            raise RuntimeError(f"Target label join failed: {domain}")
        for trait in TRAITS:
            y = joined[f"label_{trait}"].to_numpy(float)
            plus = joined[f"mu_plus_{trait}"].to_numpy(float)
            minus = joined[f"mu_minus_{trait}"].to_numpy(float)
            valid = np.isfinite(y) & np.isfinite(plus) & np.isfinite(minus)
            risk = np.sqrt(0.5 * ((plus[valid] - y[valid]) ** 2 + (minus[valid] - y[valid]) ** 2))
            for (_, item), value in zip(joined.loc[valid].iterrows(), risk):
                rows.append({
                    "seed": int(item.seed), "domain": str(domain), "sample_id": str(item.sample_id),
                    "dose": float(item.dose), "mechanism": str(item.mechanism), "trait": trait,
                    "actual_risk": float(value), "truth_log_risk": float(math.log(float(value) + ERROR_FLOOR)),
                })
    return pd.DataFrame(rows)


def write_figure(source_units: pd.DataFrame, target_units: pd.DataFrame):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    for axis, title, units in zip(axes, ("Source LODO", "External test"), (source_units, target_units)):
        point = paired_gains(units, "R2_point_geometry")
        current = point.groupby("mechanism").agg(rho=("rho_gain", "mean"), mae=("log_mae_gain", "mean"))
        current = current.reindex(MECHANISMS)
        x = np.arange(len(current))
        axis.bar(x - 0.18, current.rho, 0.36, label="Spearman gain")
        axis.bar(x + 0.18, current.mae, 0.36, label="log-MAE gain")
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xticks(x, ["scale", "offset matched", "wavelength matched"], rotation=20, ha="right")
        axis.set_title(title)
        axis.set_ylabel("distribution gain over point geometry")
        axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT / "residual_distribution_risk_stress.png", dpi=180)
    plt.close(figure)


def run_postlabel() -> dict:
    lock = verify_lock()
    post = OUTPUT / "postlabel"
    post.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(OUTPUT / "target_paired_risk_features.csv.gz", dtype={"sample_id": str})
    truth = target_truth(features, load_target_labels())
    prediction = pd.read_csv(OUTPUT / "target_risk_predictions.csv.gz", dtype={"sample_id": str})
    analysis = prediction.merge(
        truth, on=["seed", "domain", "sample_id", "dose", "mechanism", "trait"],
        how="inner", validate="many_to_one",
    )
    analysis["absolute_log_error"] = np.abs(analysis.predicted_log_risk - analysis.truth_log_risk)
    analysis.to_csv(post / "target_sample_evaluation.csv.gz", index=False, compression="gzip")
    units, comparison = evaluate(analysis)
    units.to_csv(post / "target_unit_evaluation.csv", index=False)
    comparison.to_csv(post / "target_model_comparison.csv", index=False)
    point = paired_gains(units, "R2_point_geometry")
    shuffled = paired_gains(units, "R5_energy_shuffled_distribution")
    point.to_csv(post / "target_gain_over_point.csv", index=False)
    shuffled.to_csv(post / "target_gain_over_shuffled.csv", index=False)
    source_units = pd.read_csv(OUTPUT / "source_unit_evaluation.csv")
    source_point = pd.read_csv(OUTPUT / "source_gain_over_point.csv")
    source_shuffled = pd.read_csv(OUTPUT / "source_gain_over_shuffled.csv")
    source_primary = gain_summary(source_point, "scale")
    target_primary = gain_summary(point, "scale")
    source_control = gain_summary(source_shuffled, "scale")
    target_control = gain_summary(shuffled, "scale")
    supported = bool(
        source_primary["supported"] and target_primary["supported"]
        and source_control["supported"] and target_control["supported"]
    )
    route = (
        "residual_distribution_adds_transferable_acquisition_risk"
        if supported else "no_transferable_distribution_increment_over_point_geometry"
    )
    status = {
        "schema": SCHEMA, "status": "complete_postlabel", "route": route,
        "source_scale_over_point": source_primary, "target_scale_over_point": target_primary,
        "source_scale_over_shuffled": source_control, "target_scale_over_shuffled": target_control,
        "target_labels_read_after_lock": True, "locked_artifacts_verified": len(lock["artifact_sha256"]),
        "label_free_lock_sha256": sha256(OUTPUT / "target_label_free_lock.json"),
        "model_training": False,
    }
    write_json(post / "final_status.json", status)
    write_figure(source_units, units)
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("label-free", "postlabel", "all"), default="all")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.phase in ("label-free", "all"):
        print(json.dumps(run_label_free(args.device), indent=2))
    if args.phase in ("postlabel", "all"):
        print(json.dumps(run_postlabel(), indent=2))


if __name__ == "__main__":
    main()
