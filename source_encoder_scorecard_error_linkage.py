"""Test whether controlled encoder-physics scores predict real trait errors.

Phase E1 uses source-validation labels only, extracts label-free target scores,
fits source-only risk models, and freezes target predictions with SHA-256.
Phase E2 verifies that lock before reading target labels for confirmation.
No encoder/decoder is trained or modified.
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
OUTPUT = ROOT / "output_source_signed_residual_distribution/encoder_scorecard_error_linkage_v1"
EXP31E = ROOT / "output_exp31e/exp31e_full_reproducibility/exp31e_current_state_jacobian_v1"
STAGE2 = ROOT / "output_source_signed_residual_distribution/encoder_physical_fidelity_stage2_v1"
SOURCE_SCALE = ROOT / "experiment_v3_20260724/exp20a_jacobian_geometry_v1/source_wavelength_scale.npy"
PINN_ROOT = ROOT / "pinn_data_submission"
DATA_ROOT = ROOT / "prospectpro_datasets"

SCHEMA = "encoder_physical_fidelity_scorecard_error_linkage_v1"
SEEDS = (11, 22, 33, 44, 55)
TRAITS = ("N", "Cab", "Car", "Anth", "Brown", "Cw", "Prot", "CBC")
ERROR_FLOOR = 1e-4
RIDGE_ALPHA = 10.0
MINIMUM_LABELS = 20
MINIMUM_TRAIN_DOMAINS = 2
UNIT_POSITIVE_FRACTION_GATE = 0.60
EPS = 1e-8

BASE_FEATURES = (
    "closure_rms",
    "residual_anomaly_rms",
    "spectral_ood",
    "state_ood",
    "encoder_uncertainty",
    "clip_fraction",
)
STATE_FEATURES = (
    "state_tracking_cosine",
    "state_tracking_gain_error",
    "state_tracking_relative_error",
)
ACQUISITION_GLOBAL_FEATURES = (
    "scale_leakage_total",
    "wavelength_leakage_total",
    "noise_leakage_total",
)
NORMAL_FEATURES = (
    "current_normal_rms",
    "current_tangent_fraction",
    "matched_minus_shuffled_fraction",
)
CONSTRAINT_FEATURES = ("residual_constraint_penalty",)


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def safe_spearman(left: Sequence[float], right: Sequence[float]) -> float:
    x, y = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 5 or np.ptp(x[valid]) < EPS or np.ptp(y[valid]) < EPS:
        return math.nan
    return float(spearmanr(x[valid], y[valid]).statistic)


def row_cosine(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    return np.sum(left * right, axis=1) / np.maximum(denominator, EPS)


def finite_matrix(value: np.ndarray, medians: np.ndarray | None = None):
    matrix = np.asarray(value, dtype=np.float64)
    if medians is None:
        medians = np.nanmedian(np.where(np.isfinite(matrix), matrix, np.nan), axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
    return np.where(np.isfinite(matrix), matrix, medians[None]), np.asarray(medians)


def model_columns(model: str, trait: str) -> tuple[str, ...]:
    scale = ("scale_leakage_total", f"scale_leakage_{trait}")
    acquisitions = (*scale, "wavelength_leakage_total", "noise_leakage_total")
    physics = (*STATE_FEATURES, *NORMAL_FEATURES, *CONSTRAINT_FEATURES)
    models = {
        "M0_constant": (),
        "M1_conventional": BASE_FEATURES,
        "M2_scale_leakage": (*BASE_FEATURES, *scale),
        "M3_all_acquisition": (*BASE_FEATURES, *acquisitions),
        "M4_physics_without_acquisition": (*BASE_FEATURES, *physics),
        "M5_full_scorecard": (*BASE_FEATURES, *physics, *acquisitions),
    }
    return tuple(models[model])


MODELS = (
    "M0_constant",
    "M1_conventional",
    "M2_scale_leakage",
    "M3_all_acquisition",
    "M4_physics_without_acquisition",
    "M5_full_scorecard",
)


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, y: np.ndarray,
                columns: Sequence[str]) -> np.ndarray:
    if not columns:
        return np.full(len(test), np.median(y), dtype=float)
    x_train, medians = finite_matrix(train.loc[:, list(columns)].to_numpy(float))
    x_test, _ = finite_matrix(test.loc[:, list(columns)].to_numpy(float), medians)
    scaler = StandardScaler().fit(x_train)
    model = Ridge(alpha=RIDGE_ALPHA).fit(scaler.transform(x_train), y)
    return model.predict(scaler.transform(x_test))


def source_oof_and_target_predictions(source: pd.DataFrame, target: pd.DataFrame):
    oof_rows, target_rows, coefficient_rows = [], [], []
    for seed in SEEDS:
        source_seed = source[source.seed == seed].copy()
        target_seed = target[target.seed == seed].copy()
        for trait in TRAITS:
            error_column = f"abs_error_{trait}"
            valid = np.isfinite(source_seed[error_column].to_numpy(float))
            labeled = source_seed.loc[valid].copy()
            if len(labeled) < MINIMUM_LABELS or labeled.domain.nunique() < 2:
                continue
            response = np.log(labeled[error_column].to_numpy(float) + ERROR_FLOOR)
            for model_name in MODELS:
                columns = model_columns(model_name, trait)
                for heldout in sorted(labeled.domain.unique()):
                    train_mask = labeled.domain != heldout
                    test_mask = ~train_mask
                    if (
                        train_mask.sum() < MINIMUM_LABELS
                        or test_mask.sum() < MINIMUM_LABELS
                        or labeled.loc[train_mask, "domain"].nunique() < MINIMUM_TRAIN_DOMAINS
                    ):
                        continue
                    prediction = fit_predict(
                        labeled.loc[train_mask], labeled.loc[test_mask],
                        response[train_mask.to_numpy()], columns,
                    )
                    current = labeled.loc[test_mask, ["domain", "sample_id"]]
                    for (_, item), truth, estimate in zip(
                        current.iterrows(), response[test_mask.to_numpy()], prediction
                    ):
                        oof_rows.append({
                            "seed": seed, "domain": str(item.domain),
                            "sample_id": str(item.sample_id), "trait": trait,
                            "model": model_name,
                            "truth_log_abs_error": float(truth),
                            "predicted_log_abs_error": float(estimate),
                        })
                prediction = fit_predict(labeled, target_seed, response, columns)
                for (_, item), estimate in zip(target_seed.iterrows(), prediction):
                    target_rows.append({
                        "seed": seed, "domain": str(item.domain),
                        "sample_id": str(item.sample_id), "trait": trait,
                        "model": model_name,
                        "predicted_log_abs_error": float(estimate),
                        "predicted_abs_error": float(max(math.exp(float(estimate)) - ERROR_FLOOR, 0.0)),
                    })
                if columns:
                    matrix, medians = finite_matrix(labeled.loc[:, list(columns)].to_numpy(float))
                    scaler = StandardScaler().fit(matrix)
                    estimator = Ridge(alpha=RIDGE_ALPHA).fit(scaler.transform(matrix), response)
                    for feature, coefficient in zip(columns, estimator.coef_):
                        coefficient_rows.append({
                            "seed": seed, "trait": trait, "model": model_name,
                            "feature": feature, "standardized_coefficient": float(coefficient),
                            "imputation_median": float(medians[list(columns).index(feature)]),
                        })
    oof = pd.DataFrame(oof_rows)
    oof["absolute_log_error"] = np.abs(
        oof.predicted_log_abs_error - oof.truth_log_abs_error
    )
    return oof, pd.DataFrame(target_rows), pd.DataFrame(coefficient_rows)


def evaluate_predictions(table: pd.DataFrame, *, truth_abs_column: str | None = None):
    rows = []
    for (seed, domain, trait, model), part in table.groupby(
        ["seed", "domain", "trait", "model"], sort=True
    ):
        if len(part) < MINIMUM_LABELS:
            continue
        truth_log = part.truth_log_abs_error.to_numpy(float)
        predicted_log = part.predicted_log_abs_error.to_numpy(float)
        if truth_abs_column is None:
            truth_abs = np.maximum(np.exp(truth_log) - ERROR_FLOOR, 0.0)
        else:
            truth_abs = part[truth_abs_column].to_numpy(float)
        predicted_abs = np.maximum(np.exp(predicted_log) - ERROR_FLOOR, 0.0)
        threshold = np.quantile(predicted_abs, 0.80)
        high = predicted_abs >= threshold
        rows.append({
            "seed": int(seed), "domain": str(domain), "trait": str(trait),
            "model": str(model), "n": int(len(part)),
            "sample_spearman": safe_spearman(predicted_log, truth_log),
            "log_error_mae": float(np.mean(np.abs(predicted_log - truth_log))),
            "top20_error_lift": float(np.mean(truth_abs[high]) / max(np.mean(truth_abs), EPS)),
        })
    units = pd.DataFrame(rows)
    summary = units.groupby(["trait", "model"], as_index=False).agg(
        macro_sample_spearman=("sample_spearman", "mean"),
        macro_log_error_mae=("log_error_mae", "mean"),
        macro_top20_error_lift=("top20_error_lift", "mean"),
        seed_domain_units=("domain", "size"),
        domains=("domain", "nunique"),
    )
    return units, summary


def paired_gains(units: pd.DataFrame, baseline: str = "M1_conventional") -> pd.DataFrame:
    index = ["seed", "domain", "trait"]
    rho = units.pivot_table(index=index, columns="model", values="sample_spearman")
    mae = units.pivot_table(index=index, columns="model", values="log_error_mae")
    rows = []
    for model in MODELS:
        if model == baseline or model not in rho or baseline not in rho or model not in mae:
            continue
        common = rho[[baseline, model]].dropna().index.intersection(
            mae[[baseline, model]].dropna().index
        )
        for key in common:
            rows.append({
                "seed": int(key[0]), "domain": str(key[1]), "trait": str(key[2]),
                "model": model,
                "rho_gain_over_conventional": float(rho.loc[key, model] - rho.loc[key, baseline]),
                "log_mae_gain_over_conventional": float(mae.loc[key, baseline] - mae.loc[key, model]),
            })
    return pd.DataFrame(rows)


def gain_summary(gains: pd.DataFrame, model: str) -> dict[str, float | int | bool]:
    current = gains[gains.model == model]
    if current.empty:
        return {"units": 0, "supported": False}
    rho = current.rho_gain_over_conventional.to_numpy(float)
    mae = current.log_mae_gain_over_conventional.to_numpy(float)
    return {
        "units": int(len(current)),
        "domains": int(current.domain.nunique()),
        "traits": int(current.trait.nunique()),
        "mean_rho_gain": float(np.mean(rho)),
        "mean_log_mae_gain": float(np.mean(mae)),
        "positive_rho_fraction": float(np.mean(rho > 0)),
        "positive_log_mae_fraction": float(np.mean(mae > 0)),
        "supported": bool(
            np.mean(rho) > 0 and np.mean(mae) > 0
            and np.mean(rho > 0) >= UNIT_POSITIVE_FRACTION_GATE
            and np.mean(mae > 0) >= UNIT_POSITIVE_FRACTION_GATE
        ),
    }


def _stable_noise(shape: tuple[int, int], seed: int, domain: str) -> np.ndarray:
    token = hashlib.sha256(f"{SCHEMA}|noise|{seed}|{domain}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(token[:8], "little"))
    return rng.normal(0.0, 0.005, size=shape)


def _aligned_spectra(parent, table: pd.DataFrame, role: str):
    import torch

    pieces = []
    for domain, part in table.groupby("domain", sort=False):
        if role == "source_validation":
            source = parent.source_validation[str(domain)][0]
            indices = np.asarray([int(str(item).rsplit("_", 1)[1]) for item in part.sample_id])
        else:
            source, ids = parent.targets[str(domain)]
            lookup = {str(item): index for index, item in enumerate(np.asarray(ids).astype(str))}
            missing = [str(item) for item in part.sample_id if str(item) not in lookup]
            if missing:
                raise RuntimeError(f"Target ID mismatch for {domain}: {missing[:3]}")
            indices = np.asarray([lookup[str(item)] for item in part.sample_id])
        pieces.append((part.index.to_numpy(), source[torch.as_tensor(indices)]))
    output = [None] * len(table)
    index_to_position = {value: position for position, value in enumerate(table.index)}
    for indices, spectra in pieces:
        for row_index, spectrum in zip(indices, spectra):
            output[index_to_position[row_index]] = spectrum
    return torch.stack(output)


def _encode_state(parent, encoder, observed: np.ndarray):
    from source_encoder_physical_fidelity_stage2 import spectrum_tensor

    mu, _ = parent._encode(encoder, spectrum_tensor(observed))
    return np.clip(mu, 0.0, 1.0).astype(np.float32)


def extract_controlled_features(parent, seed: int, baseline_table: pd.DataFrame,
                                role: str, state_scale: np.ndarray,
                                joint_direction: np.ndarray, copula_models,
                                source_scale: np.ndarray) -> pd.DataFrame:
    from source_controlled_fingerprint_stage1 import low_mode_attribution
    from source_shared_copula_transfer import blocks, transform_frozen
    from source_encoder_physical_fidelity_stage2 import (
        adaptive_state_target, shifted_spectra,
    )

    encoder, decoder, _ = parent._load_models(seed)
    spectra = _aligned_spectra(parent, baseline_table, role)
    base = parent._base(encoder, decoder, spectra)
    cached = baseline_table[[f"theta_hat_{trait}" for trait in TRAITS]].to_numpy(float)
    replay_error = np.max(np.abs(base["state"] - cached), axis=1)

    observed = base["observed"]
    scale_state = _encode_state(parent, encoder, np.clip(observed * 1.05, 0.0, 1.0))
    wavelength_state = _encode_state(parent, encoder, np.clip(shifted_spectra(observed, 2.0), 0.0, 1.0))
    noise_state = np.empty_like(base["state"])
    for domain, positions in baseline_table.groupby("domain", sort=False).indices.items():
        noisy = np.clip(observed[positions] + _stable_noise(observed[positions].shape, seed, str(domain)), 0.0, 1.0)
        noise_state[positions] = _encode_state(parent, encoder, noisy)

    target_state = adaptive_state_target(
        base["state"], 0.5 * state_scale * joint_direction
    )
    target_spectrum = np.clip(
        observed + parent._decode(decoder, target_state) - base["reconstructed"], 0.0, 1.0
    )
    recovered_state = _encode_state(parent, encoder, target_spectrum)
    target_delta = (target_state - base["state"]) / state_scale
    recovered_delta = (recovered_state - base["state"]) / state_scale
    target_norm2 = np.sum(target_delta**2, axis=1)

    residual_w = base["residual"][:, :2000] / source_scale[None]
    residual_model = copula_models["residual"]
    z, _ = transform_frozen(blocks(residual_w), residual_model["ecdf"])
    mode, _, eigenvalue = low_mode_attribution(z, residual_model["correlation"])
    low = eigenvalue < 1.0 - 1e-12
    penalty = np.log1p(np.maximum(-mode[:, low], 0.0).sum(axis=1) / 80.0)

    output = baseline_table.copy()
    for name, changed in (
        ("scale", scale_state), ("wavelength", wavelength_state), ("noise", noise_state)
    ):
        delta = (changed - base["state"]) / state_scale
        output[f"{name}_leakage_total"] = np.linalg.norm(delta, axis=1)
        if name == "scale":
            for trait_index, trait in enumerate(TRAITS):
                output[f"scale_leakage_{trait}"] = np.abs(delta[:, trait_index])
    output["state_tracking_cosine"] = row_cosine(recovered_delta, target_delta)
    gain = np.sum(recovered_delta * target_delta, axis=1) / np.maximum(target_norm2, EPS)
    output["state_tracking_gain_error"] = np.abs(gain - 1.0)
    output["state_tracking_relative_error"] = (
        np.linalg.norm(recovered_delta - target_delta, axis=1)
        / np.maximum(np.sqrt(target_norm2), EPS)
    )
    output["residual_constraint_penalty"] = penalty
    output["encoder_replay_max_abs"] = replay_error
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


def write_figure(source_units: pd.DataFrame, target_units: pd.DataFrame | None = None):
    import matplotlib.pyplot as plt

    panels = [("Source-validation LODO", paired_gains(source_units))]
    if target_units is not None:
        panels.append(("External test", paired_gains(target_units)))
    figure, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 5), squeeze=False)
    for axis, (title, gains) in zip(axes[0], panels):
        order = [item for item in MODELS if item not in ("M0_constant", "M1_conventional")]
        labels = [item.replace("M", "M").split("_", 1)[1] for item in order]
        x = np.arange(len(order))
        rho = [gains.loc[gains.model == item, "rho_gain_over_conventional"].mean() for item in order]
        mae = [gains.loc[gains.model == item, "log_mae_gain_over_conventional"].mean() for item in order]
        axis.bar(x - 0.18, rho, width=0.36, label="Spearman gain")
        axis.bar(x + 0.18, mae, width=0.36, label="log-MAE gain")
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xticks(x, labels, rotation=25, ha="right")
        axis.set_title(title)
        axis.set_ylabel("gain over conventional diagnostics")
        axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT / "scorecard_error_linkage.png", dpi=180)
    plt.close(figure)


def _artifact_hashes(paths: Sequence[Path]) -> dict[str, str]:
    return {str(path.relative_to(OUTPUT)).replace("\\", "/"): sha256(path) for path in paths}


def run_label_free(device_name: str = "cuda") -> dict:
    import torch
    from source_controlled_fingerprint_stage1 import _load_models
    from source_encoder_physical_fidelity_stage2 import build_parent

    OUTPUT.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_name if device_name != "cuda" or torch.cuda.is_available() else "cpu")
    source_base, target_base = load_baseline_tables()
    parent = build_parent(device)
    charts = np.load(STAGE2 / "state_chart_bank.npz")
    chart_lookup = {int(seed): index for index, seed in enumerate(charts["seeds"])}
    copula_models = _load_models()
    source_scale = np.load(SOURCE_SCALE).astype(np.float64)
    source_parts, target_parts = [], []
    for seed in SEEDS:
        position = chart_lookup[seed]
        for role, baseline, collector in (
            ("source_validation", source_base[source_base.seed == seed].reset_index(drop=True), source_parts),
            ("external_test", target_base[target_base.seed == seed].reset_index(drop=True), target_parts),
        ):
            collector.append(extract_controlled_features(
                parent, seed, baseline, role, charts["state_scale"][position],
                charts["joint_direction"][position], copula_models, source_scale,
            ))
        print(f"completed controlled scorecard seed {seed}", flush=True)
    source = pd.concat(source_parts, ignore_index=True)
    target = pd.concat(target_parts, ignore_index=True)
    replay_max = float(max(source.encoder_replay_max_abs.max(), target.encoder_replay_max_abs.max()))
    if replay_max > 1e-3:
        raise RuntimeError("Frozen encoder replay differs from Exp31E cached states")

    source_path = OUTPUT / "source_scorecard_features.csv.gz"
    target_path = OUTPUT / "target_scorecard_features.csv.gz"
    source.to_csv(source_path, index=False, compression="gzip")
    target.drop(columns=[column for column in target if column.startswith("label_") or column.startswith("abs_error_")]).to_csv(
        target_path, index=False, compression="gzip"
    )
    oof, predictions, coefficients = source_oof_and_target_predictions(source, target)
    oof_path = OUTPUT / "source_oof_predictions.csv.gz"
    prediction_path = OUTPUT / "target_risk_predictions.csv.gz"
    coefficient_path = OUTPUT / "source_model_coefficients.csv.gz"
    oof.to_csv(oof_path, index=False, compression="gzip")
    predictions.to_csv(prediction_path, index=False, compression="gzip")
    coefficients.to_csv(coefficient_path, index=False, compression="gzip")
    units, summary = evaluate_predictions(oof)
    gains = paired_gains(units)
    units_path = OUTPUT / "source_unit_evaluation.csv"
    summary_path = OUTPUT / "source_model_comparison.csv"
    gains_path = OUTPUT / "source_paired_gains.csv"
    units.to_csv(units_path, index=False)
    summary.to_csv(summary_path, index=False)
    gains.to_csv(gains_path, index=False)

    source_full = gain_summary(gains, "M5_full_scorecard")
    source_scale_gain = gain_summary(gains, "M2_scale_leakage")
    manifest = {
        "schema": SCHEMA,
        "phase": "E1_label_free",
        "seeds": list(SEEDS),
        "traits": list(TRAITS),
        "models": {model: list(model_columns(model, "<trait>")) for model in MODELS},
        "outcome": "log(abs(normalized encoder trait error) + 1e-4)",
        "outer_split": "within seed leave-one-source-domain-out",
        "ridge_alpha": RIDGE_ALPHA,
        "success_gate": "positive mean Spearman and log-MAE gain with >=0.60 positive seed-domain-trait units in both source LODO and external test",
        "target_labels_read": False,
        "model_training": False,
        "source_rows": int(len(source)),
        "target_rows": int(len(target)),
        "encoder_replay_tolerance": 1e-3,
        "encoder_replay_max_abs": replay_max,
        "input_sha256": {
            "stage2_status": sha256(STAGE2 / "status.json"),
            "exp31e_lock": sha256(EXP31E / "target_label_free_lock.json"),
            "source_scale": sha256(SOURCE_SCALE),
            "code": sha256(Path(__file__)),
        },
    }
    manifest_path = OUTPUT / "protocol_manifest.json"
    write_json(manifest_path, manifest)
    locked = [source_path, target_path, oof_path, prediction_path, coefficient_path,
              units_path, summary_path, gains_path, manifest_path]
    lock = {
        "schema": SCHEMA, "status": "frozen_before_target_labels",
        "target_labels_read": False, "artifact_sha256": _artifact_hashes(locked),
    }
    lock_path = OUTPUT / "target_label_free_lock.json"
    write_json(lock_path, lock)
    status = {
        "schema": SCHEMA, "status": "complete_label_free",
        "source_full_scorecard": source_full,
        "source_scale_leakage": source_scale_gain,
        "target_predictions_frozen": True,
        "target_labels_read": False,
    }
    write_json(OUTPUT / "label_free_status.json", status)
    write_figure(units)
    return status


def verify_lock() -> dict:
    lock_path = OUTPUT / "target_label_free_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("target_labels_read") is not False:
        raise RuntimeError("Invalid target-label-free lock")
    for relative, expected in lock["artifact_sha256"].items():
        path = OUTPUT / relative
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"Locked artifact changed: {relative}")
    return lock


def load_target_labels():
    import torch
    from source_encoder_physical_fidelity_stage2 import row_ids, trait_tensor

    labels = {}
    bel = pd.read_csv(PINN_ROOT / "bel_traits.csv", index_col=0)
    labels["Bel"] = (trait_tensor(bel), bel.index.astype(str).to_numpy())
    fft = pd.read_csv(PINN_ROOT / "fft_traits.csv", index_col=0)
    labels["FFT"] = (trait_tensor(fft), row_ids(len(fft)))
    clean = DATA_ROOT / "testing_cleaned_by_source"
    for domain in ("BNL", "japan", "NGEE_arctic", "NGEE_panama", "QGRAD"):
        frame = pd.read_csv(clean / domain / "all_traits.csv", index_col=0)
        labels[domain] = (trait_tensor(frame), frame.index.astype(str).to_numpy())
    return labels


def actual_target_errors(features: pd.DataFrame, target_labels) -> pd.DataFrame:
    rows = []
    for (seed, domain), part in features.groupby(["seed", "domain"], sort=True):
        values, ids = target_labels[str(domain)]
        label_frame = pd.DataFrame({"sample_id": np.asarray(ids).astype(str)})
        value = values.numpy()
        for index, trait in enumerate(TRAITS):
            label_frame[f"label_{trait}"] = value[:, index]
        merged = part.merge(label_frame, on="sample_id", how="left", validate="one_to_one", indicator=True)
        if (merged._merge != "both").any():
            raise RuntimeError(f"Target label join failed for {domain}")
        for trait in TRAITS:
            prediction = merged[f"mu_{trait}"].to_numpy(float)
            truth = merged[f"label_{trait}"].to_numpy(float)
            valid = np.isfinite(prediction) & np.isfinite(truth)
            error = np.abs(prediction[valid] - truth[valid])
            for sample_id, item in zip(merged.loc[valid, "sample_id"], error):
                rows.append({
                    "seed": int(seed), "domain": str(domain), "sample_id": str(sample_id),
                    "trait": trait, "actual_abs_error": float(item),
                    "truth_log_abs_error": float(math.log(float(item) + ERROR_FLOOR)),
                })
    return pd.DataFrame(rows)


def write_report(final: dict, source_summary: dict, target_summary: dict) -> None:
    route = final["route"]
    lines = [
        "# Encoder physical-fidelity scorecard versus real prediction error", "",
        f"Route: `{route}`", "",
        "Five frozen encoder seeds were evaluated. No model weights or training objective were changed. Controlled scorecard features and target risk predictions were frozen before external labels were loaded.", "",
        "## Predeclared comparison", "",
        "The reference is conventional reconstruction/OOD diagnostics. Positive gain means a scorecard model improves within-domain sample error ranking (Spearman) or lowers log-error MAE. The support gate requires positive mean gains and at least 60% positive seed-domain-trait units for both measures, independently in source LODO and external test.", "",
        "## Main evidence", "",
        f"- Source full scorecard: mean Spearman gain {source_summary.get('mean_rho_gain', math.nan):+.3f}; mean log-MAE gain {source_summary.get('mean_log_mae_gain', math.nan):+.3f}; positive fractions {source_summary.get('positive_rho_fraction', math.nan):.3f}/{source_summary.get('positive_log_mae_fraction', math.nan):.3f}.",
        f"- External full scorecard: mean Spearman gain {target_summary.get('mean_rho_gain', math.nan):+.3f}; mean log-MAE gain {target_summary.get('mean_log_mae_gain', math.nan):+.3f}; positive fractions {target_summary.get('positive_rho_fraction', math.nan):.3f}/{target_summary.get('positive_log_mae_fraction', math.nan):.3f}.",
        f"- Source scale-only support: {final['source_scale_leakage']['supported']}; external scale-only support: {final['target_scale_leakage']['supported']}.", "",
        "## Claim boundary", "",
        "A positive result supports use of the scorecard as an empirical same-model risk diagnostic. It does not prove absolute trait correctness or identify the causal origin of an uncontrolled field residual. A negative result leaves the scorecard as a geometric/behavioral encoder audit.",
    ]
    (OUTPUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_postlabel() -> dict:
    lock = verify_lock()
    post = OUTPUT / "postlabel"
    post.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(OUTPUT / "target_scorecard_features.csv.gz", dtype={"sample_id": str})
    actual = actual_target_errors(features, load_target_labels())
    prediction = pd.read_csv(OUTPUT / "target_risk_predictions.csv.gz", dtype={"sample_id": str})
    evaluation = prediction.merge(
        actual, on=["seed", "domain", "sample_id", "trait"],
        how="inner", validate="many_to_one",
    )
    evaluation["absolute_log_error"] = np.abs(
        evaluation.predicted_log_abs_error - evaluation.truth_log_abs_error
    )
    evaluation.to_csv(post / "target_sample_evaluation.csv.gz", index=False, compression="gzip")
    units, comparison = evaluate_predictions(evaluation, truth_abs_column="actual_abs_error")
    gains = paired_gains(units)
    units.to_csv(post / "target_unit_evaluation.csv", index=False)
    comparison.to_csv(post / "target_model_comparison.csv", index=False)
    gains.to_csv(post / "target_paired_gains.csv", index=False)

    source_gains = pd.read_csv(OUTPUT / "source_paired_gains.csv")
    source_full = gain_summary(source_gains, "M5_full_scorecard")
    target_full = gain_summary(gains, "M5_full_scorecard")
    source_scale_gain = gain_summary(source_gains, "M2_scale_leakage")
    target_scale_gain = gain_summary(gains, "M2_scale_leakage")
    if source_full["supported"] and target_full["supported"]:
        route = "scorecard_increment_supported_and_external_confirmed"
    elif source_full["supported"]:
        route = "source_scorecard_signal_not_external_confirmed"
    elif target_full["supported"]:
        route = "external_only_signal_not_source_reproducible"
    else:
        route = "no_incremental_error_prediction_support"
    status = {
        "schema": SCHEMA, "status": "complete_postlabel",
        "route": route,
        "source_full_scorecard": source_full,
        "target_full_scorecard": target_full,
        "source_scale_leakage": source_scale_gain,
        "target_scale_leakage": target_scale_gain,
        "target_labels_read_after_lock": True,
        "label_free_lock_sha256": sha256(OUTPUT / "target_label_free_lock.json"),
        "locked_artifacts_verified": len(lock["artifact_sha256"]),
        "model_training": False,
    }
    write_json(post / "final_status.json", status)
    source_units = pd.read_csv(OUTPUT / "source_unit_evaluation.csv")
    write_figure(source_units, units)
    write_report(status, source_full, target_full)
    return status


def main() -> None:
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
