"""Exp34C: dose-response common-support feasibility audit.

Five controlled mechanisms are evaluated at non-zero signed doses.  The frozen
Exp34A anchors, encoder checkpoints, source-trained wavelength scales and state
directions are reused.  Curves are matched within the same observed spectrum
using development-fitted residual-point coordinates.  This stage tests common
support only; it does not fit a residual-distribution or risk classifier.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import exp34a_cross_encoder_residual_scorecard as expa
import exp34b_point_matched_distribution_audit as expb
import retrain_peng_pro_adapted_encoder as peng_training
import source_encoder_physical_fidelity_stage2 as stage2


ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "output_source_signed_residual_distribution" / "exp34a_cross_encoder_residual_scorecard_v1"
OUTPUT = ROOT / "output_source_signed_residual_distribution" / "exp34c_dose_response_common_support_v1"
SCHEMA = "exp34c_dose_response_common_support_v1"
MODELS = ("V12d", "PengPRO")
SEEDS = (11, 22, 33, 44, 55)
DOSE_FACTORS = (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5)
FAMILIES = ("scale", "wavelength_shift", "noise", "state_single_cw", "state_joint_matched")
ACQUISITION = ("scale", "wavelength_shift", "noise")
CALIPER_QUANTILE = 0.75
CALIPER_GRID = (0.10, 0.25, 0.50, 0.75, 0.90)
EXPERIMENT_SEED = 20260910
EPS = 1e-12


@dataclass(frozen=True)
class Config:
    dose_factors: tuple[float, ...] = DOSE_FACTORS
    caliper_quantile: float = CALIPER_QUANTILE
    encoder_batch_size: int = 32
    decoder_batch_size: int = 128
    jacobian_step: float = 0.01
    svd_relative_cutoff: float = 1e-4
    use_amp: bool = True
    amp_dtype: str = "float16"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_upstream_model(model: str, seed: int):
    cache = UPSTREAM / "seed_cache" / f"{model}_{seed}"
    complete = json.loads((cache / "complete.json").read_text(encoding="utf-8"))
    for name, expected in complete["files"].items():
        if sha256(cache / name) != expected:
            raise RuntimeError(f"Modified Exp34A seed cache: {cache / name}")
    with np.load(cache / "distribution_models.npz") as payload:
        frozen = {name: payload[name].copy() for name in ("wavelength_scale", "state_scale", "joint_direction")}
    return cache, frozen


def dose_candidates(runtime, decoder, baseline, frozen, seed: int, factor: float):
    observed = baseline["observed"]
    state = baseline["state"]
    base_decoded = baseline["reconstructed"]
    scale = np.clip(observed * (1.0 + factor * stage2.ACQUISITION_LEVELS["scale"]), 0.0, 1.0)
    wavelength = np.clip(
        stage2.shifted_spectra(observed, factor * stage2.ACQUISITION_LEVELS["wavelength_shift"]), 0.0, 1.0
    )
    rng = np.random.default_rng(stage2.stable_seed(stage2.EXPERIMENT_SEED, seed, "noise"))
    unit_noise = rng.normal(0.0, stage2.ACQUISITION_LEVELS["noise"], observed.shape)
    noise = np.clip(observed + factor * unit_noise, 0.0, 1.0)

    cw_delta = np.zeros(8, dtype=np.float64)
    cw_delta[stage2.CW_INDEX] = factor * stage2.STATE_SINGLE_DOSE
    cw_target = np.clip(state + cw_delta, 0.0, 1.0).astype(np.float32)
    joint_delta = factor * stage2.STATE_JOINT_DOSE * frozen["state_scale"] * frozen["joint_direction"]
    joint_target = np.clip(state + joint_delta, 0.0, 1.0).astype(np.float32)
    cw = np.clip(observed + runtime.decode(decoder, cw_target) - base_decoded, 0.0, 1.0)
    joint = np.clip(observed + runtime.decode(decoder, joint_target) - base_decoded, 0.0, 1.0)
    return {
        "scale": (scale, None), "wavelength_shift": (wavelength, None), "noise": (noise, None),
        "state_single_cw": (cw, cw_target), "state_joint_matched": (joint, joint_target),
    }


def score_candidate(runtime, encoder, decoder, baseline, base_components, base_point, frozen, candidate):
    changed = runtime.base(encoder, decoder, peng_training.spectrum_tensor(candidate))
    changed_components = expa.decompose(runtime, decoder, changed, frozen["wavelength_scale"])
    changed_point = expa.point_scores(changed_components)
    residual_delta = changed_components["residual"] - base_components["residual"]
    _, residual_delta_normal, _ = stage2.project_components(
        changed_components["jacobian_w"], residual_delta, cutoff=runtime.config.svd_relative_cutoff
    )
    residual_energy = np.sum(residual_delta ** 2, axis=1)
    input_delta = changed["observed"][:, :2000] - baseline["observed"][:, :2000]
    return {
        "delta_log_total_rms": np.log(changed_point["total_rms"] + EPS) - np.log(base_point["total_rms"] + EPS),
        "delta_log_tangent_rms": np.log(changed_point["tangent_rms"] + EPS) - np.log(base_point["tangent_rms"] + EPS),
        "delta_log_normal_rms": np.log(changed_point["normal_rms"] + EPS) - np.log(base_point["normal_rms"] + EPS),
        "delta_normal_fraction": changed_point["normal_fraction"] - base_point["normal_fraction"],
        "residual_change_ratio": np.linalg.norm(residual_delta, axis=1) / np.maximum(np.linalg.norm(input_delta, axis=1), EPS),
        "residual_change_normal_fraction": np.sum(residual_delta_normal ** 2, axis=1) / np.maximum(residual_energy, EPS),
        "input_delta_rms": np.sqrt(np.mean(input_delta ** 2, axis=1)),
    }


def generate_seed(model: str, seed: int, runtime, spectra, registry, output: Path, config: Config):
    cache = output / "seed_cache" / f"{model}_{seed}"
    cache.mkdir(parents=True, exist_ok=True)
    data_path, complete_path = cache / "dose_response.csv.gz", cache / "complete.json"
    if complete_path.is_file():
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        if complete.get("schema") != SCHEMA or complete.get("dose_factors") != list(config.dose_factors):
            raise RuntimeError(f"Stale Exp34C cache: {cache}")
        if sha256(data_path) != complete["sha256"]:
            raise RuntimeError(f"Modified Exp34C cache: {data_path}")
        return pd.read_csv(data_path)

    started = time.time()
    upstream_cache, frozen = load_upstream_model(model, seed)
    encoder, decoder, checkpoint = expa.load_model(model, seed, runtime.device)
    baseline = runtime.base(encoder, decoder, spectra)
    base_components = expa.decompose(runtime, decoder, baseline, frozen["wavelength_scale"])
    base_point = expa.point_scores(base_components)
    rows = []
    for factor in config.dose_factors:
        candidates = dose_candidates(runtime, decoder, baseline, frozen, seed, factor)
        for family in FAMILIES:
            candidate, _ = candidates[family]
            score = score_candidate(
                runtime, encoder, decoder, baseline, base_components, base_point, frozen, candidate
            )
            for index, item in registry.iterrows():
                row = {
                    "model_family": model, "seed": seed, **item.to_dict(),
                    "family": family,
                    "mechanism": "acquisition" if family in ACQUISITION else "matched_state",
                    "dose_factor": factor,
                    "absolute_dose_factor": abs(factor),
                }
                row.update({name: float(value[index]) for name, value in score.items()})
                rows.append(row)
        print(f"[Exp34C] {model} seed {seed} dose {factor:+.1f}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(data_path, index=False, compression={"method": "gzip", "mtime": 0}, lineterminator="\n")
    write_json(complete_path, {
        "schema": SCHEMA, "dose_factors": list(config.dose_factors), "rows": len(frame),
        "sha256": sha256(data_path), "upstream_cache": str(upstream_cache.relative_to(ROOT)),
        "checkpoint_sha256": checkpoint["checkpoint_sha256"], "elapsed_seconds": time.time() - started,
    })
    del encoder, decoder
    gc.collect()
    torch.cuda.empty_cache()
    return frame


def curve_matches(frame: pd.DataFrame, scaler: StandardScaler) -> pd.DataFrame:
    prepared = frame.copy()
    prepared["label"] = (prepared.mechanism == "acquisition").astype(int)
    pairs = expb.anchor_matches(prepared, scaler)
    if pairs.empty:
        return pairs
    pairs["positive_dose_factor"] = prepared.loc[pairs.positive_index, "dose_factor"].to_numpy(float)
    pairs["negative_dose_factor"] = prepared.loc[pairs.negative_index, "dose_factor"].to_numpy(float)
    return pairs


def fit_point_classifier(train: pd.DataFrame, test: pd.DataFrame):
    x_train, x_test = expb.finite_arrays(train, test, expb.POINT_FEATURES)
    scaler = StandardScaler().fit(x_train)
    classifier = LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=3000, random_state=EXPERIMENT_SEED
    ).fit(scaler.transform(x_train), train.label.to_numpy(int))
    return classifier.predict_proba(scaler.transform(x_test))[:, 1]


def run_matching(curves: pd.DataFrame, config: Config):
    prediction_rows, diagnostic_rows, match_rows, sensitivity_rows = [], [], [], []
    for model in MODELS:
        current = curves[curves.model_family == model].copy()
        current["label"] = (current.mechanism == "acquisition").astype(int)
        for target_seed in SEEDS:
            for role in ("development", "external_test"):
                for dataset in current[current.role == role].dataset.unique():
                    fit = current[(current.role == "development") & (current.seed != target_seed)]
                    if role == "development":
                        fit = fit[fit.dataset != dataset]
                    test = current[(current.role == role) & (current.seed == target_seed) & (current.dataset == dataset)]
                    point_scaler = expb.fit_point_scaler(fit)
                    fit_pairs = curve_matches(fit, point_scaler)
                    test_pairs = curve_matches(test, point_scaler)
                    for quantile in CALIPER_GRID:
                        caliper = float(fit_pairs.point_distance.quantile(quantile))
                        selected, accepted = expb.accepted_rows(test, test_pairs, caliper)
                        max_smd, mean_rms = expb.point_balance(selected, point_scaler)
                        sensitivity_rows.append({
                            "model_family": model, "role": role, "seed": target_seed, "dataset": dataset,
                            "caliper_quantile": quantile, "caliper": caliper,
                            "candidate_pairs": len(test_pairs), "accepted_pairs": len(accepted),
                            "matching_coverage": len(accepted) / max(len(test_pairs), 1),
                            "max_abs_point_smd": max_smd, "point_mean_difference_rms": mean_rms,
                        })
                    caliper = float(fit_pairs.point_distance.quantile(config.caliper_quantile))
                    fit_selected, fit_accepted = expb.accepted_rows(fit, fit_pairs, caliper)
                    test_selected, test_accepted = expb.accepted_rows(test, test_pairs, caliper)
                    if fit_selected.label.nunique() != 2 or test_selected.label.nunique() != 2:
                        continue
                    max_smd, mean_rms = expb.point_balance(test_selected, point_scaler)
                    probability = fit_point_classifier(fit_selected, test_selected)
                    coverage = len(test_accepted) / max(len(test_pairs), 1)
                    diagnostic_rows.append({
                        "model_family": model, "role": role, "seed": target_seed, "dataset": dataset,
                        "candidate_pairs": len(test_pairs), "accepted_pairs": len(test_accepted),
                        "matching_coverage": coverage, "caliper": caliper,
                        "max_abs_point_smd": max_smd, "point_mean_difference_rms": mean_rms,
                        "median_point_distance": float(test_accepted.point_distance.median()),
                    })
                    for item in test_accepted.itertuples():
                        positive_row = test.loc[item.positive_index]
                        negative_row = test.loc[item.negative_index]
                        match = {
                            "model_family": model, "role": role, "seed": target_seed, "dataset": dataset,
                            "sample_id": item.sample_id, "pair_slot": item.pair_slot,
                            "acquisition_family": item.positive_family,
                            "state_family": item.negative_family,
                            "acquisition_dose_factor": item.positive_dose_factor,
                            "state_dose_factor": item.negative_dose_factor,
                            "point_distance": item.point_distance, "caliper": caliper,
                            "acquisition_input_delta_rms": float(positive_row.input_delta_rms),
                            "state_input_delta_rms": float(negative_row.input_delta_rms),
                        }
                        for feature, feature_scale in zip(expb.POINT_FEATURES, point_scaler.scale_):
                            raw_difference = float(positive_row[feature] - negative_row[feature])
                            match[f"{feature}_difference"] = raw_difference
                            match[f"{feature}_z_difference"] = raw_difference / max(float(feature_scale), EPS)
                        match_rows.append(match)
                    for (_, item), value in zip(test_selected.iterrows(), probability):
                        prediction_rows.append({
                            "model_family": model, "role": role, "seed": target_seed, "dataset": dataset,
                            "sample_id": item.sample_id, "conditional_pair_id": item.conditional_pair_id,
                            "family": item.family, "dose_factor": item.dose_factor,
                            "truth": int(item.label), "probability_acquisition": float(value),
                        })
    return tuple(map(pd.DataFrame, (prediction_rows, diagnostic_rows, match_rows, sensitivity_rows)))


def performance_tables(predictions: pd.DataFrame, diagnostics: pd.DataFrame):
    unit_rows = []
    for key, part in predictions.groupby(["model_family", "role", "seed", "dataset"], sort=False):
        pair = part.pivot(index="conditional_pair_id", columns="truth", values="probability_acquisition")
        margin = pair[1] - pair[0]
        predicted = (part.probability_acquisition >= 0.5).astype(int)
        d = diagnostics[
            (diagnostics.model_family == key[0]) & (diagnostics.role == key[1])
            & (diagnostics.seed == key[2]) & (diagnostics.dataset == key[3])
        ].iloc[0]
        unit_rows.append(dict(zip(("model_family", "role", "seed", "dataset"), key)) | {
            "rows": len(part), "pairs": len(pair),
            "balanced_accuracy": float(balanced_accuracy_score(part.truth, predicted)),
            "auc": float(roc_auc_score(part.truth, part.probability_acquisition)),
            "pairwise_accuracy": float(np.mean(margin > 0) + 0.5 * np.mean(margin == 0)),
            "mean_pair_margin": float(margin.mean()),
            "matching_coverage": float(d.matching_coverage),
            "max_abs_point_smd": float(d.max_abs_point_smd),
        })
    unit = pd.DataFrame(unit_rows)
    pooled_rows = []
    for (model, role), part in predictions.groupby(["model_family", "role"], sort=False):
        pair = part.pivot(index=["seed", "dataset", "conditional_pair_id"], columns="truth", values="probability_acquisition")
        margin = pair[1] - pair[0]
        predicted = (part.probability_acquisition >= 0.5).astype(int)
        d = diagnostics[(diagnostics.model_family == model) & (diagnostics.role == role)]
        pooled_rows.append({
            "model_family": model, "role": role, "rows": len(part), "pairs": len(pair),
            "balanced_accuracy": float(balanced_accuracy_score(part.truth, predicted)),
            "auc": float(roc_auc_score(part.truth, part.probability_acquisition)),
            "pairwise_accuracy": float(np.mean(margin > 0) + 0.5 * np.mean(margin == 0)),
            "mean_pair_margin": float(margin.mean()),
            "mean_matching_coverage": float(d.matching_coverage.mean()),
            "median_max_abs_point_smd": float(d.max_abs_point_smd.median()),
        })
    return unit, pd.DataFrame(pooled_rows)


def sensitivity_summary(sensitivity: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, part in sensitivity.groupby(["model_family", "role", "caliper_quantile"], sort=False):
        finite = part.max_abs_point_smd.replace([np.inf, -np.inf], np.nan)
        rows.append(dict(zip(("model_family", "role", "caliper_quantile"), key)) | {
            "folds": len(part), "mean_matching_coverage": float(part.matching_coverage.mean()),
            "median_accepted_pairs": float(part.accepted_pairs.median()),
            "median_max_abs_point_smd": float(finite.median()),
            "median_point_mean_difference_rms": float(part.point_mean_difference_rms.median()),
        })
    return pd.DataFrame(rows)


def feature_pair_summary(matches: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, role), part in matches.groupby(["model_family", "role"], sort=False):
        for feature in expb.POINT_FEATURES:
            values = part[f"{feature}_z_difference"].to_numpy(float)
            rows.append({
                "model_family": model, "role": role, "feature": feature,
                "pairs": len(values), "median_z_difference": float(np.median(values)),
                "median_abs_z_difference": float(np.median(np.abs(values))),
                "same_positive_sign_fraction": float(np.mean(values > 0)),
            })
    return pd.DataFrame(rows)


def family_contrast_audit(curves: pd.DataFrame, config: Config):
    prediction_rows, unit_rows = [], []
    state_families = tuple(family for family in FAMILIES if family not in ACQUISITION)
    for acquisition_family in ACQUISITION:
        for state_family in state_families:
            contrast = f"{acquisition_family}_vs_{state_family}"
            contrast_frame = curves[curves.family.isin((acquisition_family, state_family))].copy()
            contrast_frame["label"] = (contrast_frame.family == acquisition_family).astype(int)
            for model in MODELS:
                current = contrast_frame[contrast_frame.model_family == model]
                for target_seed in SEEDS:
                    for role in ("development", "external_test"):
                        for dataset in current[current.role == role].dataset.unique():
                            fit = current[(current.role == "development") & (current.seed != target_seed)]
                            if role == "development":
                                fit = fit[fit.dataset != dataset]
                            test = current[(current.role == role) & (current.seed == target_seed) & (current.dataset == dataset)]
                            point_scaler = expb.fit_point_scaler(fit)
                            fit_pairs = curve_matches(fit, point_scaler)
                            test_pairs = curve_matches(test, point_scaler)
                            caliper = float(fit_pairs.point_distance.quantile(config.caliper_quantile))
                            fit_selected, _ = expb.accepted_rows(fit, fit_pairs, caliper)
                            test_selected, accepted = expb.accepted_rows(test, test_pairs, caliper)
                            if fit_selected.label.nunique() != 2 or test_selected.label.nunique() != 2:
                                continue
                            max_smd, _ = expb.point_balance(test_selected, point_scaler)
                            probability = fit_point_classifier(fit_selected, test_selected)
                            pair_frame = pd.DataFrame({
                                "pair": test_selected.conditional_pair_id.to_numpy(),
                                "truth": test_selected.label.to_numpy(int),
                                "probability": probability,
                            }).pivot(index="pair", columns="truth", values="probability")
                            margin = pair_frame[1] - pair_frame[0]
                            predicted = probability >= 0.5
                            unit_rows.append({
                                "contrast": contrast, "acquisition_family": acquisition_family,
                                "state_family": state_family, "model_family": model, "role": role,
                                "seed": target_seed, "dataset": dataset,
                                "candidate_pairs": len(test_pairs), "accepted_pairs": len(accepted),
                                "matching_coverage": len(accepted) / max(len(test_pairs), 1),
                                "balanced_accuracy": float(balanced_accuracy_score(test_selected.label, predicted)),
                                "pairwise_accuracy": float(np.mean(margin > 0) + .5 * np.mean(margin == 0)),
                                "mean_pair_margin": float(margin.mean()),
                                "max_abs_point_smd": max_smd,
                                "median_point_distance": float(accepted.point_distance.median()),
                            })
                            for (_, item), value in zip(test_selected.iterrows(), probability):
                                prediction_rows.append({
                                    "contrast": contrast, "model_family": model, "role": role,
                                    "seed": target_seed, "dataset": dataset,
                                    "conditional_pair_id": item.conditional_pair_id,
                                    "truth": int(item.label), "probability_acquisition": float(value),
                                })
    predictions = pd.DataFrame(prediction_rows)
    unit = pd.DataFrame(unit_rows)
    pooled_rows = []
    for key, part in predictions.groupby(["contrast", "model_family", "role"], sort=False):
        pair = part.pivot(index=["seed", "dataset", "conditional_pair_id"], columns="truth", values="probability_acquisition")
        margin = pair[1] - pair[0]
        predicted = part.probability_acquisition >= .5
        u = unit[(unit.contrast == key[0]) & (unit.model_family == key[1]) & (unit.role == key[2])]
        domains = u.groupby("dataset").agg(
            coverage=("matching_coverage", "mean"), bacc=("balanced_accuracy", "mean"),
            pairwise=("pairwise_accuracy", "mean"), smd=("max_abs_point_smd", "median"),
        )
        pooled_rows.append(dict(zip(("contrast", "model_family", "role"), key)) | {
            "rows": len(part), "pairs": len(pair),
            "mean_matching_coverage": float(u.matching_coverage.mean()),
            "balanced_accuracy": float(balanced_accuracy_score(part.truth, predicted)),
            "pairwise_accuracy": float(np.mean(margin > 0) + .5 * np.mean(margin == 0)),
            "median_max_abs_point_smd": float(u.max_abs_point_smd.median()),
            "median_point_distance": float(u.median_point_distance.median()),
            "domains_coverage_ge_0.5": int((domains.coverage >= .5).sum()),
            "domains_bacc_le_0.6": int((domains.bacc <= .6).sum()),
            "domains_pairwise_le_0.6": int((domains.pairwise <= .6).sum()),
            "domains_smd_le_0.25": int((domains.smd <= .25).sum()),
        })
    return predictions, unit, pd.DataFrame(pooled_rows)


def gate(pooled: pd.DataFrame, unit: pd.DataFrame, sensitivity: pd.DataFrame) -> dict:
    evidence = {}
    for model in MODELS:
        row = pooled[(pooled.model_family == model) & (pooled.role == "external_test")].iloc[0]
        domains = unit[(unit.model_family == model) & (unit.role == "external_test")].groupby("dataset").agg(
            coverage=("matching_coverage", "mean"), bacc=("balanced_accuracy", "mean"),
            pairwise=("pairwise_accuracy", "mean"), smd=("max_abs_point_smd", "median"),
        )
        eligible = sensitivity[
            (sensitivity.model_family == model) & (sensitivity.role == "external_test")
            & (sensitivity.mean_matching_coverage >= 0.50)
        ]
        best_smd = float(eligible.median_max_abs_point_smd.min()) if len(eligible) else math.inf
        evidence[model] = {
            "mean_matching_coverage": float(row.mean_matching_coverage),
            "point_balanced_accuracy": float(row.balanced_accuracy),
            "point_pairwise_accuracy": float(row.pairwise_accuracy),
            "median_max_abs_point_smd": float(row.median_max_abs_point_smd),
            "best_smd_at_grid_coverage_ge_0.5": best_smd,
            "domains_coverage_ge_0.5": int((domains.coverage >= 0.50).sum()),
            "domains_point_bacc_le_0.6": int((domains.bacc <= 0.60).sum()),
            "domains_point_pairwise_le_0.6": int((domains.pairwise <= 0.60).sum()),
            "domains_smd_le_0.25": int((domains.smd <= 0.25).sum()),
        }
    passed = all(
        value["mean_matching_coverage"] >= 0.50
        and value["point_balanced_accuracy"] <= 0.60
        and value["point_pairwise_accuracy"] <= 0.60
        and value["best_smd_at_grid_coverage_ge_0.5"] <= 0.25
        and value["domains_coverage_ge_0.5"] >= 5
        and value["domains_point_bacc_le_0.6"] >= 5
        and value["domains_point_pairwise_le_0.6"] >= 5
        and value["domains_smd_le_0.25"] >= 5
        for value in evidence.values()
    )
    return {"common_support_gate": bool(passed), "evidence": evidence}


def plot_results(pooled: pd.DataFrame, sensitivity: pd.DataFrame):
    external = pooled[pooled.role == "external_test"].set_index("model_family")
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    labels = ["coverage", "point BAcc", "point paired acc."]
    x = np.arange(len(labels)); width = 0.36
    for offset, model in enumerate(MODELS):
        row = external.loc[model]
        values = [row.mean_matching_coverage, row.balanced_accuracy, row.pairwise_accuracy]
        axes[0].bar(x + (offset - .5) * width, values, width, label=model)
    axes[0].axhline(.6, color="black", linestyle="--", linewidth=1)
    axes[0].set_xticks(x, labels, rotation=20, ha="right"); axes[0].set_ylim(0, 1.02)
    axes[0].set_title("A  External common-support gate", loc="left", fontweight="bold")
    axes[0].legend(frameon=False)
    for model in MODELS:
        part = sensitivity[(sensitivity.model_family == model) & (sensitivity.role == "external_test")]
        axes[1].plot(part.mean_matching_coverage, part.median_max_abs_point_smd, marker="o", label=model)
        for row in part.itertuples():
            axes[1].annotate(f"q={row.caliper_quantile:g}", (row.mean_matching_coverage, row.median_max_abs_point_smd), fontsize=7)
    axes[1].axhline(.25, color="black", linestyle="--", linewidth=1)
    axes[1].axvline(.5, color="black", linestyle=":", linewidth=1)
    axes[1].set_xlabel("Mean matching coverage"); axes[1].set_ylabel("Median max |point SMD|")
    axes[1].set_title("B  Dose-curve overlap frontier", loc="left", fontweight="bold")
    axes[1].legend(frameon=False)
    figure.suptitle("Exp34C dose-response common-support feasibility", fontweight="bold")
    figure.tight_layout(); figure.savefig(OUTPUT / "exp34c_common_support.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def write_report(result: dict, pooled: pd.DataFrame, sensitivity: pd.DataFrame, matches: pd.DataFrame, feature_summary: pd.DataFrame, contrast_pooled: pd.DataFrame):
    lines = [
        "# Exp34C dose-response common-support feasibility audit", "",
        "Non-zero signed doses are evaluated on frozen Exp34A anchors. This stage tests whether acquisition and matched-state response curves overlap in residual-point space; it does not test residual-distribution increment.", "",
        "## External common support", "",
    ]
    for model in MODELS:
        row = pooled[(pooled.model_family == model) & (pooled.role == "external_test")].iloc[0]
        value = result["evidence"][model]
        lines.append(
            f"- {model}: coverage {row.mean_matching_coverage:.3f}; point BAcc {row.balanced_accuracy:.3f}; "
            f"point paired accuracy {row.pairwise_accuracy:.3f}; median max |SMD| {row.median_max_abs_point_smd:.3f}; "
            f"best grid SMD at coverage >=.50 {value['best_smd_at_grid_coverage_ge_0.5']:.3f}."
        )
    lines.extend(["", f"- Common-support gate: `{result['common_support_gate']}`.", "", "## Selected dose pairs", ""])
    summary = matches[matches.role == "external_test"].groupby(
        ["model_family", "acquisition_family", "state_family"], sort=False
    ).agg(
        pairs=("point_distance", "size"),
        median_acquisition_abs_dose=("acquisition_dose_factor", lambda x: float(np.median(np.abs(x)))),
        median_state_abs_dose=("state_dose_factor", lambda x: float(np.median(np.abs(x)))),
        median_point_distance=("point_distance", "median"),
    ).reset_index()
    for row in summary.itertuples():
        lines.append(
            f"- {row.model_family} {row.acquisition_family} vs {row.state_family}: n={row.pairs}, "
            f"median |dose| {row.median_acquisition_abs_dose:.2f}/{row.median_state_abs_dose:.2f}, "
            f"distance {row.median_point_distance:.3f}."
        )
    lines.extend(["", "## Persistent point-coordinate separation", ""])
    for model in MODELS:
        top = feature_summary[
            (feature_summary.model_family == model) & (feature_summary.role == "external_test")
        ].sort_values("median_abs_z_difference", ascending=False).head(3)
        description = "; ".join(
            f"{row.feature} median |z-diff|={row.median_abs_z_difference:.3f}, signed={row.median_z_difference:+.3f}"
            for row in top.itertuples()
        )
        lines.append(f"- {model}: {description}.")
        normal_row = feature_summary[
            (feature_summary.model_family == model) & (feature_summary.role == "external_test")
            & (feature_summary.feature == "residual_change_normal_fraction")
        ].iloc[0]
        lines.append(
            f"- {model}: acquisition has higher residual-change normal fraction in "
            f"{normal_row.same_positive_sign_fraction:.1%} of accepted external pairs."
        )
    lines.extend(["", "## Family-specific localization", ""])
    external_contrasts = contrast_pooled[contrast_pooled.role == "external_test"]
    for model in MODELS:
        closest = external_contrasts[external_contrasts.model_family == model].sort_values(
            ["median_point_distance", "balanced_accuracy"]
        ).iloc[0]
        lines.append(
            f"- {model} closest contrast: {closest.contrast}; coverage {closest.mean_matching_coverage:.3f}, "
            f"point BAcc {closest.balanced_accuracy:.3f}, paired accuracy {closest.pairwise_accuracy:.3f}, "
            f"median max |SMD| {closest.median_max_abs_point_smd:.3f}, distance {closest.median_point_distance:.3f}."
        )
    lines.extend([
        "", "## Interpretation boundary", "",
        "Only if the common-support gate passes may a subsequent frozen analysis ask whether marginal/copula/low-mode features distinguish equal-point pairs. Failure means the current controlled response curves do not identify a distribution increment independently of residual-point geometry.",
    ])
    (OUTPUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config: Config = Config(), output: Path = OUTPUT):
    global OUTPUT
    OUTPUT = Path(output).resolve()
    OUTPUT.mkdir(parents=True, exist_ok=True); (OUTPUT / "seed_cache").mkdir(exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Exp34C formal run requires CUDA")
    upstream_status = json.loads((UPSTREAM / "status.json").read_text(encoding="utf-8"))
    for name in ("anchor_registry.csv", "paired_sample_scores.csv.gz"):
        if sha256(UPSTREAM / name) != upstream_status["artifact_hashes"][name]:
            raise RuntimeError(f"Modified Exp34A input: {name}")
    source_validation, targets = stage2.load_exp31_registries()
    parent = SimpleNamespace(source_validation=source_validation, targets=targets)
    spectra, registry = stage2.build_sample_registry(parent, 6)
    frozen_registry = pd.read_csv(UPSTREAM / "anchor_registry.csv")
    pd.testing.assert_frame_equal(registry.reset_index(drop=True), frozen_registry.reset_index(drop=True))
    runtime = expa.FrozenRuntime(torch.device("cuda:0"), expa.Config(
        encoder_batch_size=config.encoder_batch_size, decoder_batch_size=config.decoder_batch_size,
        jacobian_step=config.jacobian_step, svd_relative_cutoff=config.svd_relative_cutoff,
        use_amp=config.use_amp, amp_dtype=config.amp_dtype,
    ))
    curves = []
    for model in MODELS:
        for seed in SEEDS:
            print(f"[Exp34C] starting {model} seed {seed}", flush=True)
            curves.append(generate_seed(model, seed, runtime, spectra, registry, OUTPUT, config))
    curves = pd.concat(curves, ignore_index=True)
    predictions, diagnostics, matches, sensitivity = run_matching(curves, config)
    unit, pooled = performance_tables(predictions, diagnostics)
    sensitivity_agg = sensitivity_summary(sensitivity)
    feature_summary = feature_pair_summary(matches)
    contrast_predictions, contrast_unit, contrast_pooled = family_contrast_audit(curves, config)
    result = gate(pooled, unit, sensitivity_agg)
    dose_summary = matches.groupby(
        ["model_family", "role", "acquisition_family", "state_family"], sort=False
    ).agg(
        pairs=("point_distance", "size"),
        median_acquisition_abs_dose=("acquisition_dose_factor", lambda x: float(np.median(np.abs(x)))),
        median_state_abs_dose=("state_dose_factor", lambda x: float(np.median(np.abs(x)))),
        median_point_distance=("point_distance", "median"),
    ).reset_index()
    outputs = {
        "dose_response_curves.csv.gz": (curves, {"index": False, "compression": {"method": "gzip", "mtime": 0}}),
        "point_predictions.csv.gz": (predictions, {"index": False, "compression": {"method": "gzip", "mtime": 0}}),
        "matching_diagnostics.csv": (diagnostics, {"index": False}),
        "accepted_matches.csv": (matches, {"index": False}),
        "domain_seed_performance.csv": (unit, {"index": False}),
        "pooled_performance.csv": (pooled, {"index": False}),
        "caliper_sensitivity.csv": (sensitivity, {"index": False}),
        "caliper_sensitivity_summary.csv": (sensitivity_agg, {"index": False}),
        "dose_pair_summary.csv": (dose_summary, {"index": False}),
        "point_feature_pair_summary.csv": (feature_summary, {"index": False}),
        "family_contrast_predictions.csv.gz": (
            contrast_predictions, {"index": False, "compression": {"method": "gzip", "mtime": 0}}
        ),
        "family_contrast_domain_seed.csv": (contrast_unit, {"index": False}),
        "family_contrast_pooled.csv": (contrast_pooled, {"index": False}),
    }
    for name, (frame, options) in outputs.items():
        frame.to_csv(OUTPUT / name, lineterminator="\n", **options)
    plot_results(pooled, sensitivity_agg)
    write_report(result, pooled, sensitivity_agg, matches, feature_summary, contrast_pooled)
    manifest = {
        "schema": SCHEMA, "config": asdict(config), "models": MODELS, "seeds": SEEDS,
        "families": FAMILIES, "zero_dose_excluded": True,
        "matching_scope": "within model/seed/dataset/sample_id across signed dose curves",
        "development_fits_scaler_caliper_and_point_classifier": True,
        "external_labels_read": False, "network_training": False,
        "upstream_status_sha256": sha256(UPSTREAM / "status.json"),
        "upstream_anchor_registry_sha256": sha256(UPSTREAM / "anchor_registry.csv"),
        "code_sha256": sha256(Path(__file__).resolve()),
        "device": torch.cuda.get_device_name(0),
    }
    write_json(OUTPUT / "protocol_manifest.json", manifest)
    artifact_names = [*outputs, "exp34c_common_support.png", "report.md", "protocol_manifest.json"]
    status = {
        "schema": SCHEMA, "status": "complete", **result,
        "curve_rows": len(curves), "accepted_matches": len(matches),
        "external_labels_read": False, "network_training": False,
        "artifact_hashes": {name: sha256(OUTPUT / name) for name in artifact_names},
    }
    write_json(OUTPUT / "status.json", status)
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run(Config(), args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
