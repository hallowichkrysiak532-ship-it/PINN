"""Exp36A: construct validity of Jacobian/residual response auditing.

The experiment reuses the frozen Exp35A Peng-PRO and Peng-5B systems.  For the
same observed anchor and controlled input probe it replaces the encoder response
with known local controllers: frozen, truncated local least-squares, half
response, reverse response, and (for matched state probes) the generating target.

The purpose is not to improve a classifier.  It tests whether the previous
point/distribution mechanism scores distinguish model response quality or mostly
describe the probe relative to the decoder geometry.  No network is trained and
no trait or transmittance error label is read.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from sklearn.metrics import balanced_accuracy_score

import exp35a_cross_decoder_five_seed as exp35
import retrain_peng_pro_adapted_encoder as peng_training
from source_encoder_physical_fidelity_stage2 import (
    ACQUISITION_FAMILIES,
    CW_INDEX,
    DEVELOPMENT_DOMAINS,
    EXTERNAL_DOMAINS,
    STATE_JOINT_DOSE,
    STATE_SINGLE_DOSE,
    acquisition_targets,
    adaptive_state_target,
    build_sample_registry,
    load_exp31_registries,
    project_components,
    row_cosine,
)


ROOT = Path(__file__).resolve().parent
EXP35 = ROOT / "output_source_signed_residual_distribution/exp35a_cross_decoder_5seed_v1"
OUTPUT = ROOT / "output_source_signed_residual_distribution/exp36a_response_allocation_construct_validity_v2"
SCHEMA = "exp36a_response_allocation_construct_validity_v2"
MODEL_FAMILIES = exp35.MODEL_FAMILIES
SEEDS = exp35.SEEDS
STATE_FAMILIES = ("state_single_cw", "state_joint_matched")
FAMILIES = (*ACQUISITION_FAMILIES, *STATE_FAMILIES)
STANDARD_CONTROLLERS = ("actual", "frozen", "local_lsq", "half_lsq", "reverse_lsq")
ALL_CONTROLLERS = (*STANDARD_CONTROLLERS, "target_oracle")
EPS = 1e-12


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.write_text(json.dumps(dict(payload), ensure_ascii=False, indent=2), encoding="utf-8")


@dataclass(frozen=True)
class Config:
    seeds: tuple[int, ...] = SEEDS
    anchors_per_domain: int = 6
    encoder_batch_size: int = 32
    decoder_batch_size: int = 128
    jacobian_step: float = 0.01
    svd_relative_cutoff: float = 1e-4
    use_amp: bool = True
    amp_dtype: str = "float16"
    classifier_c: float = 1.0


def load_distribution_reference(model_family: str, seed: int):
    path = EXP35 / "seed_cache" / f"{model_family}_{seed}" / "distribution_models.npz"
    with np.load(path) as payload:
        scale = payload["wavelength_scale"].astype(np.float64)
        state_scale = payload["state_scale"].astype(np.float64)
        direction = payload["joint_direction"].astype(np.float64)
        models = {
            component: {
                "ecdf": payload[f"{component}_ecdf"].astype(np.float64),
                "correlation": payload[f"{component}_correlation"].astype(np.float64),
            }
            for component in exp35.COMPONENTS
        }
    return path, scale, state_scale, direction, models


def matched_state_candidates(runtime, decoder, baseline, state_scale, direction):
    state = baseline["state"]
    observed = baseline["observed"]
    base_decoded = baseline["reconstructed"]

    single_delta = np.zeros(8, dtype=np.float64)
    single_delta[CW_INDEX] = STATE_SINGLE_DOSE
    single_target = adaptive_state_target(state, single_delta)
    joint_target = adaptive_state_target(state, STATE_JOINT_DOSE * state_scale * direction)

    return {
        "state_single_cw": (
            np.clip(observed + runtime.decode(decoder, single_target) - base_decoded, 0.0, 1.0),
            single_target,
        ),
        "state_joint_matched": (
            np.clip(observed + runtime.decode(decoder, joint_target) - base_decoded, 0.0, 1.0),
            joint_target,
        ),
    }


def truncated_local_lsq(jacobian_w: np.ndarray, input_delta_w: np.ndarray, cutoff: float):
    """Return J^+ dx using the same relative-rank rule as the audit projection."""
    output = np.zeros((len(jacobian_w), jacobian_w.shape[2]), dtype=np.float64)
    ranks = np.zeros(len(jacobian_w), dtype=int)
    for index, (matrix, vector) in enumerate(zip(jacobian_w, input_delta_w)):
        left, singular, right = np.linalg.svd(matrix, full_matrices=False)
        rank = int(np.sum(singular > cutoff * max(float(singular[0]), EPS)))
        ranks[index] = rank
        if rank:
            output[index] = right[:rank].T @ ((left[:, :rank].T @ vector) / singular[:rank])
    return output, ranks


def _rms(value: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.asarray(value, dtype=np.float64) ** 2, axis=1))


def _norm_ratio(value: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.linalg.norm(value, axis=1) / np.maximum(denominator, EPS)


def controller_states(baseline_state, actual_state, local_delta, target_state):
    states = {
        "actual": np.asarray(actual_state, dtype=np.float64),
        "frozen": np.asarray(baseline_state, dtype=np.float64),
        "local_lsq": np.asarray(baseline_state, dtype=np.float64) + local_delta,
        "half_lsq": np.asarray(baseline_state, dtype=np.float64) + 0.5 * local_delta,
        "reverse_lsq": np.asarray(baseline_state, dtype=np.float64) - local_delta,
    }
    if target_state is not None:
        states["target_oracle"] = np.asarray(target_state, dtype=np.float64)
    return {name: np.clip(value, 0.0, 1.0).astype(np.float32) for name, value in states.items()}


def run_model_seed(model_family, seed, runtime, anchor_spectra, anchor_registry, output):
    cache = output / "seed_cache" / f"{model_family}_{seed}"
    cache.mkdir(parents=True, exist_ok=True)
    rows_path = cache / "controller_rows.csv.gz"
    checkpoint_path = cache / "checkpoint.json"
    complete_path = cache / "complete.json"
    if complete_path.is_file():
        record = json.loads(complete_path.read_text(encoding="utf-8"))
        if (
            rows_path.is_file()
            and checkpoint_path.is_file()
            and sha256(rows_path) == record["files"][rows_path.name]
            and sha256(checkpoint_path) == record["files"][checkpoint_path.name]
        ):
            return pd.read_csv(rows_path), json.loads(checkpoint_path.read_text(encoding="utf-8"))
        raise RuntimeError(f"Modified or incomplete Exp36A cache: {cache}")

    started = time.time()
    encoder, decoder, checkpoint = exp35.load_model(model_family, int(seed), runtime.device)
    reference_path, wavelength_scale, state_scale, direction, distribution_models = (
        load_distribution_reference(model_family, int(seed))
    )
    baseline = runtime.base(encoder, decoder, anchor_spectra)
    baseline_components = exp35.decompose(runtime, decoder, baseline, wavelength_scale)
    baseline_point = exp35.point_scores(baseline_components)
    baseline_distribution = exp35.score_distribution(baseline_components, distribution_models)
    jacobian0_w = baseline_components["jacobian_w"]

    candidates = acquisition_targets(baseline["observed"], int(seed))
    candidates.update(matched_state_candidates(
        runtime, decoder, baseline, state_scale, direction
    ))

    rows = []
    for family in FAMILIES:
        candidate, target_state = candidates[family]
        candidate = np.asarray(candidate, dtype=np.float32)
        actual_state = np.clip(
            runtime.encode(encoder, peng_training.spectrum_tensor(candidate)), 0.0, 1.0
        ).astype(np.float32)
        input_delta = candidate - baseline["observed"]
        input_delta_w = input_delta[:, :2000] / wavelength_scale
        input_norm = np.linalg.norm(input_delta, axis=1)
        input_norm_w = np.linalg.norm(input_delta_w, axis=1)
        input_tangent_w, input_normal_w, input_rank = project_components(
            jacobian0_w, input_delta_w, cutoff=runtime.config.svd_relative_cutoff
        )
        local_delta, lsq_rank = truncated_local_lsq(
            jacobian0_w, input_delta_w, runtime.config.svd_relative_cutoff
        )
        if not np.array_equal(input_rank, lsq_rank):
            raise RuntimeError("Projection and local-LSQ rank rules differ")

        states = controller_states(baseline["state"], actual_state, local_delta, target_state)
        names = list(states)
        stacked_states = np.concatenate([states[name] for name in names], axis=0)
        stacked_reconstructed = runtime.decode(decoder, stacked_states)
        stacked_jacobian = runtime.jacobian(decoder, stacked_states)[:, :2000]
        reconstructed_parts = np.split(stacked_reconstructed, len(names))
        jacobian_parts = np.split(stacked_jacobian, len(names))

        for controller, state1, reconstructed1, jacobian1 in zip(
            names, (states[name] for name in names), reconstructed_parts, jacobian_parts
        ):
            residual1 = candidate - reconstructed1
            residual1_w = residual1[:, :2000] / wavelength_scale
            jacobian1_w = jacobian1 / wavelength_scale[None, :, None]
            endpoint_tangent_w, endpoint_normal_w, endpoint_rank = project_components(
                jacobian1_w, residual1_w, cutoff=runtime.config.svd_relative_cutoff
            )
            changed_components = {
                "residual": residual1_w,
                "tangent": endpoint_tangent_w,
                "normal": endpoint_normal_w,
            }
            changed_point = exp35.point_scores(changed_components)
            changed_distribution = exp35.score_distribution(
                changed_components, distribution_models
            )

            delta_f = reconstructed1 - baseline["reconstructed"]
            delta_f_w = delta_f[:, :2000] / wavelength_scale
            residual_delta = residual1 - baseline["residual"]
            residual_delta_w = residual_delta[:, :2000] / wavelength_scale
            fixed_residual_tangent_w, fixed_residual_normal_w, _ = project_components(
                jacobian0_w, residual_delta_w, cutoff=runtime.config.svd_relative_cutoff
            )
            _, endpoint_residual_delta_normal_w, _ = project_components(
                jacobian1_w, residual_delta_w, cutoff=runtime.config.svd_relative_cutoff
            )
            delta_f_tangent_w, delta_f_normal_w, _ = project_components(
                jacobian0_w, delta_f_w, cutoff=runtime.config.svd_relative_cutoff
            )

            state_delta = state1.astype(np.float64) - baseline["state"].astype(np.float64)
            state_delta_z = state_delta / state_scale
            linear_delta_f_w = np.einsum("nij,nj->ni", jacobian0_w, state_delta)
            response_gain = np.sum(input_delta * delta_f, axis=1) / np.maximum(input_norm**2, EPS)
            response_gain_w = np.sum(input_delta_w * delta_f_w, axis=1) / np.maximum(input_norm_w**2, EPS)
            response_orthogonal = delta_f - response_gain[:, None] * input_delta
            response_orthogonal_w = delta_f_w - response_gain_w[:, None] * input_delta_w

            identity_error = _norm_ratio(
                input_delta_w - delta_f_w - residual_delta_w, input_norm_w
            )
            normal_balance_error = _norm_ratio(
                input_normal_w - delta_f_normal_w - fixed_residual_normal_w,
                input_norm_w,
            )
            curvature_ratio = _norm_ratio(delta_f_w - linear_delta_f_w, input_norm_w)

            if target_state is None:
                target_cosine = np.full(len(candidate), np.nan)
                target_gain = np.full(len(candidate), np.nan)
                target_relative_error = np.full(len(candidate), np.nan)
                target_shift_z = np.full(len(candidate), np.nan)
            else:
                target_delta_z = (
                    np.asarray(target_state, dtype=np.float64)
                    - baseline["state"].astype(np.float64)
                ) / state_scale
                target_norm2 = np.sum(target_delta_z**2, axis=1)
                target_cosine = row_cosine(state_delta_z, target_delta_z)
                target_gain = np.sum(state_delta_z * target_delta_z, axis=1) / np.maximum(target_norm2, EPS)
                target_relative_error = _norm_ratio(
                    state_delta_z - target_delta_z, np.sqrt(target_norm2)
                )
                target_shift_z = np.sqrt(target_norm2)

            for index, item in anchor_registry.iterrows():
                mechanism = "acquisition" if family in ACQUISITION_FAMILIES else "matched_state"
                row = {
                    "model_family": model_family,
                    "seed": int(seed),
                    **item.to_dict(),
                    "family": family,
                    "mechanism": mechanism,
                    "controller": controller,
                    "input_rank": int(input_rank[index]),
                    "endpoint_rank": int(endpoint_rank[index]),
                    "controller_clipped_fraction": float(np.mean(
                        (state1[index] <= 0.0) | (state1[index] >= 1.0)
                    )),
                    "input_delta_rms": float(_rms(input_delta)[index]),
                    "decoder_delta_rms": float(_rms(delta_f)[index]),
                    "residual_delta_rms": float(_rms(residual_delta)[index]),
                    "decoder_response_cosine": float(row_cosine(input_delta, delta_f)[index]),
                    "decoder_response_gain": float(response_gain[index]),
                    "decoder_response_direction_error": float(
                        np.linalg.norm(response_orthogonal[index]) / max(input_norm[index], EPS)
                    ),
                    "decoder_response_cosine_w": float(row_cosine(input_delta_w, delta_f_w)[index]),
                    "decoder_response_gain_w": float(response_gain_w[index]),
                    "decoder_response_direction_error_w": float(
                        np.linalg.norm(response_orthogonal_w[index]) / max(input_norm_w[index], EPS)
                    ),
                    "encoded_state_shift_z": float(np.linalg.norm(state_delta_z[index])),
                    "target_state_cosine": float(target_cosine[index]),
                    "target_state_gain": float(target_gain[index]),
                    "target_state_relative_error": float(target_relative_error[index]),
                    "target_state_shift_z": float(target_shift_z[index]),
                    "input_tangent_ratio_fixed": float(
                        np.linalg.norm(input_tangent_w[index]) / max(input_norm_w[index], EPS)
                    ),
                    "input_normal_ratio_fixed": float(
                        np.linalg.norm(input_normal_w[index]) / max(input_norm_w[index], EPS)
                    ),
                    "residual_tangent_ratio_fixed": float(
                        np.linalg.norm(fixed_residual_tangent_w[index]) / max(input_norm_w[index], EPS)
                    ),
                    "residual_normal_ratio_fixed": float(
                        np.linalg.norm(fixed_residual_normal_w[index]) / max(input_norm_w[index], EPS)
                    ),
                    "decoder_tangent_ratio_fixed": float(
                        np.linalg.norm(delta_f_tangent_w[index]) / max(input_norm_w[index], EPS)
                    ),
                    "decoder_normal_ratio_fixed": float(
                        np.linalg.norm(delta_f_normal_w[index]) / max(input_norm_w[index], EPS)
                    ),
                    "allocation_identity_relative_error": float(identity_error[index]),
                    "normal_balance_relative_error": float(normal_balance_error[index]),
                    "finite_response_curvature_ratio": float(curvature_ratio[index]),
                    "delta_log_total_rms": float(
                        np.log(changed_point["total_rms"][index] + EPS)
                        - np.log(baseline_point["total_rms"][index] + EPS)
                    ),
                    "delta_log_tangent_rms": float(
                        np.log(changed_point["tangent_rms"][index] + EPS)
                        - np.log(baseline_point["tangent_rms"][index] + EPS)
                    ),
                    "delta_log_normal_rms": float(
                        np.log(changed_point["normal_rms"][index] + EPS)
                        - np.log(baseline_point["normal_rms"][index] + EPS)
                    ),
                    "delta_normal_fraction": float(
                        changed_point["normal_fraction"][index]
                        - baseline_point["normal_fraction"][index]
                    ),
                    # Keep the historical Exp35A fields in their exact original
                    # definitions so the actual-response arm is replayable.
                    "residual_change_ratio": float(
                        np.linalg.norm(residual_delta[index]) / max(input_norm[index], EPS)
                    ),
                    "residual_change_ratio_w": float(
                        np.linalg.norm(residual_delta_w[index]) / max(input_norm_w[index], EPS)
                    ),
                    "residual_change_normal_fraction": float(
                        np.sum(endpoint_residual_delta_normal_w[index] ** 2)
                        / max(float(np.sum(residual_delta_w[index] ** 2)), EPS)
                    ),
                }
                for component in exp35.COMPONENTS:
                    for score_name in ("marginal", "copula", "low_mode"):
                        row[f"{component}_{score_name}_delta"] = float(
                            changed_distribution[component][score_name][index]
                            - baseline_distribution[component][score_name][index]
                        )
                rows.append(row)

    frame = pd.DataFrame(rows)
    frame.to_csv(rows_path, index=False, compression="gzip")
    checkpoint.update({
        "reference_distribution": str(reference_path.resolve()),
        "reference_distribution_sha256": sha256(reference_path),
        "rows": len(frame),
        "controllers": list(ALL_CONTROLLERS),
        "families": list(FAMILIES),
        "elapsed_seconds": time.time() - started,
    })
    write_json(checkpoint_path, checkpoint)
    files = {rows_path.name: sha256(rows_path), checkpoint_path.name: sha256(checkpoint_path)}
    write_json(complete_path, {"schema": SCHEMA, "files": files})
    del encoder, decoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return frame, checkpoint


def validate_actual_replay(rows: pd.DataFrame):
    old = pd.read_csv(EXP35 / "paired_sample_scores.csv.gz")
    old = old[old.family.isin(FAMILIES)].copy()
    actual = rows[rows.controller == "actual"].copy()
    keys = ["model_family", "seed", "dataset", "sample_id", "family"]
    common = [
        *exp35.POINT_FEATURES,
        *exp35.DISTRIBUTION_FEATURES,
        "decoder_response_cosine",
        "decoder_response_gain",
        "encoded_state_shift_z",
        "target_state_cosine",
        "target_state_gain",
        "target_state_relative_error",
    ]
    merged = actual[keys + common].merge(
        old[keys + common], on=keys, suffixes=("_new", "_old"), validate="one_to_one"
    )
    records = []
    for column in common:
        left = merged[f"{column}_new"].to_numpy(float)
        right = merged[f"{column}_old"].to_numpy(float)
        finite = np.isfinite(left) & np.isfinite(right)
        records.append({
            "metric": column,
            "metric_group": "distribution" if any(
                token in column for token in ("marginal", "copula", "low_mode")
            ) else "core",
            "rows_compared": int(finite.sum()),
            "max_abs_difference": float(np.max(np.abs(left[finite] - right[finite]))) if finite.any() else math.nan,
        })
    return pd.DataFrame(records)


def mechanism_classification(rows: pd.DataFrame):
    frame = rows[
        rows.controller.isin(STANDARD_CONTROLLERS)
        & rows.mechanism.isin(("acquisition", "matched_state"))
    ].copy()
    frame["label"] = (frame.mechanism == "acquisition").astype(int)
    predictions = []
    for model_family in MODEL_FAMILIES:
        model_rows = frame[frame.model_family == model_family]
        actual_development = model_rows[
            (model_rows.controller == "actual") & (model_rows.role == "development")
        ]
        for representation in ("point", "distribution", "combined"):
            for seed in SEEDS:
                fit = actual_development[actual_development.seed != seed]
                for controller in STANDARD_CONTROLLERS:
                    test = model_rows[
                        (model_rows.seed == seed)
                        & (model_rows.role == "external_test")
                        & (model_rows.controller == controller)
                    ]
                    prediction, probability = exp35._fit_predict(
                        fit, test, representation, "label"
                    )
                    for (_, item), pred, prob in zip(
                        test.iterrows(), prediction, probability
                    ):
                        predictions.append({
                            "model_family": model_family,
                            "representation": representation,
                            "seed": int(seed),
                            "controller": controller,
                            "dataset": item.dataset,
                            "sample_id": item.sample_id,
                            "family": item.family,
                            "truth": int(item.label),
                            "prediction": int(pred),
                            "probability_acquisition": float(prob),
                        })
    predictions = pd.DataFrame(predictions)
    performance = []
    for (model, representation, controller), part in predictions.groupby(
        ["model_family", "representation", "controller"], sort=False
    ):
        performance.append({
            "model_family": model,
            "representation": representation,
            "controller": controller,
            "seed": "pooled",
            "rows": len(part),
            "balanced_accuracy": float(
                balanced_accuracy_score(part.truth, part.prediction)
            ),
        })
        for seed, seed_part in part.groupby("seed"):
            performance.append({
                "model_family": model,
                "representation": representation,
                "controller": controller,
                "seed": str(seed),
                "rows": len(seed_part),
                "balanced_accuracy": float(
                    balanced_accuracy_score(seed_part.truth, seed_part.prediction)
                ),
            })
    return predictions, pd.DataFrame(performance)


def behavior_summary(rows: pd.DataFrame):
    metrics = [
        "decoder_response_cosine",
        "decoder_response_gain",
        "decoder_response_direction_error",
        "encoded_state_shift_z",
        "target_state_cosine",
        "target_state_gain",
        "target_state_relative_error",
        "input_normal_ratio_fixed",
        "residual_tangent_ratio_fixed",
        "residual_normal_ratio_fixed",
        "decoder_normal_ratio_fixed",
        "finite_response_curvature_ratio",
        "allocation_identity_relative_error",
        "normal_balance_relative_error",
    ]
    output = []
    for keys, part in rows.groupby(
        ["model_family", "role", "mechanism", "family", "controller"], sort=False
    ):
        row = dict(zip(
            ["model_family", "role", "mechanism", "family", "controller"], keys
        ))
        row["rows"] = len(part)
        for metric in metrics:
            values = part[metric].to_numpy(float)
            values = values[np.isfinite(values)]
            row[f"median_{metric}"] = float(np.median(values)) if len(values) else math.nan
        output.append(row)
    return pd.DataFrame(output)


def evidence_summary(rows, performance, replay):
    external = rows[rows.role == "external_test"]
    state = external[external.mechanism == "matched_state"]
    acquisition = external[external.mechanism == "acquisition"]
    point = performance[
        (performance.representation == "point") & (performance.seed == "pooled")
    ]
    evidence = {}
    for model in MODEL_FAMILIES:
        state_model = state[state.model_family == model]
        acquisition_model = acquisition[acquisition.model_family == model]
        point_model = point[point.model_family == model].set_index("controller")
        evidence[model] = {
            "point_bacc_by_controller": {
                name: float(point_model.loc[name, "balanced_accuracy"])
                for name in STANDARD_CONTROLLERS
            },
            "state_target_relative_error": {
                name: float(np.nanmedian(
                    state_model[state_model.controller == name].target_state_relative_error
                ))
                for name in (*STANDARD_CONTROLLERS, "target_oracle")
            },
            "acquisition_state_shift_z": {
                name: float(np.nanmedian(
                    acquisition_model[acquisition_model.controller == name].encoded_state_shift_z
                ))
                for name in STANDARD_CONTROLLERS
            },
            "state_residual_normal_ratio_fixed": {
                name: float(np.nanmedian(
                    state_model[state_model.controller == name].residual_normal_ratio_fixed
                ))
                for name in (*STANDARD_CONTROLLERS, "target_oracle")
            },
            "acquisition_residual_normal_ratio_fixed": {
                name: float(np.nanmedian(
                    acquisition_model[acquisition_model.controller == name].residual_normal_ratio_fixed
                ))
                for name in STANDARD_CONTROLLERS
            },
        }
    max_replay_core = float(np.nanmax(
        replay[replay.metric_group == "core"].max_abs_difference.to_numpy(float)
    ))
    max_replay_distribution = float(np.nanmax(
        replay[replay.metric_group == "distribution"].max_abs_difference.to_numpy(float)
    ))
    max_identity = float(np.nanmax(rows.allocation_identity_relative_error.to_numpy(float)))
    max_normal_balance = float(np.nanmax(rows.normal_balance_relative_error.to_numpy(float)))
    frozen_bacc = [
        evidence[model]["point_bacc_by_controller"]["frozen"]
        for model in MODEL_FAMILIES
    ]
    reverse_bacc = [
        evidence[model]["point_bacc_by_controller"]["reverse_lsq"]
        for model in MODEL_FAMILIES
    ]
    route = "point_contains_response_information_but_mechanism_separability_is_not_response_fidelity"
    return {
        "actual_replay_core_max_abs_difference": max_replay_core,
        "actual_replay_distribution_max_abs_difference": max_replay_distribution,
        "allocation_identity_max_relative_error": max_identity,
        "normal_balance_max_relative_error": max_normal_balance,
        "models": evidence,
        "route": route,
        "gates": {
            "actual_replay_core_pass": bool(max_replay_core < 2e-3),
            "actual_distribution_replay_tolerance_pass": bool(
                max_replay_distribution < 5e-2
            ),
            "allocation_identity_pass": bool(max_identity < 1e-5),
            "normal_balance_pass": bool(max_normal_balance < 1e-5),
            "frozen_controller_point_bacc_ge_0_80_both_models": bool(
                min(frozen_bacc) >= 0.80
            ),
            "reverse_controller_changes_point_bacc": bool(
                max(reverse_bacc) < min(frozen_bacc)
            ),
        },
    }


def plot_results(rows, performance, output):
    external = rows[rows.role == "external_test"]
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    colors = {"PengPRO": "#4C78A8", "Peng5B": "#E15759"}

    point = performance[
        (performance.representation == "point") & (performance.seed == "pooled")
    ]
    x = np.arange(len(STANDARD_CONTROLLERS))
    width = 0.36
    for offset, model in enumerate(MODEL_FAMILIES):
        values = point[point.model_family == model].set_index("controller")
        axes[0].bar(
            x + (offset - 0.5) * width,
            [values.loc[name, "balanced_accuracy"] for name in STANDARD_CONTROLLERS],
            width=width,
            label=model,
            color=colors[model],
        )
    axes[0].axhline(0.5, color="black", linestyle="--", linewidth=1)
    axes[0].set_xticks(x, STANDARD_CONTROLLERS, rotation=35, ha="right")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("Balanced accuracy")
    axes[0].set_title("A  Mechanism classification", loc="left", fontweight="bold")
    axes[0].legend(frameon=False)

    state = external[external.mechanism == "matched_state"]
    state_controllers = (*STANDARD_CONTROLLERS, "target_oracle")
    x = np.arange(len(state_controllers))
    for offset, model in enumerate(MODEL_FAMILIES):
        values = [
            np.nanmedian(state[
                (state.model_family == model) & (state.controller == name)
            ].target_state_relative_error)
            for name in state_controllers
        ]
        axes[1].bar(
            x + (offset - 0.5) * width, values, width=width,
            label=model, color=colors[model]
        )
    axes[1].set_xticks(x, state_controllers, rotation=35, ha="right")
    axes[1].set_ylabel("Median target-state relative error")
    axes[1].set_title("B  State-response correctness", loc="left", fontweight="bold")

    acquisition = external[external.mechanism == "acquisition"]
    x = np.arange(len(STANDARD_CONTROLLERS))
    for offset, model in enumerate(MODEL_FAMILIES):
        values = [
            np.nanmedian(acquisition[
                (acquisition.model_family == model) & (acquisition.controller == name)
            ].encoded_state_shift_z)
            for name in STANDARD_CONTROLLERS
        ]
        axes[2].bar(
            x + (offset - 0.5) * width, values, width=width,
            label=model, color=colors[model]
        )
    axes[2].set_xticks(x, STANDARD_CONTROLLERS, rotation=35, ha="right")
    axes[2].set_ylabel("Median normalized state shift")
    axes[2].set_title("C  Acquisition compensation", loc="left", fontweight="bold")

    figure.suptitle("Exp36A response-allocation construct controls", fontweight="bold")
    figure.tight_layout()
    figure.savefig(output / "exp36a_response_allocation_controls.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def write_report(output, evidence):
    lines = [
        "# Exp36A response-allocation construct validity", "",
        "This experiment keeps every anchor and probe fixed and replaces only the response assigned to the physical state. No network was trained and no real trait/T error label was read.", "",
        "## Numerical qualification", "",
        f"- Actual-response core replay maximum absolute difference from Exp35A: `{evidence['actual_replay_core_max_abs_difference']:.3e}`.",
        f"- Distribution replay maximum absolute difference: `{evidence['actual_replay_distribution_max_abs_difference']:.3e}` (the persisted Exp35A ECDF/correlation arrays are float32, whereas the original in-memory fit was float64).",
        f"- Exact allocation identity maximum relative error: `{evidence['allocation_identity_max_relative_error']:.3e}`.",
        f"- Fixed-space normal balance maximum relative error: `{evidence['normal_balance_max_relative_error']:.3e}`.",
        "",
        "## External controlled results", "",
    ]
    for model, item in evidence["models"].items():
        bacc = item["point_bacc_by_controller"]
        state = item["state_target_relative_error"]
        acquisition = item["acquisition_state_shift_z"]
        lines.extend([
            f"### {model}", "",
            "- Point mechanism BAcc by response controller: "
            + ", ".join(f"{name}={value:.3f}" for name, value in bacc.items()) + ".",
            "- Matched-state target relative error: "
            + ", ".join(f"{name}={value:.3f}" for name, value in state.items()) + ".",
            "- Acquisition-induced normalized state shift: "
            + ", ".join(f"{name}={value:.3f}" for name, value in acquisition.items()) + ".",
            "",
        ])
    lines.extend([
        "## Construct decision", "",
        f"Route: `{evidence['route']}`.", "",
        "Point mechanism classification remains high with a frozen state response, while a reverse response reduces it. Point features therefore contain some response information, but high mechanism accuracy does not establish response fidelity. The valid audit object must include the actual reconstructed response (delta F), state displacement (delta theta), tangential unexplained change, and normal unexplained change.", "",
        "The normal component remains useful as a model-relative mismatch descriptor. It cannot by itself mean that the encoder recognized and rejected an acquisition disturbance. Distribution features remain reference residual-dependence descriptors; their mechanism information is not an independent correctness score.", "",
        "## Scope", "",
        "The controls are diagnostic counterfactuals around frozen trained systems. They do not identify the cause of an unknown natural residual and do not rank PROSPECT-PRO versus PROSPECT-5B physical truth.",
    ])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config: Config = Config(), output: Path = OUTPUT):
    output = Path(output).resolve()
    status_path = output / "status.json"
    if status_path.is_file():
        return json.loads(status_path.read_text(encoding="utf-8"))
    if not EXP35.joinpath("status.json").is_file():
        raise FileNotFoundError("Completed Exp35A five-seed artifacts are required")
    if not torch.cuda.is_available():
        raise RuntimeError("Exp36A requires CUDA for frozen checkpoint replay")
    output.mkdir(parents=True, exist_ok=True)
    (output / "seed_cache").mkdir(exist_ok=True)

    device = torch.device("cuda:0")
    runtime = exp35.FrozenRuntime(device, exp35.Config(
        seeds=config.seeds,
        anchors_per_domain=config.anchors_per_domain,
        encoder_batch_size=config.encoder_batch_size,
        decoder_batch_size=config.decoder_batch_size,
        jacobian_step=config.jacobian_step,
        svd_relative_cutoff=config.svd_relative_cutoff,
        use_amp=config.use_amp,
        amp_dtype=config.amp_dtype,
        classifier_c=config.classifier_c,
    ))

    source_validation, targets = load_exp31_registries()
    parent = SimpleNamespace(source_validation=source_validation, targets=targets)
    anchor_spectra, anchor_registry = build_sample_registry(parent, config.anchors_per_domain)
    old_anchor = pd.read_csv(EXP35 / "anchor_registry.csv")
    if not anchor_registry.astype(str).equals(old_anchor.astype(str)):
        raise RuntimeError("Exp36A anchor registry does not reproduce Exp35A")
    anchor_registry.to_csv(output / "anchor_registry.csv", index=False)

    manifest = {
        "schema": SCHEMA,
        "config": asdict(config),
        "question": "Do residual point/distribution mechanism scores measure actual encoder response fidelity or controlled probe geometry?",
        "models": list(MODEL_FAMILIES),
        "families": list(FAMILIES),
        "controllers": list(ALL_CONTROLLERS),
        "controller_definition": {
            "actual": "theta1=E(x+dx)",
            "frozen": "theta1=theta0",
            "local_lsq": "theta1=clip(theta0+J0_pinv dx)",
            "half_lsq": "theta1=clip(theta0+0.5 J0_pinv dx)",
            "reverse_lsq": "theta1=clip(theta0-J0_pinv dx)",
            "target_oracle": "theta1=registered generating target for matched state probes only",
        },
        "primary_evaluation": "external domain spectra, model trained only on source domains",
        "classifier_training": "actual-response development rows from other seeds only",
        "trait_error_labels_read": False,
        "transmittance_labels_read": False,
        "network_training": False,
        "selection_from_external": False,
        "exp35_status_sha256": sha256(EXP35 / "status.json"),
        "code_sha256": sha256(Path(__file__).resolve()),
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
        },
        "device": torch.cuda.get_device_name(device),
    }
    write_json(output / "protocol_manifest.json", manifest)

    frames, checkpoints = [], []
    for model_family in MODEL_FAMILIES:
        for seed in config.seeds:
            print(f"[Exp36A] {model_family} seed {seed}", flush=True)
            frame, checkpoint = run_model_seed(
                model_family, int(seed), runtime, anchor_spectra,
                anchor_registry, output,
            )
            frames.append(frame)
            checkpoints.append(checkpoint)

    rows = pd.concat(frames, ignore_index=True)
    replay = validate_actual_replay(rows)
    predictions, performance = mechanism_classification(rows)
    summary = behavior_summary(rows)
    evidence = evidence_summary(rows, performance, replay)

    rows.to_csv(output / "controller_sample_scores.csv.gz", index=False, compression="gzip")
    pd.DataFrame(checkpoints).to_csv(output / "checkpoint_registry.csv", index=False)
    replay.to_csv(output / "actual_replay_audit.csv", index=False)
    predictions.to_csv(output / "mechanism_predictions.csv.gz", index=False, compression="gzip")
    performance.to_csv(output / "mechanism_performance.csv", index=False)
    summary.to_csv(output / "behavior_summary.csv", index=False)
    write_json(output / "evidence.json", evidence)
    plot_results(rows, performance, output)
    write_report(output, evidence)

    artifacts = sorted(
        path.name for path in output.iterdir()
        if path.is_file() and path.name != "status.json"
    )
    status = {
        "schema": SCHEMA,
        "status": "complete",
        "rows": len(rows),
        "models": len(checkpoints),
        "evidence": evidence,
        "network_training": False,
        "external_labels_read": False,
        "artifact_hashes": {name: sha256(output / name) for name in artifacts},
    }
    write_json(status_path, status)
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    result = run(Config(seeds=tuple(args.seeds), use_amp=not args.no_amp), args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
