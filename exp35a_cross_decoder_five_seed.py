"""Five-seed cross-decoder residual scorecard (Exp35A).

Peng-PRO and Peng-5B use the same eight-head encoder topology, source split,
seeds, training budget and paired controlled transformations.  Each trained
encoder is evaluated with its own frozen physical decoder and source-fitted
residual distribution.  The five-seed run tests whether the preliminary
two-seed decoder contrast is stable across the registered seed set.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

import retrain_peng_pro_adapted_encoder as peng_training
import retrain_peng_5b_aligned_encoder as fiveb_training
from gaussian_copula_models import fit_shrunk_correlation, gaussian_copula_log_density
from source_empirical_copula import (
    apply_reference_ecdf, fit_reference_ecdf, normal_scores, pseudo_observations,
)
from source_encoder_physical_fidelity_stage2 import (
    ACQUISITION_FAMILIES,
    ACQUISITION_LEVELS,
    CW_INDEX,
    DEVELOPMENT_DOMAINS,
    EXTERNAL_DOMAINS,
    STATE_JOINT_DOSE,
    STATE_SINGLE_DOSE,
    adaptive_state_target,
    acquisition_targets,
    build_sample_registry,
    load_exp31_registries,
    physical_metrics,
    project_components,
    robust_state_chart,
    row_cosine,
    stable_seed,
)
from source_controlled_fingerprint_stage1 import low_mode_attribution
from source_signed_residual_distribution import blocks


ROOT = Path(__file__).resolve().parent
PENG_ROOT = ROOT / "experiment_cross_encoder_20260908/peng_pro_exp31a_aligned_v2_formal_24gb"
FIVEB_ROOT = ROOT / "peng_5b_exp31a_aligned_v1_formal_8gb_2gpu"
OUTPUT = ROOT / "output_source_signed_residual_distribution/exp35a_cross_decoder_5seed_v1"
MODEL_FAMILIES = ("PengPRO", "Peng5B")
SEEDS = (11, 22, 33, 44, 55)
COMPONENTS = ("residual", "tangent", "normal")
STATE_MATCHED_FAMILIES = ("state_single_cw", "state_joint_matched")
STATE_CONTROL_FAMILY = "state_joint_mismatched"
FAMILIES = (*ACQUISITION_FAMILIES, *STATE_MATCHED_FAMILIES, STATE_CONTROL_FAMILY)
EPS = 1e-12
SCHEMA = "exp35a_cross_decoder_5seed_v1"

POINT_FEATURES = (
    "delta_log_total_rms", "delta_log_tangent_rms", "delta_log_normal_rms",
    "delta_normal_fraction", "residual_change_ratio",
    "residual_change_normal_fraction",
)
MARGINAL_FEATURES = tuple(f"{name}_marginal_delta" for name in COMPONENTS)
COPULA_FEATURES = tuple(
    item for name in COMPONENTS
    for item in (f"{name}_copula_delta", f"{name}_low_mode_delta")
)
DISTRIBUTION_FEATURES = (*MARGINAL_FEATURES, *COPULA_FEATURES)
REPRESENTATIONS = {
    "point": POINT_FEATURES,
    "marginal": MARGINAL_FEATURES,
    "copula": COPULA_FEATURES,
    "distribution": DISTRIBUTION_FEATURES,
    "distribution_residualized": DISTRIBUTION_FEATURES,
    "combined": (*POINT_FEATURES, *DISTRIBUTION_FEATURES),
}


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
    calibration_per_source: int = 128
    anchors_per_domain: int = 6
    encoder_batch_size: int = 32
    decoder_batch_size: int = 128
    jacobian_step: float = 0.01
    svd_relative_cutoff: float = 1e-4
    use_amp: bool = True
    amp_dtype: str = "float16"
    calibration_seed: int = 20260909
    classifier_c: float = 1.0


class FrozenRuntime:
    def __init__(self, device: torch.device, config: Config):
        self.device, self.config = device, config

    def _amp(self):
        if not self.config.use_amp or self.device.type != "cuda":
            return nullcontext()
        dtype = torch.float16 if self.config.amp_dtype == "float16" else torch.bfloat16
        return torch.autocast(device_type="cuda", dtype=dtype)

    @torch.inference_mode()
    def encode(self, encoder: torch.nn.Module, spectra: torch.Tensor) -> np.ndarray:
        parts = []
        for start in range(0, len(spectra), self.config.encoder_batch_size):
            value = spectra[start:start + self.config.encoder_batch_size].to(self.device)
            with self._amp():
                result = encoder(value)
            if isinstance(result, (tuple, list)):
                result = result[0]
            parts.append(result.detach().float().cpu())
        return torch.cat(parts).numpy()

    @torch.inference_mode()
    def decode(self, decoder: torch.nn.Module, states: np.ndarray) -> np.ndarray:
        tensor = torch.as_tensor(np.asarray(states, dtype=np.float32))
        parts = []
        for start in range(0, len(tensor), self.config.decoder_batch_size):
            result = decoder(tensor[start:start + self.config.decoder_batch_size].to(self.device))
            if isinstance(result, (tuple, list)):
                result = result[0]
            parts.append(result.detach().float().cpu())
        output = torch.cat(parts)
        return output[:, 0].numpy() if output.ndim == 3 else output.numpy()

    def base(self, encoder, decoder, spectra: torch.Tensor) -> dict[str, np.ndarray]:
        observed = spectra[:, 0].numpy().astype(np.float32)
        state = np.clip(self.encode(encoder, spectra), 0.0, 1.0).astype(np.float32)
        reconstructed = self.decode(decoder, state).astype(np.float32)
        return {
            "observed": observed, "state": state, "reconstructed": reconstructed,
            "residual": (observed - reconstructed).astype(np.float32),
        }

    def jacobian(self, decoder, states: np.ndarray) -> np.ndarray:
        theta = np.clip(np.asarray(states, dtype=np.float32), 0.0, 1.0)
        f0 = self.decode(decoder, theta)
        output = np.empty((len(theta), 2001, 8), dtype=np.float32)
        h = float(self.config.jacobian_step)
        for trait in range(8):
            first, second = theta.copy(), theta.copy()
            central = (theta[:, trait] >= h) & (theta[:, trait] <= 1.0 - h)
            low = theta[:, trait] < h
            high = ~(central | low)
            first[central, trait] -= h
            second[central, trait] += h
            first[low, trait] += h
            second[low, trait] += 2.0 * h
            first[high, trait] -= h
            second[high, trait] -= 2.0 * h
            np.clip(first, 0.0, 1.0, out=first)
            np.clip(second, 0.0, 1.0, out=second)
            f1, f2 = np.split(self.decode(decoder, np.concatenate([first, second])), 2)
            output[central, :, trait] = (f2[central] - f1[central]) / (2.0 * h)
            output[low, :, trait] = (-3.0 * f0[low] + 4.0 * f1[low] - f2[low]) / (2.0 * h)
            output[high, :, trait] = (3.0 * f0[high] - 4.0 * f1[high] + f2[high]) / (2.0 * h)
        return output


def load_model(model_family: str, seed: int, device: torch.device):
    if model_family == "PengPRO":
        root = PENG_ROOT
        encoder = peng_training.Peng2025PROAdaptedEncoder()
        decoder = peng_training.Decoder()
        accepted = {
            "peng2025_pro_adapted_exp31a_aligned_v2",
            "peng2025_pro_adapted_exp31a_aligned_v3",
        }
    elif model_family == "Peng5B":
        root = FIVEB_ROOT
        encoder = fiveb_training.Peng2025PROAdaptedEncoder()
        decoder = fiveb_training.Decoder()
        accepted = {"peng2025_5b_bridge_exp31a_aligned_v1"}
    else:
        raise KeyError(model_family)
    path = root / f"seed_{seed}/best.pt"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema") not in accepted or int(payload.get("seed", -1)) != seed:
        raise RuntimeError(f"Unexpected checkpoint metadata: {path}")
    encoder.load_state_dict(payload["encoder_state_dict"], strict=True)
    if "decoder_state_dict" in payload:
        decoder.load_state_dict(payload["decoder_state_dict"], strict=True)
    encoder, decoder = encoder.to(device).eval(), decoder.to(device).eval()
    for module in (encoder, decoder):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    info = {
        "model_family": model_family, "seed": seed, "schema": payload["schema"],
        "best_iteration": int(payload["iteration"]),
        "source_validation_score": float(payload["source_validation_score"]),
        "checkpoint": str(path.resolve()), "checkpoint_sha256": sha256(path),
    }
    return encoder, decoder, info


def select_balanced_calibration(train, per_source: int, seed: int):
    spectra, rows = [], []
    for offset, domain in enumerate(DEVELOPMENT_DOMAINS):
        current = train[domain][0]
        count = min(per_source, len(current))
        rng = np.random.default_rng(stable_seed(seed, domain, offset))
        index = np.sort(rng.choice(len(current), count, replace=False))
        spectra.append(current[index])
        rows.extend({"dataset": domain, "source_row_index": int(value)} for value in index)
    return torch.cat(spectra), pd.DataFrame(rows)


def robust_wavelength_scale(residual: np.ndarray) -> np.ndarray:
    value = np.asarray(residual[:, :2000], dtype=np.float64)
    center = np.median(value, axis=0)
    scale = 1.4826 * np.median(np.abs(value - center), axis=0)
    positive = scale[scale > 1e-10]
    floor = max(1e-5, 0.1 * float(np.median(positive)) if len(positive) else 1e-5)
    return np.maximum(scale, floor)


def decompose(runtime: FrozenRuntime, decoder, base, scale):
    jacobian = runtime.jacobian(decoder, base["state"])[:, :2000]
    residual_w = base["residual"][:, :2000] / scale
    tangent, normal, rank = project_components(
        jacobian / scale[None, :, None], residual_w,
        cutoff=runtime.config.svd_relative_cutoff,
    )
    return {
        "residual": residual_w, "tangent": tangent, "normal": normal,
        "jacobian_w": jacobian / scale[None, :, None], "rank": rank,
    }


def fit_distribution(components):
    models = {}
    for name in COMPONENTS:
        value = blocks(components[name])
        ecdf = fit_reference_ecdf(value)
        z = normal_scores(pseudo_observations(value))
        models[name] = {"ecdf": ecdf, "correlation": fit_shrunk_correlation(z)}
    return models


def score_distribution(components, models):
    output = {}
    for name in COMPONENTS:
        value = blocks(components[name])
        u = apply_reference_ecdf(value, models[name]["ecdf"])
        z = normal_scores(u)
        copula = gaussian_copula_log_density(z, models[name]["correlation"]) / z.shape[1]
        mode, _, eigenvalue = low_mode_attribution(z, models[name]["correlation"])
        low = eigenvalue < 1.0 - 1e-12
        output[name] = {
            "marginal": 0.5 * np.mean(z**2, axis=1),
            "copula": -copula,
            "low_mode": np.maximum(-mode[:, low], 0.0).sum(axis=1) / z.shape[1],
        }
    return output


def point_scores(components):
    residual, tangent, normal = (components[name] for name in COMPONENTS)
    total_rms = np.sqrt(np.mean(residual**2, axis=1))
    tangent_rms = np.sqrt(np.mean(tangent**2, axis=1))
    normal_rms = np.sqrt(np.mean(normal**2, axis=1))
    normal_fraction = normal_rms**2 / np.maximum(tangent_rms**2 + normal_rms**2, EPS)
    return {
        "total_rms": total_rms, "tangent_rms": tangent_rms,
        "normal_rms": normal_rms, "normal_fraction": normal_fraction,
    }


def state_candidates(runtime, decoder, observed, state, calibration_state, state_scale, direction_z):
    base_decoded = runtime.decode(decoder, state)
    single_delta = np.zeros(8, dtype=np.float64)
    single_delta[CW_INDEX] = STATE_SINGLE_DOSE
    single_target = adaptive_state_target(state, single_delta)
    joint_target = adaptive_state_target(state, STATE_JOINT_DOSE * state_scale * direction_z)
    single = np.clip(observed + runtime.decode(decoder, single_target) - base_decoded, 0.0, 1.0)
    joint = np.clip(observed + runtime.decode(decoder, joint_target) - base_decoded, 0.0, 1.0)

    center = np.median(calibration_state, axis=0)
    base_z = (state - center) / state_scale
    calibration_z = (calibration_state - center) / state_scale
    distance2 = np.sum((base_z[:, None] - calibration_z[None]) ** 2, axis=2)
    donor_state = calibration_state[np.argmax(distance2, axis=1)]
    donor_target = adaptive_state_target(donor_state, STATE_JOINT_DOSE * state_scale * direction_z)
    mismatch_delta = runtime.decode(decoder, donor_target) - runtime.decode(decoder, donor_state)
    mismatch = np.clip(observed + mismatch_delta, 0.0, 1.0)
    return {
        "state_single_cw": (single, single_target),
        "state_joint_matched": (joint, joint_target),
        "state_joint_mismatched": (mismatch, None),
    }


def _save_distribution_models(path: Path, models, scale, state_scale, direction):
    values = {
        "wavelength_scale": scale.astype(np.float32),
        "state_scale": state_scale.astype(np.float32),
        "joint_direction": direction.astype(np.float32),
    }
    for name in COMPONENTS:
        values[f"{name}_ecdf"] = models[name]["ecdf"].astype(np.float32)
        values[f"{name}_correlation"] = models[name]["correlation"].astype(np.float32)
    np.savez_compressed(path, **values)


def run_model_seed(
    model_family: str,
    seed: int,
    runtime: FrozenRuntime,
    calibration_spectra: torch.Tensor,
    anchor_spectra: torch.Tensor,
    anchor_registry: pd.DataFrame,
    output: Path,
):
    cache = output / "seed_cache" / f"{model_family}_{seed}"
    cache.mkdir(parents=True, exist_ok=True)
    completed = cache / "complete.json"
    if completed.is_file():
        expected = json.loads(completed.read_text(encoding="utf-8"))
        files = {name: cache / name for name in expected["files"]}
        if all(path.is_file() and sha256(path) == expected["files"][name] for name, path in files.items()):
            return {
                "paired": pd.read_csv(files["paired.csv.gz"]),
                "clean": pd.read_csv(files["clean.csv.gz"]),
                "checkpoint": json.loads(files["checkpoint.json"].read_text(encoding="utf-8")),
            }
        raise RuntimeError(f"Incomplete or modified cache: {cache}")

    started = time.time()
    encoder, decoder, checkpoint = load_model(model_family, seed, runtime.device)
    calibration = runtime.base(encoder, decoder, calibration_spectra)
    wavelength_scale = robust_wavelength_scale(calibration["residual"])
    calibration_components = decompose(runtime, decoder, calibration, wavelength_scale)
    distribution_models = fit_distribution(calibration_components)
    _, state_scale, direction = robust_state_chart(
        calibration["state"], np.ones(len(calibration["state"]), dtype=bool)
    )
    _save_distribution_models(cache / "distribution_models.npz", distribution_models, wavelength_scale, state_scale, direction)

    baseline = runtime.base(encoder, decoder, anchor_spectra)
    base_components = decompose(runtime, decoder, baseline, wavelength_scale)
    base_point = point_scores(base_components)
    base_distribution = score_distribution(base_components, distribution_models)
    clean_rows = []
    for index, item in anchor_registry.iterrows():
        row = {"model_family": model_family, "seed": seed, **item.to_dict()}
        row.update({name: float(value[index]) for name, value in base_point.items()})
        for component in COMPONENTS:
            for score_name, value in base_distribution[component].items():
                row[f"{component}_{score_name}"] = float(value[index])
        clean_rows.append(row)

    candidates = acquisition_targets(baseline["observed"], seed)
    candidates.update(state_candidates(
        runtime, decoder, baseline["observed"], baseline["state"],
        calibration["state"], state_scale, direction,
    ))
    paired_rows = []
    for family in FAMILIES:
        candidate, target_state = candidates[family]
        changed = runtime.base(encoder, decoder, peng_training.spectrum_tensor(candidate))
        changed_components = decompose(runtime, decoder, changed, wavelength_scale)
        changed_point = point_scores(changed_components)
        changed_distribution = score_distribution(changed_components, distribution_models)
        physical = physical_metrics(baseline, changed, target_state, state_scale)

        input_delta_w = (changed["observed"][:, :2000] - baseline["observed"][:, :2000]) / wavelength_scale
        input_tangent, _, _ = project_components(
            base_components["jacobian_w"], input_delta_w,
            cutoff=runtime.config.svd_relative_cutoff,
        )
        residual_delta_w = changed_components["residual"] - base_components["residual"]
        _, residual_delta_normal, _ = project_components(
            changed_components["jacobian_w"], residual_delta_w,
            cutoff=runtime.config.svd_relative_cutoff,
        )
        input_energy = np.sum(input_delta_w**2, axis=1)
        residual_delta_energy = np.sum(residual_delta_w**2, axis=1)

        for index, item in anchor_registry.iterrows():
            mechanism = (
                "acquisition" if family in ACQUISITION_FAMILIES
                else "matched_state" if family in STATE_MATCHED_FAMILIES
                else "state_field_control"
            )
            row = {
                "model_family": model_family, "seed": seed, **item.to_dict(),
                "family": family, "mechanism": mechanism,
                "delta_log_total_rms": float(np.log(changed_point["total_rms"][index] + EPS) - np.log(base_point["total_rms"][index] + EPS)),
                "delta_log_tangent_rms": float(np.log(changed_point["tangent_rms"][index] + EPS) - np.log(base_point["tangent_rms"][index] + EPS)),
                "delta_log_normal_rms": float(np.log(changed_point["normal_rms"][index] + EPS) - np.log(base_point["normal_rms"][index] + EPS)),
                "delta_normal_fraction": float(changed_point["normal_fraction"][index] - base_point["normal_fraction"][index]),
                "input_tangent_fraction": float(np.sum(input_tangent[index] ** 2) / max(input_energy[index], EPS)),
                "residual_change_normal_fraction": float(np.sum(residual_delta_normal[index] ** 2) / max(residual_delta_energy[index], EPS)),
                "baseline_total_rms": float(base_point["total_rms"][index]),
                "baseline_normal_rms": float(base_point["normal_rms"][index]),
            }
            row.update({name: float(value[index]) for name, value in physical.items()})
            for component in COMPONENTS:
                for score_name in ("marginal", "copula", "low_mode"):
                    row[f"{component}_{score_name}_delta"] = float(
                        changed_distribution[component][score_name][index]
                        - base_distribution[component][score_name][index]
                    )
            paired_rows.append(row)

    paired = pd.DataFrame(paired_rows)
    clean = pd.DataFrame(clean_rows)
    paired_path, clean_path = cache / "paired.csv.gz", cache / "clean.csv.gz"
    checkpoint_path = cache / "checkpoint.json"
    paired.to_csv(paired_path, index=False, compression="gzip")
    clean.to_csv(clean_path, index=False, compression="gzip")
    checkpoint.update({
        "calibration_rows": len(calibration_spectra),
        "anchor_rows": len(anchor_spectra),
        "wavelength_scale_floor_count": int(np.sum(wavelength_scale <= 1.000001e-5)),
        "elapsed_seconds": time.time() - started,
    })
    write_json(checkpoint_path, checkpoint)
    files = {
        name: sha256(cache / name)
        for name in ("paired.csv.gz", "clean.csv.gz", "checkpoint.json", "distribution_models.npz")
    }
    write_json(completed, {"schema": SCHEMA, "files": files})
    del encoder, decoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"paired": paired, "clean": clean, "checkpoint": checkpoint}


def _finite_train_test(x_train: np.ndarray, x_test: np.ndarray):
    x_train, x_test = np.asarray(x_train, float), np.asarray(x_test, float)
    finite = np.where(np.isfinite(x_train), x_train, np.nan)
    median = np.nanmedian(finite, axis=0)
    median = np.where(np.isfinite(median), median, 0.0)
    return np.where(np.isfinite(x_train), x_train, median), np.where(np.isfinite(x_test), x_test, median)


def _residualize_distribution(train: pd.DataFrame, test: pd.DataFrame):
    d_train, d_test = _finite_train_test(
        train[list(DISTRIBUTION_FEATURES)].to_numpy(float),
        test[list(DISTRIBUTION_FEATURES)].to_numpy(float),
    )
    p_train, p_test = _finite_train_test(
        train[list(POINT_FEATURES)].to_numpy(float),
        test[list(POINT_FEATURES)].to_numpy(float),
    )
    scaler = StandardScaler().fit(p_train)
    p_train = scaler.transform(p_train)
    p_test = scaler.transform(p_test)
    design_train = np.column_stack([np.ones(len(p_train)), p_train])
    design_test = np.column_stack([np.ones(len(p_test)), p_test])
    gram = design_train.T @ design_train
    ridge = np.eye(gram.shape[0]) * 1e-3
    ridge[0, 0] = 0.0
    coefficient = np.linalg.solve(gram + ridge, design_train.T @ d_train)
    return d_train - design_train @ coefficient, d_test - design_test @ coefficient


def _fit_predict(train: pd.DataFrame, test: pd.DataFrame, representation: str, label: str):
    if representation == "distribution_residualized":
        x_train, x_test = _residualize_distribution(train, test)
    else:
        columns = list(REPRESENTATIONS[representation])
        x_train, x_test = _finite_train_test(
            train[columns].to_numpy(float), test[columns].to_numpy(float)
        )
    scaler = StandardScaler().fit(x_train)
    x_train, x_test = scaler.transform(x_train), scaler.transform(x_test)
    classifier = LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=2000, random_state=20260909
    ).fit(x_train, train[label].to_numpy(int))
    return classifier.predict(x_test), classifier.predict_proba(x_test)[:, 1]


def classify_task(paired: pd.DataFrame, task: str):
    if task == "acquisition_vs_matched_state":
        frame = paired[paired.mechanism.isin(("acquisition", "matched_state"))].copy()
        frame["label"] = (frame.mechanism == "acquisition").astype(int)
    elif task == "matched_vs_mismatched_state_field":
        frame = paired[paired.family.isin(("state_joint_matched", "state_joint_mismatched"))].copy()
        frame["label"] = (frame.family == "state_joint_mismatched").astype(int)
    else:
        raise KeyError(task)
    prediction_rows = []
    for model_family in MODEL_FAMILIES:
        current = frame[frame.model_family == model_family]
        for representation in REPRESENTATIONS:
            for seed in SEEDS:
                for role in ("development", "external_test"):
                    target_seed = current[(current.seed == seed) & (current.role == role)]
                    target_groups = (
                        target_seed.groupby("dataset", sort=False)
                        if role == "development"
                        else [("__all_external__", target_seed)]
                    )
                    for dataset, test in target_groups:
                        fit = current[(current.role == "development") & (current.seed != seed)]
                        if role == "development":
                            fit = fit[fit.dataset != dataset]
                        if fit.label.nunique() != 2 or test.label.nunique() != 2:
                            raise RuntimeError(f"Classification fold lacks both classes: {model_family}/{seed}/{role}/{dataset}")
                        prediction, probability = _fit_predict(fit, test, representation, "label")
                        for (_, item), pred, prob in zip(test.iterrows(), prediction, probability):
                            prediction_rows.append({
                                "task": task, "model_family": model_family,
                                "representation": representation, "seed": seed,
                                "role": role, "dataset": item.dataset,
                                "sample_id": item.sample_id, "family": item.family,
                                "truth": int(item.label), "prediction": int(pred),
                                "probability_class1": float(prob),
                            })
    predictions = pd.DataFrame(prediction_rows)
    rows = []
    for (task_name, model, representation, role), part in predictions.groupby(
        ["task", "model_family", "representation", "role"], sort=False
    ):
        rows.append({
            "task": task_name, "model_family": model,
            "representation": representation, "role": role, "seed": "pooled",
            "rows": len(part),
            "balanced_accuracy": float(balanced_accuracy_score(part.truth, part.prediction)),
        })
        for seed, seed_part in part.groupby("seed"):
            rows.append({
                "task": task_name, "model_family": model,
                "representation": representation, "role": role, "seed": str(seed),
                "rows": len(seed_part),
                "balanced_accuracy": float(balanced_accuracy_score(seed_part.truth, seed_part.prediction)),
            })
    return predictions, pd.DataFrame(rows)


def summarize_clean(clean: pd.DataFrame) -> pd.DataFrame:
    metrics = (
        "total_rms", "tangent_rms", "normal_rms", "normal_fraction",
        *(f"{component}_{score}" for component in COMPONENTS for score in ("marginal", "copula", "low_mode")),
    )
    rows = []
    for (model, seed, role), part in clean.groupby(["model_family", "seed", "role"], sort=False):
        row = {"model_family": model, "seed": seed, "role": role, "rows": len(part)}
        row.update({f"median_{metric}": float(np.nanmedian(part[metric])) for metric in metrics})
        rows.append(row)
    return pd.DataFrame(rows)


def performance_evidence(performance: pd.DataFrame):
    primary = performance[
        (performance.task == "acquisition_vs_matched_state")
        & (performance.role == "external_test")
    ]
    pooled = primary[primary.seed == "pooled"].pivot(
        index="model_family", columns="representation", values="balanced_accuracy"
    )
    evidence = {}
    for model in MODEL_FAMILIES:
        row = pooled.loc[model]
        per_seed = primary[primary.model_family == model].copy()
        per_seed = per_seed[per_seed.seed != "pooled"].pivot(
            index="seed", columns="representation", values="balanced_accuracy"
        )
        evidence[model] = {
            "point_bacc": float(row["point"]),
            "marginal_bacc": float(row["marginal"]),
            "copula_bacc": float(row["copula"]),
            "distribution_bacc": float(row["distribution"]),
            "distribution_residualized_bacc": float(row["distribution_residualized"]),
            "combined_bacc": float(row["combined"]),
            "combined_minus_point": float(row["combined"] - row["point"]),
            "seed_count_combined_above_point": int((per_seed.combined > per_seed.point).sum()),
        }
        evidence[model]["distribution_increment_gate"] = bool(
            evidence[model]["combined_minus_point"] > 0.02
            and evidence[model]["distribution_residualized_bacc"] > 0.55
            and evidence[model]["seed_count_combined_above_point"] >= 4
        )
    adds = all(value["distribution_increment_gate"] for value in evidence.values())
    return evidence, adds


def plot_results(performance, clean_summary, output):
    primary = performance[
        (performance.task == "acquisition_vs_matched_state")
        & (performance.role == "external_test") & (performance.seed == "pooled")
    ]
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(REPRESENTATIONS))
    width = 0.36
    for offset, model in enumerate(MODEL_FAMILIES):
        frame = primary[primary.model_family == model].set_index("representation")
        values = [frame.loc[name, "balanced_accuracy"] for name in REPRESENTATIONS]
        axes[0].bar(x + (offset - 0.5) * width, values, width=width, label=model)
    axes[0].set_xticks(x, list(REPRESENTATIONS), rotation=35, ha="right")
    axes[0].axhline(0.5, color="black", linestyle="--", linewidth=1)
    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("Balanced accuracy")
    axes[0].set_title("A  External mechanism separation", loc="left", fontweight="bold")
    axes[0].legend(frameon=False)

    clean = clean_summary.groupby(["model_family", "role"], as_index=False).median(numeric_only=True)
    labels = [f"{model}\n{role}" for model in MODEL_FAMILIES for role in ("development", "external_test")]
    value = []
    for model in MODEL_FAMILIES:
        for role in ("development", "external_test"):
            value.append(float(clean[(clean.model_family == model) & (clean.role == role)].median_normal_fraction.iloc[0]))
    axes[1].bar(np.arange(len(labels)), value, color=["#4C78A8", "#72B7B2", "#E15759", "#F28E2B"])
    axes[1].set_xticks(np.arange(len(labels)), labels)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("Median clean normal fraction")
    axes[1].set_title("B  Clean residual geometry", loc="left", fontweight="bold")
    figure.suptitle("Cross-decoder scorecard (5 seeds)", fontweight="bold")
    figure.tight_layout()
    figure.savefig(output / "exp35a_cross_decoder_scorecard_5seed.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def redundancy_summary(paired: pd.DataFrame) -> pd.DataFrame:
    frame = paired[paired.mechanism.isin(("acquisition", "matched_state"))].copy()
    frame["point_magnitude"] = np.sum(np.abs(frame[list(POINT_FEATURES)].to_numpy(float)), axis=1)
    frame["distribution_magnitude"] = np.sum(np.abs(frame[list(DISTRIBUTION_FEATURES)].to_numpy(float)), axis=1)
    rows = []
    for (model, seed, role), part in frame.groupby(["model_family", "seed", "role"]):
        result = spearmanr(part.point_magnitude, part.distribution_magnitude)
        rows.append({
            "model_family": model, "seed": seed, "role": role,
            "rows": len(part), "point_distribution_spearman": float(result.statistic),
        })
    return pd.DataFrame(rows)


def physics_summary(paired: pd.DataFrame) -> pd.DataFrame:
    metrics = (
        "encoded_state_shift_z", "target_state_cosine", "target_state_relative_error",
        "target_sign_correct", "decoder_response_cosine", "residual_change_ratio",
        "input_tangent_fraction", "residual_change_normal_fraction",
    )
    rows = []
    for (model, role, family), part in paired.groupby(["model_family", "role", "family"], sort=False):
        row = {"model_family": model, "role": role, "family": family, "rows": len(part)}
        for metric in metrics:
            values = part[metric].to_numpy(float)
            values = values[np.isfinite(values)]
            row[f"median_{metric}"] = float(np.median(values)) if len(values) else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def write_report(output, performance, clean_summary, physics, redundancy, evidence, adds):
    lines = [
        "# Exp35A five-seed cross-decoder residual scorecard", "",
        "This frozen five-seed experiment compares the same Peng encoder family trained with PROSPECT-PRO versus a pure PROSPECT-5B bridge.", "",
        "## External controlled mechanism separation", "",
    ]
    primary = performance[
        (performance.task == "acquisition_vs_matched_state")
        & (performance.role == "external_test") & (performance.seed == "pooled")
    ]
    for model in MODEL_FAMILIES:
        part = primary[primary.model_family == model].set_index("representation")
        lines.append(
            f"- {model}: point {part.loc['point', 'balanced_accuracy']:.3f}; "
            f"marginal {part.loc['marginal', 'balanced_accuracy']:.3f}; "
            f"copula {part.loc['copula', 'balanced_accuracy']:.3f}; "
            f"distribution {part.loc['distribution', 'balanced_accuracy']:.3f}; "
            f"distribution after linear point residualization {part.loc['distribution_residualized', 'balanced_accuracy']:.3f}; "
            f"combined {part.loc['combined', 'balanced_accuracy']:.3f}."
        )
    lines.extend(["", "## Pre-registered increment test", ""])
    for model, value in evidence.items():
        lines.append(
            f"- {model}: combined-minus-point {value['combined_minus_point']:.3f}; "
            f"combined beats point in {value['seed_count_combined_above_point']}/5 seeds; "
            f"gate={value['distribution_increment_gate']}."
        )
    lines.append(f"- Both-model distribution incremental gate: `{adds}`.")
    lines.extend(["", "## Clean operating points", ""])
    clean = clean_summary.groupby(["model_family", "role"], as_index=False).median(numeric_only=True)
    for row in clean.itertuples(index=False):
        lines.append(
            f"- {row.model_family}/{row.role}: total RMS {row.median_total_rms:.3f}, "
            f"normal RMS {row.median_normal_rms:.3f}, normal fraction {row.median_normal_fraction:.3f}, "
            f"residual copula penalty {row.median_residual_copula:.3f}."
        )
    lines.extend(["", "## Interpretation boundary", ""])
    lines.extend([
        "Residual-point metrics quantify distance and allocation relative to each decoder's local tangent/normal space. Distribution metrics quantify whether the signed 25 nm residual pattern conforms to that trained model's own source-training coordination model.",
        "A distribution gain that survives point residualization supports additional cross-band information. It does not identify the true biochemical cause of an unlabelled real residual.",
        "The encoder topology, split, seeds and schedule are aligned; the decoder and the encoder learned under that decoder differ. This is a trained cross-decoder method contrast, not an inference-time decoder swap.",
    ])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config: Config = Config(), output: Path = OUTPUT):
    output = Path(output).resolve()
    status_path = output / "status.json"
    if status_path.is_file():
        return json.loads(status_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    (output / "seed_cache").mkdir(exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Exp35A five-seed run requires CUDA")
    device = torch.device("cuda:0")
    runtime = FrozenRuntime(device, config)

    train, validation, _, split_registry = peng_training.load_source_domains()
    split_check = peng_training.verify_reference_split(split_registry)
    source_validation, targets = load_exp31_registries()
    if set(validation) != set(source_validation):
        raise RuntimeError("Source-validation domain mismatch")
    for domain in validation:
        if not torch.equal(validation[domain][0], source_validation[domain][0]):
            raise RuntimeError(f"Source-validation spectra differ: {domain}")

    calibration_spectra, calibration_registry = select_balanced_calibration(
        train, config.calibration_per_source, config.calibration_seed
    )
    parent = SimpleNamespace(source_validation=source_validation, targets=targets)
    anchor_spectra, anchor_registry = build_sample_registry(parent, config.anchors_per_domain)
    calibration_registry.to_csv(output / "calibration_registry.csv", index=False)
    anchor_registry.to_csv(output / "anchor_registry.csv", index=False)

    manifest = {
        "schema": SCHEMA,
        "config": asdict(config),
        "question": "Does the residual point/distribution conclusion change when the aligned Peng encoder is trained with PROSPECT-PRO versus pure PROSPECT-5B?",
        "model_families": list(MODEL_FAMILIES),
        "components": list(COMPONENTS),
        "representations": {name: list(value) for name, value in REPRESENTATIONS.items()},
        "calibration": "128 deterministic source-train spectra per source, fit independently for every encoder/seed",
        "development": "six fixed samples per source-validation domain",
        "external_test": "six fixed samples per external domain; spectra only",
        "families": list(FAMILIES),
        "primary_task": "acquisition versus matched state; mismatched state excluded",
        "negative_control_task": "matched versus mismatched joint state field",
        "external_labels_read": False,
        "network_training": False,
        "test_used_for_selection": False,
        "inference_status": "five-seed cross-decoder comparison",
        "source_split_sha256": split_check["registry_sha256"],
        "input_sha256": {
            "peng_pro_status": sha256(PENG_ROOT / "five_seed_status.json"),
            "peng_pro_manifest": sha256(PENG_ROOT / "protocol_manifest.json"),
            "peng_5b_manifest": sha256(FIVEB_ROOT / "protocol_manifest.json"),
            **{
                f"peng_5b_seed{seed}_status": sha256(FIVEB_ROOT / f"seed_{seed}/status.json")
                for seed in config.seeds
            },
        },
        "code_sha256": sha256(Path(__file__).resolve()),
        "software": {
            "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        },
        "device": torch.cuda.get_device_name(device),
    }
    manifest_path = output / "protocol_manifest.json"
    normalized_manifest = json.loads(json.dumps(manifest))
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != normalized_manifest:
            raise RuntimeError("Exp35A manifest changed; use a new output directory")
    else:
        write_json(manifest_path, normalized_manifest)

    results = []
    for model_family in MODEL_FAMILIES:
        for seed in config.seeds:
            print(f"[Exp35A] {model_family} seed {seed}", flush=True)
            results.append(run_model_seed(
                model_family, int(seed), runtime, calibration_spectra,
                anchor_spectra, anchor_registry, output,
            ))

    paired = pd.concat([item["paired"] for item in results], ignore_index=True)
    clean = pd.concat([item["clean"] for item in results], ignore_index=True)
    checkpoint_registry = pd.DataFrame([item["checkpoint"] for item in results])
    predictions, performance = [], []
    for task in ("acquisition_vs_matched_state", "matched_vs_mismatched_state_field"):
        current_predictions, current_performance = classify_task(paired, task)
        predictions.append(current_predictions)
        performance.append(current_performance)
    predictions = pd.concat(predictions, ignore_index=True)
    performance = pd.concat(performance, ignore_index=True)
    clean_summary = summarize_clean(clean)
    physics = physics_summary(paired)
    redundancy = redundancy_summary(paired)
    evidence, adds = performance_evidence(performance)

    paired.to_csv(output / "paired_sample_scores.csv.gz", index=False, compression="gzip")
    clean.to_csv(output / "clean_anchor_scores.csv.gz", index=False, compression="gzip")
    checkpoint_registry.to_csv(output / "checkpoint_registry.csv", index=False)
    predictions.to_csv(output / "classification_predictions.csv.gz", index=False, compression="gzip")
    performance.to_csv(output / "classification_performance.csv", index=False)
    clean_summary.to_csv(output / "clean_score_summary.csv", index=False)
    physics.to_csv(output / "physical_response_summary.csv", index=False)
    redundancy.to_csv(output / "point_distribution_redundancy.csv", index=False)
    plot_results(performance, clean_summary, output)
    write_report(output, performance, clean_summary, physics, redundancy, evidence, adds)

    artifact_names = sorted(path.name for path in output.iterdir() if path.is_file() and path.name != "status.json")
    status = {
        "schema": SCHEMA,
        "status": "complete_five_seed_cross_decoder_residual_scorecard",
        "models": len(results), "paired_rows": len(paired), "clean_rows": len(clean),
        "formal_distribution_increment_gate": bool(adds), "evidence": evidence,
        "external_labels_read": False, "network_training": False,
        "artifact_hashes": {name: sha256(output / name) for name in artifact_names},
    }
    write_json(status_path, status)
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--calibration-per-source", type=int, default=128)
    parser.add_argument("--anchors-per-domain", type=int, default=6)
    parser.add_argument("--encoder-batch-size", type=int, default=32)
    parser.add_argument("--decoder-batch-size", type=int, default=128)
    args = parser.parse_args()
    config = Config(
        calibration_per_source=args.calibration_per_source,
        anchors_per_domain=args.anchors_per_domain,
        encoder_batch_size=args.encoder_batch_size,
        decoder_batch_size=args.decoder_batch_size,
    )
    print(json.dumps(run(config, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
