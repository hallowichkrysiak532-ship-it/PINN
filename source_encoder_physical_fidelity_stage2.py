"""Stage 2: nonlinear paired perturbations for encoder physical fidelity.

The experiment reruns five frozen Exp31A encoders and their paired
PROSPECT-PRO decoders.  It measures relative, local physical equivariance: a
known decoder-state change should be recovered by the encoder, while an
acquisition perturbation should not be silently explained as a biochemical
state change.  No target traits are loaded and no model is trained.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import warnings
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import torch
import torch.nn as nn
from scipy.optimize import nnls
from torch import exp, pow, square
from torchrtm.leaf.fresnel import tav
from torchrtm.leaf.prospect import plate_torch
from torchrtm.utils import exp1

import Encoder_VAE
from exp31f_physical_band_anchor import rehydrate_exp31e_parent
from source_controlled_fingerprint_stage1 import (
    COMPONENTS,
    REPRESENTATIONS,
    _aggregate_unit,
    _component_scores,
    _fingerprint_blocks,
    _load_models as load_frozen_copula_models,
    balanced_accuracy,
    normalize_rows,
    shifted_spectra,
)
from source_distribution_step1 import sha256


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output_source_signed_residual_distribution/encoder_physical_fidelity_stage2_v1"
EXP31A = ROOT / "experiment_v3_20260812/formal_24gb/exp31a_source_only_models_v1"
EXP31E = ROOT / "output_exp31e/exp31e_full_reproducibility/exp31e_current_state_jacobian_v1"
DATA_ROOT = ROOT / "prospectpro_datasets"
PINN_ROOT = ROOT / "pinn_data_submission"
SOURCE_SCALE_PATH = ROOT / "experiment_v3_20260724/exp20a_jacobian_geometry_v1/source_wavelength_scale.npy"

SEEDS = (11, 22, 33, 44, 55)
SAMPLES_PER_DOMAIN = 6
DEVELOPMENT_DOMAINS = ("CABO", "Lopex", "Angers", "IFGG", "UW")
EXTERNAL_DOMAINS = ("Bel", "FFT", "BNL", "japan", "NGEE_arctic", "NGEE_panama", "QGRAD")
ACQUISITION_FAMILIES = ("scale", "wavelength_shift", "noise")
STATE_FAMILIES = ("state_single_cw", "state_joint_matched", "state_joint_mismatched")
FAMILIES = (*ACQUISITION_FAMILIES, *STATE_FAMILIES)
TRAITS = ("N", "Cab", "Car", "Anth", "Brown", "Cw", "Prot", "CBC")
CW_INDEX = TRAITS.index("Cw")
# Keep float64 here: the frozen Exp31A registry normalized its pandas/NumPy
# labels with float64 bounds before converting the result to float32 tensors.
X_MIN = np.asarray([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
X_MAX = np.asarray([5.0, 200.0, 50.0, 40.0, 2.0, 0.06, 0.005, 0.05], dtype=np.float64)
STATE_SINGLE_DOSE = 0.02
STATE_JOINT_DOSE = 0.50
ACQUISITION_LEVELS = {"scale": 0.05, "wavelength_shift": 2.0, "noise": 0.005}
SOURCE_SPLIT_SEED = 20260812
EXPERIMENT_SEED = 20260907
EPS = 1e-10

TRAIT_ALIASES = {
    0: {"n"}, 1: {"cab", "chl", "chlorophyll"},
    2: {"car", "carotenoid"}, 3: {"anth", "ant", "anthocyanin"},
    4: {"brown", "cbrown", "cbr"}, 5: {"cw", "ewa", "water"},
    6: {"prot", "protein"}, 7: {"cbc", "cellulose"},
}


def write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def stable_seed(*parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**32 - 1)


def map_traits(frame: pd.DataFrame) -> np.ndarray:
    output = np.full((len(frame), 8), np.nan, dtype=np.float64)
    columns = {str(column).strip().lower(): column for column in frame.columns}
    for trait, aliases in TRAIT_ALIASES.items():
        for alias in aliases:
            if alias in columns:
                output[:, trait] = pd.to_numeric(frame[columns[alias]], errors="coerce").to_numpy()
                break
    return output


def trait_tensor(value: pd.DataFrame | np.ndarray) -> torch.Tensor:
    raw = map_traits(value) if isinstance(value, pd.DataFrame) else np.asarray(value)
    return torch.tensor((raw - X_MIN) / (X_MAX - X_MIN), dtype=torch.float32)


def spectrum_tensor(value: np.ndarray) -> torch.Tensor:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 2001 or not np.isfinite(array).all():
        raise ValueError(f"Expected finite spectra [N,2001], got {array.shape}")
    return torch.from_numpy(np.ascontiguousarray(array)).unsqueeze(1)


def spectrum_keys(value: np.ndarray, decimals: int = 6) -> np.ndarray:
    rounded = np.round(np.asarray(value, dtype=np.float64), decimals).astype(np.float32)
    return np.asarray([
        hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest() for row in rounded
    ])


def group_split(group_keys: Sequence[str], offset: int) -> tuple[np.ndarray, np.ndarray]:
    keys = np.asarray(group_keys).astype(str)
    unique = np.asarray(sorted(pd.unique(keys)))
    rng = np.random.default_rng(SOURCE_SPLIT_SEED + offset)
    shuffled = unique[rng.permutation(len(unique))]
    count = min(len(unique) - 1, max(1, int(round(len(unique) * 0.20))))
    validation = set(shuffled[:count])
    mask = np.asarray([key in validation for key in keys], dtype=bool)
    return ~mask, mask


def row_ids(count: int) -> np.ndarray:
    return np.asarray([f"row_{index:06d}" for index in range(count)])


def load_exp31_registries():
    """Reconstruct exact Exp31E source-validation and target-spectra inputs."""
    cabo = DATA_ROOT / "paper_corrected"
    cabo_x = pd.read_csv(cabo / "val_spectra.csv", index_col=0)
    cabo_y = pd.read_csv(cabo / "val_traits.csv", index_col=0)

    lopex_x_df = pd.read_csv(PINN_ROOT / "lopex_spectra.csv", index_col=0)
    lopex_y_df = pd.read_csv(PINN_ROOT / "lopex_traits.csv", index_col=0)
    lopex_x = lopex_x_df.to_numpy()[:, :-50]
    lopex_y = map_traits(lopex_y_df)
    _, lopex_val = group_split(spectrum_keys(lopex_x), 1)

    angers_x_df = pd.read_csv(PINN_ROOT / "angers_spectra.csv", index_col=0)
    angers_y_df = pd.read_csv(PINN_ROOT / "anger_traits.csv", index_col=0)
    angers_x = angers_x_df.to_numpy()[:, :-50]
    angers_y = map_traits(angers_y_df)
    _, angers_val = group_split(spectrum_keys(angers_x), 2)

    ifgg_x_df = pd.read_csv(PINN_ROOT / "ifgg_spectra.csv", index_col=0, sep=";")
    ifgg_y_df = pd.read_csv(PINN_ROOT / "ifgg_traitsv2.csv", index_col=0, sep=";").iloc[:, 1:]
    ifgg_y_df = ifgg_y_df.replace("#VALUE!", np.nan).apply(pd.to_numeric, errors="coerce")
    ifgg_x = ifgg_x_df.iloc[:, :2001].to_numpy()
    ifgg_y = map_traits(ifgg_y_df)
    _, ifgg_val = group_split(ifgg_x_df.index.astype(str), 3)

    uw_root = DATA_ROOT / "testing_cleaned_by_source/UW"
    uw_x_df = pd.read_csv(uw_root / "all_spectra.csv", index_col=0)
    uw_y_df = pd.read_csv(uw_root / "all_traits.csv", index_col=0)
    uw_ids = uw_x_df.index.intersection(uw_y_df.index, sort=False)
    uw_x_df, uw_y_df = uw_x_df.loc[uw_ids], uw_y_df.loc[uw_ids]
    uw_x, uw_y = uw_x_df.to_numpy(), map_traits(uw_y_df)
    _, uw_val = group_split(spectrum_keys(uw_x), 4)

    source_validation = {
        "CABO": (spectrum_tensor(cabo_x.to_numpy()), trait_tensor(cabo_y)),
        "Lopex": (spectrum_tensor(lopex_x[lopex_val]), trait_tensor(lopex_y[lopex_val])),
        "Angers": (spectrum_tensor(angers_x[angers_val]), trait_tensor(angers_y[angers_val])),
        "IFGG": (spectrum_tensor(ifgg_x[ifgg_val]), trait_tensor(ifgg_y[ifgg_val])),
        "UW": (spectrum_tensor(uw_x[uw_val]), trait_tensor(uw_y[uw_val])),
    }

    targets = {}
    bel = pd.read_csv(PINN_ROOT / "bel_spectra.csv", index_col=0, sep=";")
    targets["Bel"] = (spectrum_tensor(bel.iloc[:, 50:2051].to_numpy()), bel.index.astype(str).to_numpy())
    fft = pd.read_csv(PINN_ROOT / "fft_data.csv", index_col=0)
    targets["FFT"] = (spectrum_tensor(fft.to_numpy()[:, :-50]), row_ids(len(fft)))
    clean = DATA_ROOT / "testing_cleaned_by_source"
    for domain in ("BNL", "japan", "NGEE_arctic", "NGEE_panama", "QGRAD"):
        frame = pd.read_csv(clean / domain / "all_spectra.csv", index_col=0)
        targets[domain] = (spectrum_tensor(frame.to_numpy()), frame.index.astype(str).to_numpy())
    return source_validation, targets


def normalize_traits_torch(value, fitting: bool = True):
    tensor = value if torch.is_tensor(value) else torch.as_tensor(value)
    upper = torch.as_tensor(X_MAX, dtype=tensor.dtype, device=tensor.device)
    lower = torch.as_tensor(X_MIN, dtype=tensor.dtype, device=tensor.device)
    return (tensor - lower) / (upper - lower) if fitting else tensor * (upper - lower) + lower


class Decoder(nn.Module):
    """Exact Exp31A PROSPECT-PRO decoder architecture."""

    def __init__(self, ratio_w: float = 0.5):
        super().__init__()
        coefficient = pd.read_csv(PINN_ROOT / "PROSPECT_PRO_CoefMat.csv").to_numpy()
        self.ratio_w = nn.Parameter(torch.tensor(float(ratio_w)).clamp(0.0001, 1.0))
        self.register_buffer("alpha_angle", torch.tensor(40.0))
        self.register_buffer("coef_matrix", torch.tensor(coefficient[:, 1:], dtype=torch.float32))
        self.register_buffer("refractive_n", torch.tensor(coefficient[:, 1], dtype=torch.float32))
        self.output_size = 2001

    def forward(self, normalized_traits):
        refractive = self.refractive_n[: self.output_size]
        absorption = self.coef_matrix[:, 1:][: self.output_size, :]
        traits = normalize_traits_torch(normalized_traits, fitting=False)
        layers, concentrations = traits[:, 0], traits[:, 1:]
        optical = torch.div(concentrations.T, layers).T
        t12 = tav(self.alpha_angle, refractive)
        tav90n = tav(torch.tensor(90.0, device=refractive.device), refractive)
        t21 = tav90n / pow(refractive, 2)
        r12, r21 = 1 - t12, 1 - t21
        xp = t12 / tav90n
        yp = xp * (tav90n - 1) + 1 - t12
        k_pd = torch.matmul(optical, absorption.t())
        transmittance = (
            (1 - k_pd) * exp(-k_pd)
            + square(k_pd) * exp1(k_pd.detach().cpu()).to(k_pd.device).squeeze()
        )
        rho = plate_torch(transmittance, r12, t12, t21, r21, xp, yp, layers, print_both=False)
        return rho.unsqueeze(1) if rho.ndim == 2 else rho


def spaced_indices(count: int, keep: int) -> np.ndarray:
    """Deterministic coverage of the complete frozen domain ordering."""
    if count < 1 or keep < 1:
        raise ValueError("count and keep must be positive")
    if count <= keep:
        return np.arange(count, dtype=int)
    return np.rint(np.linspace(0, count - 1, keep)).astype(int)


def build_sample_registry(parent, samples_per_domain: int):
    spectra, rows = [], []
    for role, domains in (("development", parent.source_validation), ("external_test", parent.targets)):
        for domain in (DEVELOPMENT_DOMAINS if role == "development" else EXTERNAL_DOMAINS):
            current = domains[domain][0]
            ids = row_ids(len(current)) if role == "development" else np.asarray(domains[domain][1]).astype(str)
            indices = spaced_indices(len(current), samples_per_domain)
            spectra.append(current[indices])
            for index in indices:
                rows.append({
                    "dataset": domain,
                    "role": role,
                    "source_row_index": int(index),
                    "sample_id": str(ids[index]),
                })
    return torch.cat(spectra), pd.DataFrame(rows)


def robust_state_chart(state: np.ndarray, development: np.ndarray):
    values = np.asarray(state[development], dtype=np.float64)
    center = np.median(values, axis=0)
    scale = 1.4826 * np.median(np.abs(values - center), axis=0)
    scale = np.maximum(scale, 0.01)
    standardized = (values - center) / scale
    _, _, right = np.linalg.svd(standardized, full_matrices=False)
    direction_z = right[0]
    if direction_z[TRAITS.index("Cab")] < 0:
        direction_z = -direction_z
    direction_z /= max(float(np.linalg.norm(direction_z)), EPS)
    return center, scale, direction_z


def adaptive_state_target(state: np.ndarray, raw_delta: np.ndarray) -> np.ndarray:
    """Choose per sample between +/- a direction to minimize boundary clipping."""
    state = np.asarray(state, dtype=float)
    delta = np.broadcast_to(np.asarray(raw_delta, dtype=float), state.shape)
    plus_raw, minus_raw = state + delta, state - delta
    plus = np.clip(plus_raw, 0.0, 1.0)
    minus = np.clip(minus_raw, 0.0, 1.0)
    plus_loss = np.sum((plus_raw - plus) ** 2, axis=1)
    minus_loss = np.sum((minus_raw - minus) ** 2, axis=1)
    choose_plus = plus_loss <= minus_loss
    return np.where(choose_plus[:, None], plus, minus).astype(np.float32)


def project_components(jacobian: np.ndarray, value_w: np.ndarray, cutoff: float = 1e-4):
    """Project every whitened spectrum onto its sample-specific PP8 span."""
    jacobian = np.asarray(jacobian, dtype=np.float64)
    value_w = np.asarray(value_w, dtype=np.float64)
    tangent = np.zeros_like(value_w)
    ranks = np.zeros(len(value_w), dtype=int)
    for index, (matrix, vector) in enumerate(zip(jacobian, value_w)):
        left, singular, _ = np.linalg.svd(matrix, full_matrices=False)
        rank = int(np.sum(singular > cutoff * max(float(singular[0]), EPS)))
        ranks[index] = rank
        if rank:
            basis = left[:, :rank]
            tangent[index] = basis @ (basis.T @ vector)
    return tangent, value_w - tangent, ranks


def row_cosine(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    return np.sum(left * right, axis=1) / np.maximum(denominator, EPS)


def state_targets(parent, decoder, observed: np.ndarray, state: np.ndarray, scale: np.ndarray,
                  direction_z: np.ndarray, development: np.ndarray):
    base_decoded = parent._decode(decoder, state)
    single_delta = np.zeros(8, dtype=float)
    single_delta[CW_INDEX] = STATE_SINGLE_DOSE
    single_target = adaptive_state_target(state, single_delta)
    joint_target = adaptive_state_target(state, STATE_JOINT_DOSE * scale * direction_z)
    single_spectrum = np.clip(observed + parent._decode(decoder, single_target) - base_decoded, 0.0, 1.0)
    joint_spectrum = np.clip(observed + parent._decode(decoder, joint_target) - base_decoded, 0.0, 1.0)

    chart = (state - np.median(state[development], axis=0)) / scale
    train_chart = chart[development]
    distance2 = np.sum((chart[:, None] - train_chart[None]) ** 2, axis=2)
    donors = np.argmax(distance2, axis=1)
    donor_state = state[development][donors]
    donor_target = adaptive_state_target(donor_state, STATE_JOINT_DOSE * scale * direction_z)
    donor_delta = parent._decode(decoder, donor_target) - parent._decode(decoder, donor_state)
    mismatch_spectrum = np.clip(observed + donor_delta, 0.0, 1.0)
    return {
        "state_single_cw": (single_spectrum, single_target),
        "state_joint_matched": (joint_spectrum, joint_target),
        "state_joint_mismatched": (mismatch_spectrum, None),
    }


def acquisition_targets(observed: np.ndarray, seed: int):
    scale = np.clip(observed * (1.0 + ACQUISITION_LEVELS["scale"]), 0.0, 1.0)
    shifted = np.clip(shifted_spectra(observed, ACQUISITION_LEVELS["wavelength_shift"]), 0.0, 1.0)
    rng = np.random.default_rng(stable_seed(EXPERIMENT_SEED, seed, "noise"))
    noise = np.clip(observed + rng.normal(0.0, ACQUISITION_LEVELS["noise"], observed.shape), 0.0, 1.0)
    return {"scale": (scale, None), "wavelength_shift": (shifted, None), "noise": (noise, None)}


def physical_metrics(
    baseline: Mapping[str, np.ndarray], changed: Mapping[str, np.ndarray],
    target_state: np.ndarray | None, state_scale: np.ndarray,
) -> dict[str, np.ndarray]:
    input_delta = changed["observed"] - baseline["observed"]
    decoder_delta = changed["reconstructed"] - baseline["reconstructed"]
    residual_delta = changed["residual"] - baseline["residual"]
    input_norm = np.linalg.norm(input_delta, axis=1)
    state_delta_z = (changed["state"] - baseline["state"]) / state_scale
    output = {
        "input_delta_rms": np.sqrt(np.mean(input_delta**2, axis=1)),
        "decoder_delta_rms": np.sqrt(np.mean(decoder_delta**2, axis=1)),
        "residual_delta_rms": np.sqrt(np.mean(residual_delta**2, axis=1)),
        "decoder_response_cosine": row_cosine(input_delta, decoder_delta),
        "decoder_response_gain": np.sum(input_delta * decoder_delta, axis=1) / np.maximum(input_norm**2, EPS),
        "residual_change_ratio": np.linalg.norm(residual_delta, axis=1) / np.maximum(input_norm, EPS),
        "encoded_state_shift_z": np.linalg.norm(state_delta_z, axis=1),
    }
    if target_state is None:
        count = len(input_delta)
        output.update({
            "target_state_cosine": np.full(count, np.nan),
            "target_state_gain": np.full(count, np.nan),
            "target_state_relative_error": np.full(count, np.nan),
            "target_sign_correct": np.full(count, np.nan),
            "target_state_shift_z": np.full(count, np.nan),
        })
    else:
        target_delta_z = (np.asarray(target_state) - baseline["state"]) / state_scale
        target_norm2 = np.sum(target_delta_z**2, axis=1)
        output.update({
            "target_state_cosine": row_cosine(state_delta_z, target_delta_z),
            "target_state_gain": np.sum(state_delta_z * target_delta_z, axis=1) / np.maximum(target_norm2, EPS),
            "target_state_relative_error": np.linalg.norm(state_delta_z - target_delta_z, axis=1) / np.maximum(np.sqrt(target_norm2), EPS),
            "target_sign_correct": (np.sum(state_delta_z * target_delta_z, axis=1) > 0).astype(float),
            "target_state_shift_z": np.sqrt(target_norm2),
        })
    return output


def templates(vectors: np.ndarray, registry: pd.DataFrame, fit: np.ndarray):
    output = {}
    for family in FAMILIES:
        value = np.mean(vectors[fit & (registry.family.to_numpy() == family)], axis=0)
        output[family] = value / max(float(np.linalg.norm(value)), EPS)
    return output


def evaluate_fingerprints(vectors: np.ndarray, registry: pd.DataFrame, representation: str):
    truth = registry.family.to_numpy(str)
    role = registry.role.to_numpy(str)
    seed = registry.seed.to_numpy(int)
    dataset = registry.dataset.to_numpy(str)
    prediction = np.empty(len(registry), dtype="U64")
    similarity = np.full((len(registry), len(FAMILIES)), np.nan)
    for index in range(len(registry)):
        fit = (role == "development") & (seed != seed[index])
        # Canonical inference has five seeds.  This fallback exists only so a
        # one-seed smoke run can verify the nonlinear plumbing in isolation.
        if not np.any(fit):
            fit = role == "development"
        if role[index] == "development":
            fit &= dataset != dataset[index]
        current = templates(vectors, registry, fit)
        names = np.asarray(list(current))
        matrix = np.stack([current[name] for name in names])
        score = normalize_rows(vectors[index : index + 1]) @ normalize_rows(matrix).T
        prediction[index] = names[int(np.argmax(score))]
        similarity[index] = score[0]
    mechanism_truth = np.where(np.isin(truth, ACQUISITION_FAMILIES), "acquisition", "state")
    mechanism_prediction = np.where(np.isin(prediction, ACQUISITION_FAMILIES), "acquisition", "state")
    perf = []
    for current_role in ("development", "external_test"):
        for current_seed in ("pooled", *map(str, SEEDS)):
            mask = role == current_role
            if current_seed != "pooled":
                mask &= seed == int(current_seed)
            for task, y, p in (
                ("family_6way", truth, prediction),
                ("mechanism_binary", mechanism_truth, mechanism_prediction),
            ):
                perf.append({
                    "representation": representation, "role": current_role,
                    "seed": current_seed, "task": task, "rows": int(mask.sum()),
                    "balanced_accuracy": balanced_accuracy(y[mask], p[mask]),
                    "chance": 1 / len(FAMILIES) if task == "family_6way" else 0.5,
                })
    pred = registry.copy()
    pred["representation"] = representation
    pred["predicted_family"] = prediction
    pred["predicted_mechanism"] = mechanism_prediction
    pred["correct_family"] = prediction == truth
    pred["correct_mechanism"] = mechanism_prediction == mechanism_truth
    pred["top_similarity"] = np.max(similarity, axis=1)
    return pd.DataFrame(perf), pred


def observed_matching(vectors: np.ndarray, registry: pd.DataFrame,
                      observed_vectors: np.ndarray, observed_registry: pd.DataFrame):
    rows = []
    for index, item in observed_registry.iterrows():
        fit = (
            (registry.role.to_numpy() == "development")
            & (registry.seed.to_numpy(int) != int(item.seed))
        )
        if not np.any(fit):
            fit = registry.role.to_numpy() == "development"
        current = templates(vectors, registry, fit)
        dictionary = np.stack([current[family] for family in FAMILIES], axis=1)
        coefficient, residual = nnls(dictionary, observed_vectors[index])
        fitted = dictionary @ coefficient
        total = max(float(coefficient.sum()), EPS)
        coefficient /= total
        best = int(np.argmax(coefficient))
        rows.append({
            **item.to_dict(), "best_family": FAMILIES[best],
            "best_weight": float(coefficient[best]),
            "acquisition_weight": float(coefficient[: len(ACQUISITION_FAMILIES)].sum()),
            "state_weight": float(coefficient[len(ACQUISITION_FAMILIES) :].sum()),
            "fit_cosine": float(observed_vectors[index] @ fitted / max(np.linalg.norm(fitted), EPS)),
            "relative_residual_norm": float(residual / max(np.linalg.norm(observed_vectors[index]), EPS)),
        })
    return pd.DataFrame(rows)


def build_parent(device: torch.device):
    source_validation, targets = load_exp31_registries()
    return rehydrate_exp31e_parent(
        artifact_dir=EXP31E, exp31a_dir=EXP31A, device=device,
        encoder_factory=lambda: Encoder_VAE.StructuredEncoderV12d_TraitSMC(),
        decoder_factory=Decoder, source_validation_domains=source_validation,
        target_spectra=targets, decoder_batch_size=64,
    )


def run_seed(parent, seed: int, spectra: torch.Tensor, sample_registry: pd.DataFrame,
             source_scale: np.ndarray, copula_models):
    encoder, decoder, checkpoint = parent._load_models(seed)
    baseline = parent._base(encoder, decoder, spectra)
    development = sample_registry.role.to_numpy() == "development"
    _, state_scale, joint_direction = robust_state_chart(baseline["state"], development)
    jacobian0 = parent._jacobian(decoder, baseline["state"], 0.01)[:, :2000]
    residual0_w = baseline["residual"][:, :2000] / source_scale
    tangent0_w, normal0_w, rank0 = project_components(jacobian0 / source_scale[None, :, None], residual0_w)
    base_values = {"residual": residual0_w, "tangent": tangent0_w, "normal": normal0_w}
    base_scores = _component_scores(base_values, copula_models)

    targets = {}
    targets.update(acquisition_targets(baseline["observed"], seed))
    targets.update(state_targets(parent, decoder, baseline["observed"], baseline["state"],
                                 state_scale, joint_direction, development))
    sample_rows, registry_rows = [], []
    vector_rows = {name: [] for name in REPRESENTATIONS}

    for family in FAMILIES:
        candidate, target_state = targets[family]
        changed_tensor = spectrum_tensor(candidate)
        changed = parent._base(encoder, decoder, changed_tensor)
        jacobian1 = parent._jacobian(decoder, changed["state"], 0.01)[:, :2000]
        residual1_w = changed["residual"][:, :2000] / source_scale
        tangent1_w, normal1_w, rank1 = project_components(jacobian1 / source_scale[None, :, None], residual1_w)
        changed_values = {"residual": residual1_w, "tangent": tangent1_w, "normal": normal1_w}
        changed_scores = _component_scores(changed_values, copula_models)
        fingerprint = _fingerprint_blocks(base_scores, changed_scores)
        metric = physical_metrics(baseline, changed, target_state, state_scale)

        input_delta_w = (changed["observed"][:, :2000] - baseline["observed"][:, :2000]) / source_scale
        input_tangent, input_normal, _ = project_components(
            jacobian0 / source_scale[None, :, None], input_delta_w
        )
        residual_change_w = residual1_w - residual0_w
        _, residual_change_normal, _ = project_components(
            jacobian1 / source_scale[None, :, None], residual_change_w
        )
        input_energy = np.sum(input_delta_w**2, axis=1)
        residual_change_energy = np.sum(residual_change_w**2, axis=1)

        for index, item in sample_registry.iterrows():
            row = {
                "seed": seed, **item.to_dict(), "family": family,
                "mechanism": "acquisition" if family in ACQUISITION_FAMILIES else "state",
                "input_tangent_fraction": float(np.sum(input_tangent[index] ** 2) / max(input_energy[index], EPS)),
                "residual_change_normal_fraction": float(np.sum(residual_change_normal[index] ** 2) / max(residual_change_energy[index], EPS)),
                "baseline_rank": int(rank0[index]), "changed_rank": int(rank1[index]),
                "input_boundary_fraction": float(np.mean((candidate[index] <= 0.0) | (candidate[index] >= 1.0))),
            }
            row.update({name: float(value[index]) for name, value in metric.items()})
            for component in COMPONENTS:
                low = changed_scores[component]["eigenvalue"] < 1.0 - 1e-12
                before = np.maximum(-base_scores[component]["mode"][:, low], 0).sum(axis=1) / 80
                after = np.maximum(-changed_scores[component]["mode"][:, low], 0).sum(axis=1) / 80
                row[f"{component}_constraint_delta"] = float(np.log1p(after[index]) - np.log1p(before[index]))
            sample_rows.append(row)

        for dataset in (*DEVELOPMENT_DOMAINS, *EXTERNAL_DOMAINS):
            indices = np.flatnonzero(sample_registry.dataset.to_numpy() == dataset)
            for representation in REPRESENTATIONS:
                vector_rows[representation].append(_aggregate_unit(fingerprint[representation], indices))
            registry_rows.append({
                "seed": seed, "dataset": dataset,
                "role": "development" if dataset in DEVELOPMENT_DOMAINS else "external_test",
                "family": family,
                "mechanism": "acquisition" if family in ACQUISITION_FAMILIES else "state",
                "sample_count": int(len(indices)),
            })

    observed_vectors, observed_rows = [], []
    for dataset in (*DEVELOPMENT_DOMAINS, *EXTERNAL_DOMAINS):
        indices = np.flatnonzero(sample_registry.dataset.to_numpy() == dataset)
        parts = []
        for component in COMPONENTS:
            for value in (
                np.maximum(-base_scores[component]["mode"], 0.0),
                np.abs(base_scores[component]["band"]),
            ):
                aggregate = np.median(value[indices], axis=0)
                parts.append(aggregate / max(float(np.linalg.norm(aggregate)), EPS))
        vector = np.concatenate(parts) / math.sqrt(len(parts))
        observed_vectors.append(vector / max(float(np.linalg.norm(vector)), EPS))
        observed_rows.append({
            "seed": seed, "dataset": dataset,
            "role": "development" if dataset in DEVELOPMENT_DOMAINS else "external_test",
            "sample_count": int(len(indices)),
        })

    del encoder, decoder
    torch.cuda.empty_cache()
    return {
        "samples": pd.DataFrame(sample_rows), "registry": pd.DataFrame(registry_rows),
        "vectors": {name: np.stack(value).astype(np.float32) for name, value in vector_rows.items()},
        "observed_vectors": np.stack(observed_vectors).astype(np.float32),
        "observed_registry": pd.DataFrame(observed_rows), "checkpoint": checkpoint,
        "state_scale": state_scale, "joint_direction": joint_direction,
    }


def summarize_physics(samples: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "target_state_cosine", "target_state_gain", "target_state_relative_error",
        "target_sign_correct", "encoded_state_shift_z", "decoder_response_cosine",
        "decoder_response_gain", "residual_change_ratio", "input_tangent_fraction",
        "residual_change_normal_fraction", "input_boundary_fraction",
    ]
    rows = []
    for (role, family), part in samples.groupby(["role", "family"], sort=False):
        row = {"role": role, "family": family}
        for metric in metrics:
            values = part[metric].to_numpy(float)
            finite = values[np.isfinite(values)]
            row[metric] = float(np.median(finite)) if len(finite) else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def select_route(performance: pd.DataFrame, samples: pd.DataFrame, selected: str):
    row = performance[
        (performance.representation == selected) & (performance.role == "external_test")
        & (performance.seed == "pooled") & (performance.task == "mechanism_binary")
    ].iloc[0]
    per_seed = performance[
        (performance.representation == selected) & (performance.role == "external_test")
        & (performance.seed != "pooled") & (performance.task == "mechanism_binary")
    ]
    external = samples[samples.role == "external_test"]
    matched = external[external.family.isin(("state_single_cw", "state_joint_matched"))]
    joint_matched = external[external.family == "state_joint_matched"]
    mismatch = external[external.family == "state_joint_mismatched"]
    acquisition = external[external.family.isin(ACQUISITION_FAMILIES)]
    tracking = (
        float(matched.target_state_cosine.median()) >= 0.50
        and float(matched.target_sign_correct.mean()) >= 0.75
        and float(matched.target_state_relative_error.median()) <= 1.0
    )
    # Matched and mismatched joint arms use the same state direction.  Field
    # specificity is therefore a geometric normal-fraction comparison; the
    # residual magnitude is reported separately and is not assumed smaller.
    field_specificity = (
        float(mismatch.residual_change_normal_fraction.median())
        - float(joint_matched.residual_change_normal_fraction.median()) >= 0.05
    )
    separable = float(row.balanced_accuracy) >= 0.70 and int((per_seed.balanced_accuracy >= 0.70).sum()) >= 4
    state_reference = max(float(matched.encoded_state_shift_z.median()), EPS)
    acquisition_equivalent = float(acquisition.encoded_state_shift_z.median()) / state_reference
    confounded = acquisition_equivalent >= 0.50
    if tracking and field_specificity and separable:
        route = (
            "supports_relative_physical_tracking_but_acquisition_is_encoded_as_state"
            if confounded else "supports_relative_physical_tracking_and_acquisition_rejection"
        )
    elif separable:
        route = "nonlinear_fingerprints_separate_without_encoder_state_tracking"
    else:
        route = "encoder_relative_physical_fidelity_not_supported"
    evidence = {
        "external_binary_balanced_accuracy": float(row.balanced_accuracy),
        "external_seed_pass_count": int((per_seed.balanced_accuracy >= 0.70).sum()),
        "matched_state_target_cosine": float(matched.target_state_cosine.median()),
        "matched_state_sign_correct_fraction": float(matched.target_sign_correct.mean()),
        "matched_state_relative_error": float(matched.target_state_relative_error.median()),
        "state_single_cw_residual_change_ratio": float(
            external[external.family == "state_single_cw"].residual_change_ratio.median()
        ),
        "joint_matched_residual_change_ratio": float(joint_matched.residual_change_ratio.median()),
        "mismatched_state_residual_change_ratio": float(mismatch.residual_change_ratio.median()),
        "joint_matched_residual_normal_fraction": float(
            joint_matched.residual_change_normal_fraction.median()
        ),
        "mismatched_state_residual_normal_fraction": float(
            mismatch.residual_change_normal_fraction.median()
        ),
        "acquisition_state_shift_equivalent": acquisition_equivalent,
        "tracking_gate": bool(tracking), "field_specificity_gate": bool(field_specificity),
        "separability_gate": bool(separable), "acquisition_confounding": bool(confounded),
    }
    return route, evidence


def plot_results(performance, summary, matching, selected):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    current = performance[(performance.seed == "pooled") & (performance.task == "mechanism_binary")]
    x = np.arange(len(REPRESENTATIONS))
    for offset, role in enumerate(("development", "external_test")):
        values = [float(current[(current.representation == name) & (current.role == role)].balanced_accuracy.iloc[0]) for name in REPRESENTATIONS]
        axes[0].bar(x + (offset - .5) * .32, values, width=.32, label=role)
    axes[0].set_xticks(x, REPRESENTATIONS)
    axes[0].axhline(.5, color="black", linestyle="--", linewidth=1)
    axes[0].set_ylim(0, 1.05); axes[0].set_ylabel("Balanced accuracy")
    axes[0].set_title("A  Nonlinear mechanism separation", loc="left", fontweight="bold")
    axes[0].legend(frameon=False)

    ext = summary[summary.role == "external_test"].set_index("family")
    axes[1].barh(np.arange(len(FAMILIES)), [ext.loc[f, "encoded_state_shift_z"] for f in FAMILIES], color=["#4C78A8"]*3+["#E15759"]*3)
    axes[1].set_yticks(np.arange(len(FAMILIES)), FAMILIES)
    axes[1].set_xlabel("Median whitened encoder state shift")
    axes[1].set_title("B  Encoder response", loc="left", fontweight="bold")

    grouped = matching.groupby(["role", "dataset"], as_index=False).agg(
        fit_cosine=("fit_cosine", "median"), relative_residual_norm=("relative_residual_norm", "median")
    )
    grouped = grouped.sort_values(["role", "dataset"])
    pos = np.arange(len(grouped))
    axes[2].bar(pos - .18, grouped.fit_cosine, width=.36, label="fit cosine")
    axes[2].bar(pos + .18, grouped.relative_residual_norm, width=.36, label="unexplained norm")
    axes[2].set_xticks(pos, grouped.dataset, rotation=60, ha="right")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title("C  Real-domain dictionary coverage", loc="left", fontweight="bold")
    axes[2].legend(frameon=False)
    fig.suptitle(f"Stage-2 nonlinear encoder physical-fidelity audit (selected: {selected})", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUTPUT / "encoder_physical_fidelity_stage2.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_report(performance, summary, matching, selected, route, evidence):
    lines = [
        "# Stage-2 nonlinear encoder physical-fidelity audit", "",
        "Five frozen Exp31A encoder/decoder seeds were rerun on paired perturbations. This evaluates relative local equivariance around each encoder state; it does not establish absolute trait accuracy or causal labels for real domains.", "",
        "## Frozen fingerprint separation", "",
    ]
    for row in performance[(performance.seed == "pooled")].itertuples(index=False):
        lines.append(f"- {row.representation}/{row.task}/{row.role}: balanced accuracy {row.balanced_accuracy:.3f} (chance {row.chance:.3f}, n={row.rows}).")
    lines.extend(["", "## Encoder physics", ""])
    for row in summary.itertuples(index=False):
        lines.append(
            f"- {row.role}/{row.family}: state shift {row.encoded_state_shift_z:.3f}, "
            f"target cosine {row.target_state_cosine:.3f}, response cosine {row.decoder_response_cosine:.3f}, "
            f"residual-change ratio {row.residual_change_ratio:.3f}, input tangent fraction {row.input_tangent_fraction:.3f}."
        )
    lines.extend(["", "## Real-domain descriptive coverage", ""])
    grouped = matching.groupby(["role", "dataset"], as_index=False).agg(
        fit_cosine=("fit_cosine", "median"), relative_residual_norm=("relative_residual_norm", "median"),
        acquisition_weight=("acquisition_weight", "median"), state_weight=("state_weight", "median"),
    )
    for row in grouped.itertuples(index=False):
        lines.append(f"- {row.dataset}/{row.role}: fit cosine {row.fit_cosine:.3f}, unexplained norm {row.relative_residual_norm:.3f}, acquisition/state weight {row.acquisition_weight:.3f}/{row.state_weight:.3f}.")
    lines.extend(["", "## Decision", "", f"Selected representation: `{selected}`.", f"Frozen route: `{route}`.", "", "Gate evidence:", ""])
    lines.extend([f"- {key}: {value}" for key, value in evidence.items()])
    lines.extend(["", "Target traits were never loaded. Acquisition/state dictionary weights are similarities, not causal source labels."])
    (OUTPUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(samples_per_domain: int = SAMPLES_PER_DOMAIN, seeds: Sequence[int] = SEEDS,
        output: Path = OUTPUT):
    global OUTPUT
    OUTPUT = Path(output)
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        status = OUTPUT / "status.json"
        if status.is_file():
            return json.loads(status.read_text(encoding="utf-8"))
        raise RuntimeError(f"Refusing to overwrite nonempty output: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Stage 2 requires the existing CUDA PyTorch environment")
    device = torch.device("cuda:0")
    parent = build_parent(device)
    spectra, sample_registry = build_sample_registry(parent, samples_per_domain)
    source_scale = np.load(SOURCE_SCALE_PATH).astype(np.float64)
    copula_models = load_frozen_copula_models()
    results = []
    for seed in seeds:
        print(f"[stage2 seed {seed}] nonlinear paired inference", flush=True)
        results.append(run_seed(parent, int(seed), spectra, sample_registry, source_scale, copula_models))

    samples = pd.concat([item["samples"] for item in results], ignore_index=True)
    registry = pd.concat([item["registry"] for item in results], ignore_index=True)
    vectors = {name: np.concatenate([item["vectors"][name] for item in results]) for name in REPRESENTATIONS}
    observed_vectors = np.concatenate([item["observed_vectors"] for item in results])
    observed_registry = pd.concat([item["observed_registry"] for item in results], ignore_index=True)
    performance_parts, prediction_parts = [], []
    for representation in REPRESENTATIONS:
        perf, pred = evaluate_fingerprints(vectors[representation], registry, representation)
        performance_parts.append(perf); prediction_parts.append(pred)
    performance = pd.concat(performance_parts, ignore_index=True)
    predictions = pd.concat(prediction_parts, ignore_index=True)
    priority = {"combined": 0, "constraint": 1, "geometry": 2}
    selection = performance[(performance.role == "development") & (performance.seed == "pooled") & (performance.task == "mechanism_binary")].copy()
    selection["priority"] = selection.representation.map(priority)
    selected = str(selection.sort_values(["balanced_accuracy", "priority"], ascending=[False, True]).iloc[0].representation)
    matching = observed_matching(vectors["constraint"], registry, observed_vectors, observed_registry)
    summary = summarize_physics(samples)
    route, evidence = select_route(performance, samples, selected)

    samples.to_csv(OUTPUT / "paired_sample_metrics.csv.gz", index=False, compression="gzip")
    registry.to_csv(OUTPUT / "fingerprint_registry.csv", index=False)
    np.savez_compressed(OUTPUT / "fingerprint_bank.npz", **vectors)
    performance.to_csv(OUTPUT / "fingerprint_classification.csv", index=False)
    predictions.to_csv(OUTPUT / "fingerprint_predictions.csv", index=False)
    summary.to_csv(OUTPUT / "encoder_physics_summary.csv", index=False)
    matching.to_csv(OUTPUT / "observed_dictionary_matching.csv", index=False)
    pd.DataFrame([item["checkpoint"] for item in results]).to_csv(OUTPUT / "checkpoint_registry.csv", index=False)
    np.savez_compressed(
        OUTPUT / "state_chart_bank.npz", seeds=np.asarray(seeds, dtype=int),
        state_scale=np.stack([item["state_scale"] for item in results]),
        joint_direction=np.stack([item["joint_direction"] for item in results]),
    )
    manifest = {
        "experiment": "encoder_physical_fidelity_stage2_v1",
        "scope": "five-seed nonlinear paired local-equivariance audit",
        "seeds": list(map(int, seeds)), "samples_per_domain": int(samples_per_domain),
        "development_domains": list(DEVELOPMENT_DOMAINS), "external_domains": list(EXTERNAL_DOMAINS),
        "families": list(FAMILIES), "acquisition_levels": ACQUISITION_LEVELS,
        "state_single_cw_dose": STATE_SINGLE_DOSE, "state_joint_robust_sd_dose": STATE_JOINT_DOSE,
        "state_definition": "decoder-generated increment added to the same observed spectrum; mismatch uses a farthest-development-state decoder increment",
        "encoder_rerun": True, "decoder_rerun": True, "current_state_jacobian_rerun": True,
        "target_labels_read": False, "model_training": False, "source_specific_fit": False,
        "selection": "representation chosen only by held-seed-and-domain development mechanism balanced accuracy; combined/constraint/geometry tie priority",
        "test_used_for_selection": False,
        "route_thresholds": {"target_cosine": 0.50, "sign_correct": 0.75, "target_relative_error": 1.0, "joint_mismatch_minus_matched_normal_fraction": 0.05, "external_binary_bacc": 0.70, "passing_seeds": 4, "acquisition_state_shift_equivalent": 0.50},
        "input_sha256": {str(path): sha256(path) for path in (EXP31A / "five_seed_status.json", EXP31A / "protocol_manifest.json", EXP31E / "target_label_free_lock.json", SOURCE_SCALE_PATH)},
        "checkpoint_sha256": {str(seed): sha256(EXP31A / f"seed_{seed}/best.pt") for seed in seeds},
        "code_sha256": sha256(Path(__file__).resolve()),
        "software": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "device": torch.cuda.get_device_name(device),
    }
    write_json(OUTPUT / "protocol_manifest.json", manifest)
    write_report(performance, summary, matching, selected, route, evidence)
    plot_results(performance, summary, matching, selected)
    artifact_names = sorted(path.name for path in OUTPUT.iterdir() if path.name != "status.json")
    status = {
        "status": "complete_encoder_physical_fidelity_stage2", "route": route,
        "selected_representation": selected, "sample_count_per_seed": len(sample_registry),
        "paired_rows": len(samples), "fingerprints": len(registry), "evidence": evidence,
        "artifact_hashes": {name: sha256(OUTPUT / name) for name in artifact_names},
    }
    write_json(OUTPUT / "status.json", status)
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-per-domain", type=int, default=SAMPLES_PER_DOMAIN)
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if tuple(args.seeds) != SEEDS and Path(args.output).resolve() == OUTPUT.resolve():
        raise ValueError("Noncanonical seed subsets require a separate --output")
    print(json.dumps(run(args.samples_per_domain, args.seeds, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message=r"pkg_resources is deprecated as an API.*")
    main()
