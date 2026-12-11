"""Stage-1 local controlled fingerprints for frozen residual constraints.

This experiment is deliberately a first-order, no-training construct audit.
It joins cached Exp20A empirical residuals to cached Exp28B.1 spectra/states,
matches each observed state to a cached Exp20A PP-Jacobian anchor, and applies
six acquisition probes plus three PP-state response-field probes.  Every
increment is decomposed at the same local Jacobian and passed through the
unchanged pooled-train ECDF and shared 80-band Gaussian copula.

The experiment does *not* rerun the encoder or nonlinear decoder.  Its state
arms are local Jacobian response probes, not biochemical interventions or a
claim that a counterfactual spectrum remains exactly on the nonlinear PP
manifold.  Validation and external domains never alter templates, doses,
features, thresholds, or route selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path
from typing import Iterable, Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy import stats
from scipy.optimize import nnls

from source_distribution_step1 import ROOT, sha256, write_json
from source_shared_copula_transfer import (
    COMPONENTS,
    DIMENSION,
    EXTERNAL_TEST,
    TRAIN,
    VALIDATION,
    blocks,
    transform_frozen,
)


EXP20A = ROOT / "experiment_v3_20260724/exp20a_jacobian_geometry_v1"
EXP28B1 = ROOT / "experiment_v3_20260724/exp28b1_observed_residual_relation_feasibility_v1"
TRANSFER = ROOT / "output_source_signed_residual_distribution/shared_transfer_v1"
PARENT = ROOT / "output_source_signed_residual_distribution/constraint_nuisance_state_v1"
OUTPUT = ROOT / "output_source_signed_residual_distribution/controlled_fingerprint_stage1_v1"

PRIMARY_TRAITS = ("N", "Cab", "Car", "Cw", "Prot", "CBC")
PRIMARY_INDICES = np.array([0, 1, 2, 5, 6, 7], dtype=int)
DOSE_SCALE = np.array(
    [0.04070036858320236, 0.0882146880030632, 0.05278054624795914,
     0.04532884806394577, 0.05524931475520134, 0.049614597111940384],
    dtype=float,
)
DOSE_LEVELS = (0.25, 0.5, 1.0)
ACQUISITION_LEVELS: Mapping[str, tuple[float, float, float]] = {
    "scale": (0.02, 0.05, 0.10),
    "offset": (0.0025, 0.005, 0.010),
    "tilt": (0.005, 0.010, 0.020),
    "wavelength_shift": (1.0, 2.0, 4.0),
    "noise": (0.0025, 0.005, 0.010),
    "smooth": (3.0, 5.0, 9.0),
}
STATE_FAMILIES = (
    "state_single_trait",
    "state_joint_matched",
    "state_joint_mismatched",
)
FAMILIES = (*ACQUISITION_LEVELS, *STATE_FAMILIES)
REPRESENTATIONS = ("geometry", "constraint", "combined")
EPS = 1e-12
SEED = 20260906


def role_for_dataset(dataset: str) -> str:
    if dataset in TRAIN:
        return "train"
    if dataset in VALIDATION:
        return "validation"
    if dataset in EXTERNAL_TEST:
        return "external_test"
    raise ValueError(f"Unregistered dataset: {dataset}")


def stable_seed(*parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**32 - 1)


def normalize_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), EPS)


def project_increment(jacobian_w: np.ndarray, delta_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project paired increments onto cached local PP tangent spans."""
    jacobian_w = np.asarray(jacobian_w, dtype=float)
    delta_w = np.asarray(delta_w, dtype=float)
    if jacobian_w.ndim != 3 or jacobian_w.shape[:2] != delta_w.shape:
        raise ValueError("Projection requires [N,W,P] Jacobians and [N,W] increments.")
    tangent = np.empty_like(delta_w)
    for index, (jacobian, delta) in enumerate(zip(jacobian_w, delta_w)):
        basis, singular, _ = np.linalg.svd(jacobian, full_matrices=False)
        rank = int(np.sum(singular > 1e-3 * max(float(singular[0]), EPS)))
        tangent[index] = basis[:, :rank] @ (basis[:, :rank].T @ delta) if rank else 0.0
    return tangent, delta_w - tangent


def project_basis(basis: np.ndarray, delta_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project with precomputed orthonormal sample-specific tangent bases."""
    basis = np.asarray(basis, dtype=float)
    delta_w = np.asarray(delta_w, dtype=float)
    if basis.ndim != 3 or basis.shape[:2] != delta_w.shape:
        raise ValueError("Basis projection requires [N,W,R] and [N,W].")
    tangent = np.einsum("nwr,nr->nw", basis, np.einsum("nwr,nw->nr", basis, delta_w))
    return tangent, delta_w - tangent


def shifted_spectra(spectra: np.ndarray, shift_nm: float) -> np.ndarray:
    """Linear-interpolation wavelength shift on the 400--2399 nm grid."""
    spectra = np.asarray(spectra, dtype=float)
    wavelength = np.arange(spectra.shape[1], dtype=float)
    query = np.clip(wavelength - float(shift_nm), wavelength[0], wavelength[-1])
    return np.stack([np.interp(query, wavelength, row) for row in spectra])


def moving_average(spectra: np.ndarray, width: int) -> np.ndarray:
    width = int(width)
    if width < 1 or width % 2 != 1:
        raise ValueError("Smoothing width must be a positive odd integer.")
    pad = width // 2
    padded = np.pad(np.asarray(spectra, dtype=float), ((0, 0), (pad, pad)), mode="edge")
    cumulative = np.cumsum(padded, axis=1)
    cumulative = np.pad(cumulative, ((0, 0), (1, 0)), mode="constant")
    return (cumulative[:, width:] - cumulative[:, :-width]) / width


def acquisition_delta(
    spectra: np.ndarray,
    family: str,
    level: float,
    variant: str,
    *,
    seed: int,
) -> np.ndarray:
    """Return an unscaled reflectance-space acquisition increment."""
    spectra = np.asarray(spectra, dtype=float)
    sign = -1.0 if variant == "minus" else 1.0
    coordinate = np.linspace(-1.0, 1.0, spectra.shape[1])
    if family == "scale":
        return sign * float(level) * spectra
    if family == "offset":
        return sign * float(level) * np.ones_like(spectra)
    if family == "tilt":
        return sign * float(level) * np.broadcast_to(coordinate, spectra.shape)
    if family == "wavelength_shift":
        return shifted_spectra(spectra, sign * float(level)) - spectra
    if family == "noise":
        rng = np.random.default_rng(seed)
        return float(level) * rng.normal(size=spectra.shape)
    if family == "smooth":
        return moving_average(spectra, int(round(level))) - spectra
    raise KeyError(f"Unknown acquisition family: {family}")


def low_mode_attribution(z: np.ndarray, correlation: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return all-mode slots and exact lambda<1 symmetric band allocation."""
    z = np.asarray(z, dtype=float)
    eigenvalue, eigenvector = np.linalg.eigh(np.asarray(correlation, dtype=float))
    order = np.argsort(-np.abs(eigenvalue - 1.0), kind="stable")
    eigenvalue, eigenvector = eigenvalue[order], eigenvector[:, order]
    projection = z @ eigenvector
    mode = (
        -0.5 * np.log(eigenvalue)[None]
        - 0.5 * (1.0 / eigenvalue - 1.0)[None] * projection**2
    )
    low = eigenvalue < 1.0 - 1e-12
    mode_low = np.zeros_like(mode)
    mode_low[:, low] = mode[:, low]
    vectors = eigenvector[:, low]
    values = eigenvalue[low]
    inverse_low = (vectors * (1.0 / values - 1.0)[None]) @ vectors.T
    log_diagonal_low = (vectors**2) @ np.log(values)
    band_low = -0.5 * log_diagonal_low[None] - 0.5 * z * (z @ inverse_low)
    error = np.max(np.abs(mode_low.sum(axis=1) - band_low.sum(axis=1)))
    tolerance = 2e-9 * max(1.0, float(np.max(np.abs(mode_low.sum(axis=1)))))
    if error > tolerance:
        raise RuntimeError("Low-mode band allocation does not reconstruct low modes.")
    return mode_low, band_low, eigenvalue


def _join_cached_banks() -> dict[str, np.ndarray]:
    """Exact one-to-one join on (dataset, source row), retaining frozen roles."""
    with np.load(EXP20A / "empirical_normal_bank.npz", allow_pickle=False) as empirical:
        e_dataset = empirical["dataset"].astype(str)
        e_index = empirical["sample_index"].astype(int)
        e_residual = empirical["residual_whitened"].astype(float)
        e_normal = empirical["normal_whitened"].astype(float)
    with np.load(EXP28B1 / "observed_state_bank.npz", allow_pickle=False) as state:
        s_dataset = state["domain"].astype(str)
        s_index = state["source_row_index"].astype(int)
        spectra = state["spectra"].astype(float)
        mu = state["mu"].astype(float)
    state_lookup = {(d, int(i)): row for row, (d, i) in enumerate(zip(s_dataset, s_index))}
    if len(state_lookup) != len(s_dataset):
        raise RuntimeError("Exp28B.1 state join keys are not unique.")
    rows = [row for row, key in enumerate(zip(e_dataset, e_index)) if key in state_lookup]
    state_rows = [state_lookup[(e_dataset[row], int(e_index[row]))] for row in rows]
    if len(rows) != 326:
        raise RuntimeError(f"Expected the frozen 326-row intersection, got {len(rows)}.")
    dataset = e_dataset[rows]
    return {
        "dataset": dataset,
        "role": np.array([role_for_dataset(value) for value in dataset]),
        "source_row_index": e_index[rows],
        "spectra": spectra[state_rows],
        "mu": mu[state_rows],
        "residual": e_residual[rows],
        "tangent": e_residual[rows] - e_normal[rows],
        "normal": e_normal[rows],
    }


def _matched_geometry(mu: np.ndarray, roles: np.ndarray) -> dict[str, np.ndarray]:
    with np.load(EXP20A / "pp_jacobian_bank.npz", allow_pickle=False) as bank:
        theta = bank["theta"].astype(float)
        jacobian = bank["jacobian"].astype(float)
    train = mu[np.asarray(roles) == "train"]
    center = np.median(train[:, PRIMARY_INDICES], axis=0)
    scale = 1.4826 * np.median(np.abs(train[:, PRIMARY_INDICES] - center), axis=0)
    scale = np.maximum(scale, 1e-3)
    left = (mu[:, PRIMARY_INDICES] - center) / scale
    right = (theta[:, PRIMARY_INDICES] - center) / scale
    distance2 = np.sum((left[:, None] - right[None]) ** 2, axis=2)
    nearest = np.argmin(distance2, axis=1)
    farthest = np.argmax(distance2, axis=1)
    source_scale = np.load(EXP20A / "source_wavelength_scale.npy").astype(float)
    jacobian_w = jacobian[nearest] / source_scale[None, :, None]
    basis = np.empty_like(jacobian_w)
    rank = np.empty(len(jacobian_w), dtype=int)
    for index, value in enumerate(jacobian_w):
        left, singular, _ = np.linalg.svd(value, full_matrices=False)
        rank[index] = int(np.sum(singular > 1e-3 * max(float(singular[0]), EPS)))
        basis[index] = 0.0
        basis[index, :, :rank[index]] = left[:, :rank[index]]
    return {
        "theta": theta,
        "nearest": nearest,
        "farthest": farthest,
        "jacobian_w": jacobian_w,
        "mismatch_jacobian_w": jacobian[farthest] / source_scale[None, :, None],
        "tangent_basis": basis,
        "effective_rank": rank,
        "source_scale": source_scale,
        "nearest_distance": np.sqrt(distance2[np.arange(len(mu)), nearest]),
        "farthest_distance": np.sqrt(distance2[np.arange(len(mu)), farthest]),
    }


def _joint_direction(mu: np.ndarray, roles: np.ndarray) -> np.ndarray:
    values = mu[roles == "train"][:, PRIMARY_INDICES]
    standardized = (values - np.mean(values, axis=0)) / np.maximum(np.std(values, axis=0), 1e-4)
    _, _, vectors = np.linalg.svd(standardized, full_matrices=False)
    direction = vectors[0]
    if direction[PRIMARY_TRAITS.index("Cab")] < 0:
        direction = -direction
    direction /= np.linalg.norm(direction)
    return direction


def _component_scores(values: np.ndarray, models: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, dict[str, np.ndarray]]:
    output: dict[str, dict[str, np.ndarray]] = {}
    for component in COMPONENTS:
        block = blocks(values[component])
        z, _ = transform_frozen(block, models[component]["ecdf"])
        mode, band, eigenvalue = low_mode_attribution(z, models[component]["correlation"])
        output[component] = {"block": block, "z": z, "mode": mode, "band": band, "eigenvalue": eigenvalue}
    return output


def _load_models() -> dict[str, dict[str, np.ndarray]]:
    output: dict[str, dict[str, np.ndarray]] = {}
    with np.load(TRANSFER / "frozen_shared_models.npz", allow_pickle=False) as frozen:
        for component in COMPONENTS:
            output[component] = {
                "ecdf": frozen[f"{component}__pooled_train_sorted_ecdf"].astype(float),
                "correlation": frozen[f"{component}__shared_correlation"].astype(float),
            }
    return output


def _variants(family: str) -> tuple[str, ...]:
    if family == "noise":
        return ("draw_1", "draw_2")
    if family == "smooth":
        return ("symmetric",)
    return ("minus", "plus")


def _target_energy(jacobian_w: np.ndarray, dose: float) -> np.ndarray:
    energy = []
    for local, trait_index in enumerate(PRIMARY_INDICES):
        energy.append(np.linalg.norm(jacobian_w[:, :, trait_index] * (dose * DOSE_SCALE[local]), axis=1))
    return np.median(np.stack(energy, axis=1), axis=1)


def energy_match(delta_w: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norm = np.linalg.norm(delta_w, axis=1)
    matched = delta_w * (target / np.maximum(norm, EPS))[:, None]
    error = np.abs(np.linalg.norm(matched, axis=1) - target) / np.maximum(target, EPS)
    return matched, error


def _fingerprint_blocks(
    baseline: Mapping[str, Mapping[str, np.ndarray]],
    changed: Mapping[str, Mapping[str, np.ndarray]],
) -> dict[str, list[np.ndarray]]:
    geometry, constraint = [], []
    for component in COMPONENTS:
        geometry.append(np.abs(changed[component]["block"] - baseline[component]["block"]))
        constraint.append(np.abs(changed[component]["mode"] - baseline[component]["mode"]))
        constraint.append(np.abs(changed[component]["band"] - baseline[component]["band"]))
    return {"geometry": geometry, "constraint": constraint, "combined": [*geometry, *constraint]}


def _aggregate_unit(block_values: list[np.ndarray], indices: np.ndarray) -> np.ndarray:
    parts = []
    for value in block_values:
        aggregate = np.median(value[indices], axis=0)
        parts.append(aggregate / max(float(np.linalg.norm(aggregate)), EPS))
    combined = np.concatenate(parts) / math.sqrt(len(parts))
    return combined / max(float(np.linalg.norm(combined)), EPS)


def _counterfactual_rows() -> Iterable[dict[str, object]]:
    for family, levels in ACQUISITION_LEVELS.items():
        for dose_index, level in enumerate(levels):
            for variant in _variants(family):
                yield {
                    "mechanism": "acquisition",
                    "family": family,
                    "subfamily": family,
                    "dose_index": dose_index,
                    "dose_multiplier": DOSE_LEVELS[dose_index],
                    "level": level,
                    "variant": variant,
                }
    for dose_index, dose in enumerate(DOSE_LEVELS):
        for trait in PRIMARY_TRAITS:
            for variant in ("minus", "plus"):
                yield {
                    "mechanism": "state",
                    "family": "state_single_trait",
                    "subfamily": trait,
                    "dose_index": dose_index,
                    "dose_multiplier": dose,
                    "level": dose * DOSE_SCALE[PRIMARY_TRAITS.index(trait)],
                    "variant": variant,
                }
        for family in ("state_joint_matched", "state_joint_mismatched"):
            for variant in ("minus", "plus"):
                yield {
                    "mechanism": "state",
                    "family": family,
                    "subfamily": family,
                    "dose_index": dose_index,
                    "dose_multiplier": dose,
                    "level": dose,
                    "variant": variant,
                }


def build_controlled_bank() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], dict[str, object]]:
    joined = _join_cached_banks()
    geometry = _matched_geometry(joined["mu"], joined["role"])
    models = _load_models()
    baseline_values = {component: joined[component] for component in COMPONENTS}
    baseline = _component_scores(baseline_values, models)
    joint = _joint_direction(joined["mu"], joined["role"])
    datasets = tuple((*TRAIN, *VALIDATION, *EXTERNAL_TEST))
    source_scale = geometry["source_scale"]

    fingerprint_parts: dict[tuple[str, str, str], list[np.ndarray]] = {}
    arm_rows: list[dict[str, object]] = []
    sample_rows: list[dict[str, object]] = []

    for arm_index, arm in enumerate(_counterfactual_rows()):
        family = str(arm["family"])
        variant = str(arm["variant"])
        dose = float(arm["dose_multiplier"])
        sign = -1.0 if variant == "minus" else 1.0
        target = _target_energy(geometry["jacobian_w"], dose)
        if arm["mechanism"] == "acquisition":
            raw = acquisition_delta(
                joined["spectra"], family, float(arm["level"]), variant,
                seed=stable_seed(SEED, family, arm["dose_index"], variant),
            )
            delta_w, match_error = energy_match(raw / source_scale[None], target)
        elif family == "state_single_trait":
            trait = str(arm["subfamily"])
            index = PRIMARY_INDICES[PRIMARY_TRAITS.index(trait)]
            raw_w = sign * geometry["jacobian_w"][:, :, index] * float(arm["level"])
            delta_w, match_error = energy_match(raw_w, target)
        else:
            direction8 = np.zeros(8, dtype=float)
            direction8[PRIMARY_INDICES] = joint * DOSE_SCALE * dose * sign
            field = (
                geometry["jacobian_w"] if family == "state_joint_matched"
                else geometry["mismatch_jacobian_w"]
            )
            raw_w = np.einsum("nwp,p->nw", field, direction8)
            delta_w, match_error = energy_match(raw_w, target)

        delta_tangent, delta_normal = project_basis(geometry["tangent_basis"], delta_w)
        changed_values = {
            "residual": joined["residual"] + delta_w,
            "tangent": joined["tangent"] + delta_tangent,
            "normal": joined["normal"] + delta_normal,
        }
        changed = _component_scores(changed_values, models)
        blocks_by_representation = _fingerprint_blocks(baseline, changed)
        for representation, values in blocks_by_representation.items():
            fingerprint_parts[(family, representation, f"arm_{arm_index}")] = values

        total2 = np.sum(delta_w**2, axis=1)
        tangent2 = np.sum(delta_tangent**2, axis=1)
        eta_tangent = tangent2 / np.maximum(total2, EPS)
        raw_reflectance = delta_w * source_scale[None]
        candidate = joined["spectra"] + raw_reflectance
        outside = np.mean((candidate < 0.0) | (candidate > 1.0), axis=1)
        arm_id = f"{family}|{arm['subfamily']}|{arm['dose_index']}|{variant}"
        for index in range(len(joined["dataset"])):
            row = {
                "arm_id": arm_id,
                **arm,
                "dataset": joined["dataset"][index],
                "role": joined["role"][index],
                "source_row_index": int(joined["source_row_index"][index]),
                "target_energy": float(target[index]),
                "actual_energy": float(np.linalg.norm(delta_w[index])),
                "energy_match_relative_error": float(match_error[index]),
                "eta_tangent": float(eta_tangent[index]),
                "eta_normal": float(1.0 - eta_tangent[index]),
                "outside_reflectance_fraction": float(outside[index]),
            }
            for component in COMPONENTS:
                low = changed[component]["eigenvalue"] < 1.0 - 1e-12
                before_penalty = np.maximum(-baseline[component]["mode"][:, low], 0).sum(axis=1) / DIMENSION
                after_penalty = np.maximum(-changed[component]["mode"][:, low], 0).sum(axis=1) / DIMENSION
                row[f"{component}_constraint_delta"] = float(
                    np.log1p(after_penalty[index]) - np.log1p(before_penalty[index])
                )
                row[f"{component}_fingerprint_l2"] = float(np.linalg.norm(
                    changed[component]["mode"][index] - baseline[component]["mode"][index]
                ))
            sample_rows.append(row)

        for dataset in datasets:
            index = np.flatnonzero(joined["dataset"] == dataset)
            arm_rows.append({
                "arm_id": arm_id,
                **arm,
                "dataset": dataset,
                "role": role_for_dataset(dataset),
                "sample_count": int(len(index)),
                "median_eta_tangent": float(np.median(eta_tangent[index])),
                "median_eta_normal": float(np.median(1.0 - eta_tangent[index])),
                "median_energy_match_error": float(np.median(match_error[index])),
                "median_outside_reflectance_fraction": float(np.median(outside[index])),
                **{
                    f"median_{component}_constraint_delta": float(np.median([
                        item[f"{component}_constraint_delta"]
                        for item in sample_rows[-len(joined["dataset"]):]
                        if item["dataset"] == dataset
                    ]))
                    for component in COMPONENTS
                },
            })

    sample_table = pd.DataFrame(sample_rows)
    arm_table = pd.DataFrame(arm_rows)

    vectors: dict[str, list[np.ndarray]] = {name: [] for name in REPRESENTATIONS}
    registry_rows: list[dict[str, object]] = []
    for dataset in datasets:
        dataset_index = np.flatnonzero(joined["dataset"] == dataset)
        for family in FAMILIES:
            matching_arms = [
                (key, values) for key, values in fingerprint_parts.items()
                if key[0] == family
            ]
            for representation in REPRESENTATIONS:
                groups = [values for (key, values) in matching_arms if key[1] == representation]
                merged = [np.concatenate([group[block] for group in groups], axis=0) for block in range(len(groups[0]))]
                repeated_index = np.concatenate([
                    dataset_index + repeat * len(joined["dataset"]) for repeat in range(len(groups))
                ])
                vector = _aggregate_unit(merged, repeated_index)
                vectors[representation].append(vector.astype(np.float32))
            registry_rows.append({
                "dataset": dataset,
                "role": role_for_dataset(dataset),
                "family": family,
                "mechanism": "acquisition" if family in ACQUISITION_LEVELS else "state",
            })
    registry = pd.DataFrame(registry_rows)
    vector_bank = {name: np.stack(value) for name, value in vectors.items()}
    context = {
        "joined": joined,
        "baseline": baseline,
        "geometry": geometry,
        "models": models,
        "joint_direction": joint,
    }
    return sample_table, arm_table, {**vector_bank}, {"registry": registry, **context}


def _templates(vectors: np.ndarray, registry: pd.DataFrame, train_mask: np.ndarray) -> dict[str, np.ndarray]:
    templates = {}
    for family in FAMILIES:
        value = np.mean(vectors[train_mask & (registry.family.to_numpy() == family)], axis=0)
        templates[family] = value / max(float(np.linalg.norm(value)), EPS)
    return templates


def _predict(vectors: np.ndarray, templates: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    families = np.array(list(templates))
    matrix = np.stack([templates[name] for name in families])
    similarity = normalize_rows(vectors) @ normalize_rows(matrix).T
    return families[np.argmax(similarity, axis=1)], similarity


def balanced_accuracy(truth: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.mean([
        np.mean(prediction[truth == label] == label) for label in np.unique(truth)
    ]))


def evaluate_representation(vectors: np.ndarray, registry: pd.DataFrame, representation: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, predictions = [], []
    truth_family = registry.family.to_numpy(str)
    truth_binary = registry.mechanism.to_numpy(str)
    roles = registry.role.to_numpy(str)
    datasets = registry.dataset.to_numpy(str)
    prediction_family = np.empty(len(registry), dtype="U64")
    similarity_all = np.full((len(registry), len(FAMILIES)), np.nan)
    for dataset in TRAIN:
        test = datasets == dataset
        fit = (roles == "train") & ~test
        template = _templates(vectors, registry, fit)
        prediction_family[test], similarity_all[test] = _predict(vectors[test], template)
    fit = roles == "train"
    frozen = _templates(vectors, registry, fit)
    for role in ("validation", "external_test"):
        test = roles == role
        prediction_family[test], similarity_all[test] = _predict(vectors[test], frozen)
    prediction_binary = np.where(np.isin(prediction_family, list(ACQUISITION_LEVELS)), "acquisition", "state")
    for role in ("train", "validation", "external_test"):
        mask = roles == role
        rows.extend([
            {
                "representation": representation,
                "role": role,
                "task": "family_9way",
                "rows": int(mask.sum()),
                "accuracy": float(np.mean(prediction_family[mask] == truth_family[mask])),
                "balanced_accuracy": balanced_accuracy(truth_family[mask], prediction_family[mask]),
                "chance_balanced_accuracy": 1.0 / len(FAMILIES),
            },
            {
                "representation": representation,
                "role": role,
                "task": "mechanism_binary",
                "rows": int(mask.sum()),
                "accuracy": float(np.mean(prediction_binary[mask] == truth_binary[mask])),
                "balanced_accuracy": balanced_accuracy(truth_binary[mask], prediction_binary[mask]),
                "chance_balanced_accuracy": 0.5,
            },
        ])
    for index, item in registry.iterrows():
        order = np.argsort(-similarity_all[index])
        predictions.append({
            **item.to_dict(),
            "representation": representation,
            "predicted_family": prediction_family[index],
            "predicted_mechanism": prediction_binary[index],
            "correct_family": bool(prediction_family[index] == truth_family[index]),
            "correct_mechanism": bool(prediction_binary[index] == truth_binary[index]),
            "top_similarity": float(similarity_all[index, order[0]]),
            "second_similarity": float(similarity_all[index, order[1]]),
            "similarity_margin": float(similarity_all[index, order[0]] - similarity_all[index, order[1]]),
        })
    return pd.DataFrame(rows), pd.DataFrame(predictions)


def cosine_stability(vectors: np.ndarray, registry: pd.DataFrame, representation: str) -> pd.DataFrame:
    unit = normalize_rows(vectors)
    rows = []
    for role in ("train", "validation", "external_test"):
        mask = registry.role.to_numpy() == role
        index = np.flatnonzero(mask)
        same, different = [], []
        for left_pos, left in enumerate(index):
            for right in index[left_pos + 1:]:
                if registry.iloc[left].dataset == registry.iloc[right].dataset:
                    continue
                target = same if registry.iloc[left].family == registry.iloc[right].family else different
                target.append(float(unit[left] @ unit[right]))
        rows.append({
            "representation": representation,
            "role": role,
            "same_family_median_cosine": float(np.median(same)),
            "different_family_median_cosine": float(np.median(different)),
            "same_minus_different": float(np.median(same) - np.median(different)),
            "same_pairs": len(same),
            "different_pairs": len(different),
        })
    return pd.DataFrame(rows)


def dose_monotonicity(sample_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_columns = ["dataset", "family", "subfamily", "variant"]
    for key, part in sample_table.groupby(group_columns, sort=False):
        summary = part.groupby("dose_multiplier", as_index=False).agg(
            residual=("residual_fingerprint_l2", "median"),
            tangent=("tangent_fingerprint_l2", "median"),
            normal=("normal_fingerprint_l2", "median"),
        )
        row = dict(zip(group_columns, key))
        row["role"] = role_for_dataset(str(row["dataset"]))
        for component in COMPONENTS:
            value = summary[component].to_numpy(float)
            row[f"{component}_dose_spearman"] = (
                float(stats.spearmanr(summary.dose_multiplier, value).statistic)
                if np.ptp(value) > 1e-14 else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def observed_dictionary_matching(
    vectors: np.ndarray,
    registry: pd.DataFrame,
    context: Mapping[str, object],
    representation: str,
) -> pd.DataFrame:
    """Descriptive train-template NNLS matching of unperturbed domain patterns."""
    if representation != "constraint":
        raise ValueError("Observed matching is defined in constraint attribution space.")
    templates = _templates(vectors, registry, registry.role.to_numpy() == "train")
    dictionary = np.stack([templates[family] for family in FAMILIES], axis=1)
    joined = context["joined"]
    baseline = context["baseline"]
    rows = []
    for dataset in (*TRAIN, *VALIDATION, *EXTERNAL_TEST):
        index = np.flatnonzero(joined["dataset"] == dataset)
        parts = []
        for component in COMPONENTS:
            mode = np.maximum(-baseline[component]["mode"][index], 0.0)
            band = np.abs(baseline[component]["band"][index])
            for value in (mode, band):
                aggregate = np.median(value, axis=0)
                parts.append(aggregate / max(float(np.linalg.norm(aggregate)), EPS))
        observed = np.concatenate(parts) / math.sqrt(len(parts))
        coefficient, residual_norm = nnls(dictionary, observed)
        fitted = dictionary @ coefficient
        total = float(coefficient.sum())
        normalized = coefficient / max(total, EPS)
        best = int(np.argmax(normalized))
        acquisition_weight = float(np.clip(normalized[:len(ACQUISITION_LEVELS)].sum(), 0.0, 1.0))
        rows.append({
            "dataset": dataset,
            "role": role_for_dataset(dataset),
            "sample_count": int(len(index)),
            "best_family": FAMILIES[best],
            "best_weight": float(normalized[best]),
            "acquisition_weight": acquisition_weight,
            "state_weight": float(np.clip(1.0 - acquisition_weight, 0.0, 1.0)),
            "relative_residual_norm": residual_norm / max(float(np.linalg.norm(observed)), EPS),
            "cosine_fitted": float(observed @ fitted / max(np.linalg.norm(observed) * np.linalg.norm(fitted), EPS)),
            **{f"weight_{family}": float(normalized[position]) for position, family in enumerate(FAMILIES)},
        })
    return pd.DataFrame(rows)


def _write_report(
    selection: pd.DataFrame,
    predictions: pd.DataFrame,
    stability: pd.DataFrame,
    arm_table: pd.DataFrame,
    dose: pd.DataFrame,
    matching: pd.DataFrame,
    route: str,
    selected: str,
    geometry: Mapping[str, np.ndarray],
) -> None:
    lines = [
        "# Stage-1 local controlled residual-constraint fingerprints",
        "",
        "This is a cached-Jacobian first-order construct audit. It does not rerun the encoder/decoder and does not identify real acquisition causes or biochemical states.",
        "",
        "## Frozen classification",
        "",
    ]
    for row in selection.itertuples(index=False):
        lines.append(
            f"- {row.representation}/{row.task}/{row.role}: balanced accuracy {row.balanced_accuracy:.3f} "
            f"(chance {row.chance_balanced_accuracy:.3f}, n={row.rows})."
        )
    lines.extend(["", "## Cross-source cosine stability", ""])
    for row in stability[stability.representation == selected].itertuples(index=False):
        lines.append(
            f"- {row.role}: same-family {row.same_family_median_cosine:.3f}, different-family "
            f"{row.different_family_median_cosine:.3f}, advantage {row.same_minus_different:+.3f}."
        )
    constraint_external = predictions[
        (predictions.representation == "constraint")
        & (predictions.role == "external_test")
        & (~predictions.correct_mechanism.astype(bool))
    ]
    state_to_acquisition = int(np.sum(
        (constraint_external.mechanism == "state")
        & (constraint_external.predicted_mechanism == "acquisition")
    ))
    lines.extend([
        "",
        "Constraint-only confusion guardrail:",
        "",
        f"- {len(constraint_external)} external binary errors; {state_to_acquisition} are state-to-acquisition errors.",
        "- The constraint representation alone is not a state-identity classifier; local state-field mismatch can resemble scale/noise constraint violation.",
        "",
        "Cached-anchor approximation:",
        "",
        f"- nearest-anchor robust distance median {np.median(geometry['nearest_distance']):.3f}, "
        f"95th percentile {np.quantile(geometry['nearest_distance'], .95):.3f}, max {np.max(geometry['nearest_distance']):.3f}; "
        f"{len(np.unique(geometry['nearest']))} of 128 cached anchors are used.",
        "- These distances require a nonlinear sample-state Jacobian rerun before mechanism attribution.",
    ])
    lines.extend(["", "## Geometry and dose", ""])
    summary = arm_table.groupby(["mechanism", "family"], as_index=False).agg(
        eta_tangent=("median_eta_tangent", "median"),
        outside=("median_outside_reflectance_fraction", "median"),
        energy_error=("median_energy_match_error", "median"),
    )
    for row in summary.itertuples(index=False):
        lines.append(
            f"- {row.family}: median tangent fraction {row.eta_tangent:.3f}, "
            f"outside-reflectance fraction {row.outside:.4f}, energy-match error {row.energy_error:.2e}."
        )
    dose_summary = dose.groupby("family")[[f"{c}_dose_spearman" for c in COMPONENTS]].median()
    lines.extend(["", "Median dose Spearman by family:", "", dose_summary.to_markdown(), ""])
    lines.extend(["## Descriptive matching to real domains", ""])
    for row in matching.itertuples(index=False):
        lines.append(
            f"- {row.dataset}/{row.role}: best {row.best_family} ({row.best_weight:.3f}); "
            f"acquisition/state weights {row.acquisition_weight:.3f}/{row.state_weight:.3f}; "
            f"fit cosine {row.cosine_fitted:.3f}."
        )
    lines.extend([
        "",
        "## Decision",
        "",
        f"Selected train-only representation: `{selected}`.",
        f"Frozen route: `{route}`.",
        "",
        "The acquisition/state weights are similarities to synthetic local response fingerprints. They are not causal labels. A nonlinear frozen encoder/decoder rerun is required before physical attribution.",
    ])
    (OUTPUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot(selection: pd.DataFrame, arm_table: pd.DataFrame, matching: pd.DataFrame, selected: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)
    binary = selection[(selection.task == "mechanism_binary")]
    x = np.arange(len(REPRESENTATIONS))
    width = 0.24
    colors = {"train": "#4C78A8", "validation": "#F58518", "external_test": "#B279A2"}
    for offset, role in enumerate(("train", "validation", "external_test")):
        value = binary[binary.role == role].set_index("representation").reindex(REPRESENTATIONS)
        axes[0].bar(x + (offset - 1) * width, value.balanced_accuracy, width, label=role, color=colors[role])
    axes[0].axhline(0.5, color="black", linestyle="--", linewidth=1)
    axes[0].set_xticks(x, REPRESENTATIONS, rotation=20)
    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("Balanced accuracy")
    axes[0].set_title("A  Acquisition vs state", loc="left", fontweight="bold")
    axes[0].legend(frameon=False)

    geometry = arm_table.groupby("family", as_index=False).median(numeric_only=True).set_index("family").reindex(FAMILIES)
    axes[1].barh(np.arange(len(FAMILIES)), geometry.median_eta_tangent, color=["#59A14F"] * 6 + ["#E15759"] * 3)
    axes[1].set_yticks(np.arange(len(FAMILIES)), [value.replace("state_", "S:").replace("wavelength_", "") for value in FAMILIES])
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("Median tangent energy fraction")
    axes[1].set_title("B  Local Jacobian geometry", loc="left", fontweight="bold")

    role_order = pd.Categorical(
        matching.role, categories=["train", "validation", "external_test"], ordered=True
    )
    order = matching.assign(_role_order=role_order).sort_values(
        ["_role_order", "dataset"]
    ).reset_index(drop=True)
    position = np.arange(len(order))
    axes[2].bar(position, order.acquisition_weight, color="#4C78A8", label="acquisition")
    axes[2].bar(position, order.state_weight, bottom=order.acquisition_weight, color="#E15759", alpha=0.75, label="state")
    axes[2].set_xticks(position, order.dataset, rotation=60, ha="right")
    axes[2].set_ylim(0, 1)
    axes[2].set_ylabel("NNLS normalized weight")
    axes[2].set_title("C  Real-domain descriptive match", loc="left", fontweight="bold")
    axes[2].legend(frameon=False)
    fig.suptitle(f"Stage-1 controlled fingerprints (train-selected: {selected})", fontsize=15, fontweight="bold")
    fig.savefig(OUTPUT / "controlled_fingerprint_stage1.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def run() -> dict[str, object]:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        status_path = OUTPUT / "status.json"
        if status_path.exists():
            return json.loads(status_path.read_text(encoding="utf-8"))
        raise RuntimeError(f"Refusing to overwrite nonempty output directory: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sample_table, arm_table, vectors, context = build_controlled_bank()
    registry = context["registry"]
    performance_parts, prediction_parts, stability_parts = [], [], []
    for representation in REPRESENTATIONS:
        performance, prediction = evaluate_representation(vectors[representation], registry, representation)
        performance_parts.append(performance)
        prediction_parts.append(prediction)
        stability_parts.append(cosine_stability(vectors[representation], registry, representation))
    performance = pd.concat(performance_parts, ignore_index=True)
    prediction = pd.concat(prediction_parts, ignore_index=True)
    stability = pd.concat(stability_parts, ignore_index=True)
    train_binary = performance[(performance.role == "train") & (performance.task == "mechanism_binary")]
    selection_priority = {"combined": 0, "constraint": 1, "geometry": 2}
    train_binary = train_binary.assign(
        selection_priority=train_binary.representation.map(selection_priority)
    )
    selected = str(train_binary.sort_values(
        ["balanced_accuracy", "selection_priority"], ascending=[False, True]
    ).iloc[0].representation)
    selected_rows = performance[(performance.representation == selected) & (performance.task == "mechanism_binary")].set_index("role")
    train_pass = selected_rows.loc["train", "balanced_accuracy"] >= 0.75
    validation_pass = selected_rows.loc["validation", "balanced_accuracy"] >= 0.70
    external_pass = selected_rows.loc["external_test", "balanced_accuracy"] >= 0.70
    stability_external = stability[(stability.representation == selected) & (stability.role == "external_test")].iloc[0]
    if train_pass and validation_pass and external_pass and stability_external.same_minus_different > 0:
        route = "supports_cross_source_local_first_order_probe_separability"
    elif train_pass and validation_pass:
        route = "local_fingerprints_separate_in_development_but_not_external"
    else:
        route = "local_acquisition_state_fingerprints_not_reliably_separable"
    dose = dose_monotonicity(sample_table)
    matching = observed_dictionary_matching(vectors["constraint"], registry, context, "constraint")

    sample_table.to_csv(OUTPUT / "controlled_sample_scores.csv.gz", index=False, compression="gzip")
    arm_table.to_csv(OUTPUT / "controlled_arm_summary.csv", index=False)
    registry.to_csv(OUTPUT / "fingerprint_registry.csv", index=False)
    np.savez_compressed(OUTPUT / "fingerprint_bank.npz", **vectors)
    performance.to_csv(OUTPUT / "fingerprint_classification.csv", index=False)
    prediction.to_csv(OUTPUT / "fingerprint_predictions.csv", index=False)
    stability.to_csv(OUTPUT / "fingerprint_cosine_stability.csv", index=False)
    dose.to_csv(OUTPUT / "dose_monotonicity.csv", index=False)
    matching.to_csv(OUTPUT / "observed_dictionary_matching.csv", index=False)
    np.savez_compressed(
        OUTPUT / "geometry_registry.npz",
        dataset=context["joined"]["dataset"],
        source_row_index=context["joined"]["source_row_index"],
        nearest_anchor=context["geometry"]["nearest"],
        farthest_anchor=context["geometry"]["farthest"],
        nearest_distance=context["geometry"]["nearest_distance"],
        farthest_distance=context["geometry"]["farthest_distance"],
        joint_direction=context["joint_direction"],
    )
    manifest = {
        "experiment": "controlled_fingerprint_stage1_v1",
        "scope": "cached-Jacobian local first-order construct audit",
        "families": list(FAMILIES),
        "acquisition_levels": {key: list(value) for key, value in ACQUISITION_LEVELS.items()},
        "state_dose_multipliers": list(DOSE_LEVELS),
        "state_dose_scale": dict(zip(PRIMARY_TRAITS, DOSE_SCALE.tolist())),
        "state_arms": {
            "state_single_trait": "matched local Jacobian column, six primary traits",
            "state_joint_matched": "train-state PC1 transported through nearest cached Jacobian",
            "state_joint_mismatched": "same PC1 transported through farthest cached Jacobian and assessed at nearest span",
        },
        "energy_matching": "per sample/dose to median six-primary-trait local Jacobian energy",
        "frozen_roles": {"train": list(TRAIN), "validation": list(VALIDATION), "external_test": list(EXTERNAL_TEST)},
        "representation_selection": "maximum train leave-one-source-out binary balanced accuracy; predeclared combined/constraint/geometry tie priority",
        "route_thresholds": {"train_binary_bacc": 0.75, "validation_binary_bacc": 0.70, "external_binary_bacc": 0.70},
        "encoder_rerun": False,
        "decoder_rerun": False,
        "nonlinear_state_counterfactual": False,
        "target_labels_read": False,
        "test_used_for_selection": False,
        "source_specific_fit": False,
        "input_sha256": {
            str(path): sha256(path) for path in (
                EXP20A / "empirical_normal_bank.npz",
                EXP20A / "pp_jacobian_bank.npz",
                EXP20A / "source_wavelength_scale.npy",
                EXP28B1 / "observed_state_bank.npz",
                TRANSFER / "frozen_shared_models.npz",
                PARENT / "status.json",
            )
        },
        "code_sha256": {str(Path(__file__).resolve()): sha256(Path(__file__).resolve())},
        "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
    }
    write_json(OUTPUT / "protocol_manifest.json", manifest)
    _write_report(
        performance, prediction, stability, arm_table, dose, matching, route,
        selected, context["geometry"],
    )
    _plot(performance, arm_table, matching, selected)
    artifact_names = sorted(path.name for path in OUTPUT.iterdir() if path.name != "status.json")
    status = {
        "status": "complete_controlled_fingerprint_stage1",
        "route": route,
        "selected_representation": selected,
        "joined_samples": int(len(context["joined"]["dataset"])),
        "controlled_sample_rows": int(len(sample_table)),
        "domain_family_fingerprints": int(len(registry)),
        "artifact_hashes": {name: sha256(OUTPUT / name) for name in artifact_names},
    }
    write_json(OUTPUT / "status.json", status)
    return status


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    print(json.dumps(run(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
