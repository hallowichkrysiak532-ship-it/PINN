"""Exp31F: frozen physical-band localization audit for closure residuals.

Exp31F is a terminal, no-retraining follow-up to Exp31E.  It asks two
separate questions and keeps them separate in the artifacts:

1. Do the previously registered PROSPECT-PRO physical windows localize the
   corresponding local decoder response better than wrong-trait,
   wavelength-shifted, and equal-width random windows?
2. Once target labels are still hidden, do residual features localized by
   those windows add risk-prediction value beyond covariate/uncertainty
   features and the full-spectrum signed closure residual?

The sensitivity-matched random arm is selected from equal-width random masks
using only the local decoder Jacobian.  It therefore controls for the amount
of PROSPECT-PRO sensitivity covered by a mask.  It never uses observed
residual energy or target labels to construct a control.

This module deliberately makes no claim that a localized residual was caused
by a single trait.  A positive result supports a PROSPECT-PRO-relative risk
diagnostic; a negative result terminates the physical-band-anchor route.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import gc
import hashlib
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from exp31e_current_state_jacobian import (
    EPS,
    PRIMARY_TRAITS,
    TRAITS,
    Exp31ECurrentStateJacobian,
    Exp31EConfig,
    _jsonable,
    _sha256,
    _tensor_sha256,
)


SCHEMA = "exp31f_frozen_physical_band_anchor_v1"
OUTPUT_NAME = "exp31f_physical_band_anchor_v1"

# These are the ten hard windows frozen in Exp28A.1 and reused in Exp30A.
# All endpoints are inclusive and align with the 25 nm D_res grouping.
REGISTERED_WINDOWS: tuple[tuple[str, int, int, tuple[str, ...]], ...] = (
    ("blue_pigment", 400, 499, ("Cab", "Car")),
    ("cab_green", 500, 599, ("Cab",)),
    ("cab_red", 600, 699, ("Cab",)),
    ("red_edge_structure", 700, 799, ("N", "Cab")),
    ("nir_structure", 800, 1099, ("N",)),
    ("water_1200", 1100, 1299, ("Cw",)),
    ("water_1450", 1300, 1599, ("Cw",)),
    ("water_1900", 1750, 2049, ("Cw",)),
    ("protein_2150", 2125, 2174, ("Prot",)),
    ("cbc_swir", 2025, 2349, ("CBC",)),
)

MODEL_NAMES = (
    "M0_covariate",
    "M1_covariate_signed_dres",
    "M2_physical_anchor",
    "M3_wrong_trait_anchor",
    "M4_shifted_anchor",
    "M5_equal_width_random",
    "M6_sensitivity_matched_random",
)
COMPARATORS = (
    "M1_covariate_signed_dres",
    "M3_wrong_trait_anchor",
    "M4_shifted_anchor",
    "M5_equal_width_random",
    "M6_sensitivity_matched_random",
)


def rehydrate_exp31e_parent(
    *,
    artifact_dir: str | Path,
    exp31a_dir: str | Path,
    device: torch.device,
    encoder_factory: Any,
    decoder_factory: Any,
    source_validation_domains: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    target_spectra: Mapping[str, tuple[torch.Tensor, Sequence[str]]],
    decoder_batch_size: int | None = None,
) -> Exp31ECurrentStateJacobian:
    """Rehydrate a downloaded Exp31E E1 artifact without rewriting its lock.

    Exp31E's original manifest intentionally records absolute cloud paths.
    Calling its normal constructor after downloading the artifact to Windows
    would therefore reject the new path.  This helper verifies every frozen
    artifact hash, all supplied spectrum/label registries, target IDs, and the
    local Exp31A checkpoint hashes, then creates an inference-only parent shell.
    Only ``decoder_batch_size`` may differ from the frozen configuration; it is
    a runtime memory setting and does not change sample selection or equations.
    """
    directory = Path(artifact_dir).expanduser().resolve()
    checkpoint_root = Path(exp31a_dir).expanduser().resolve()
    manifest_path = directory / "protocol_manifest.json"
    lock_path = directory / "target_label_free_lock.json"
    if not manifest_path.is_file() or not lock_path.is_file():
        raise FileNotFoundError(
            "Downloaded Exp31E directory must contain protocol_manifest.json "
            "and target_label_free_lock.json"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "exp31e_continuous_current_state_jacobian_v1":
        raise RuntimeError("Unexpected downloaded Exp31E schema")
    frozen_config = Exp31EConfig(**manifest["config"])
    runtime_config = frozen_config
    if decoder_batch_size is not None:
        if int(decoder_batch_size) < 1:
            raise ValueError("decoder_batch_size must be positive")
        runtime_config = replace(
            frozen_config, decoder_batch_size=int(decoder_batch_size)
        )

    source = Exp31ECurrentStateJacobian._clean_source(source_validation_domains)
    targets = Exp31ECurrentStateJacobian._clean_targets(target_spectra)
    expected_source = manifest.get("source_validation", {})
    if set(source) != set(expected_source):
        raise RuntimeError("Local source-validation domains differ from Exp31E manifest")
    for name, (spectra, labels) in source.items():
        expected = expected_source[name]
        if _tensor_sha256(spectra) != expected.get("spectra_sha256"):
            raise RuntimeError(f"Local source-validation spectra hash mismatch: {name}")
        if _tensor_sha256(labels) != expected.get("labels_sha256"):
            raise RuntimeError(f"Local source-validation labels hash mismatch: {name}")

    expected_targets = manifest.get("target_spectra", {})
    if set(targets) != set(expected_targets):
        raise RuntimeError("Local target domains differ from Exp31E manifest")
    for name, (spectra, sample_ids) in targets.items():
        expected = expected_targets[name]
        if _tensor_sha256(spectra) != expected.get("spectra_sha256"):
            raise RuntimeError(f"Local target spectra hash mismatch: {name}")
        id_hash = hashlib.sha256("\n".join(sample_ids).encode()).hexdigest()
        if id_hash != expected.get("sample_id_sha256"):
            raise RuntimeError(f"Local target sample-ID hash mismatch: {name}")

    for seed in frozen_config.seeds:
        local_checkpoint = checkpoint_root / f"seed_{seed}" / "best.pt"
        archived_info = directory / "seed_cache" / f"seed_{seed}" / "checkpoint.json"
        if not local_checkpoint.is_file() or not archived_info.is_file():
            raise FileNotFoundError(
                f"Missing local Exp31A checkpoint or Exp31E seed record for seed {seed}"
            )
        expected_hash = json.loads(
            archived_info.read_text(encoding="utf-8")
        ).get("checkpoint_sha256")
        if _sha256(local_checkpoint) != expected_hash:
            raise RuntimeError(f"Local Exp31A checkpoint hash mismatch: seed {seed}")

    parent = object.__new__(Exp31ECurrentStateJacobian)
    parent.output_dir = directory
    parent.seed_dir = directory / "seed_cache"
    parent.sample_dir = directory / "target_sample_features"
    parent.postlabel_dir = directory / "postlabel"
    parent.manifest_path = manifest_path
    parent.lock_path = lock_path
    parent.status_path = directory / "label_free_status.json"
    parent.target_prediction_path = directory / "target_risk_predictions.csv.gz"
    parent.exp31a_dir = checkpoint_root
    parent.device = device
    parent.encoder_factory = encoder_factory
    parent.decoder_factory = decoder_factory
    parent.config = runtime_config
    parent.source_validation = source
    parent.targets = targets
    parent._verify_lock()
    return parent


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(dict(payload)), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _safe_spearman(
    left: Sequence[float], right: Sequence[float], *, minimum: int = 5
) -> float:
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < int(minimum) or np.ptp(x[keep]) <= EPS or np.ptp(y[keep]) <= EPS:
        return math.nan
    return float(spearmanr(x[keep], y[keep]).statistic)


def _finite_matrix(
    value: np.ndarray, medians: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(value, dtype=np.float64)
    if medians is None:
        finite = np.where(np.isfinite(matrix), matrix, np.nan)
        medians = np.nanmedian(finite, axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
    output = np.where(np.isfinite(matrix), matrix, medians[None])
    return output, np.asarray(medians, dtype=np.float64)


def registered_trait_masks() -> dict[str, np.ndarray]:
    """Return frozen primary-trait masks on 80 non-overlapping 25 nm bins."""
    masks = {trait: np.zeros(80, dtype=bool) for trait in PRIMARY_TRAITS}
    for _, start, end, traits in REGISTERED_WINDOWS:
        if (start - 400) % 25 or (end + 1 - 400) % 25:
            raise RuntimeError("Registered physical windows must align to 25 nm bins")
        first = (start - 400) // 25
        last = (end + 1 - 400) // 25
        for trait in traits:
            masks[trait][first:last] = True
    if any(not mask.any() for mask in masks.values()):
        raise RuntimeError("Every primary trait requires physical support")
    return masks


def _mask_runs(mask: np.ndarray) -> tuple[int, ...]:
    value = np.asarray(mask, dtype=bool)
    padded = np.r_[False, value, False].astype(np.int8)
    starts = np.flatnonzero(np.diff(padded) == 1)
    ends = np.flatnonzero(np.diff(padded) == -1)
    return tuple(int(end - start) for start, end in zip(starts, ends))


def random_equal_width_masks(
    physical: np.ndarray,
    *,
    count: int,
    seed: int,
    maximum_jaccard: float = 0.10,
) -> np.ndarray:
    """Generate masks preserving the physical mask's contiguous run widths."""
    if count < 1:
        raise ValueError("count must be positive")
    physical = np.asarray(physical, dtype=bool)
    widths = _mask_runs(physical)
    if not widths:
        raise ValueError("physical mask is empty")
    rng = np.random.default_rng(int(seed))
    output: list[np.ndarray] = []
    seen: set[bytes] = set()
    attempts = 0
    while len(output) < count and attempts < count * 20_000:
        attempts += 1
        candidate = np.zeros_like(physical)
        valid = True
        for width in rng.permutation(widths):
            starts = rng.permutation(len(candidate) - int(width) + 1)
            placed = False
            for start in starts:
                stop = int(start) + int(width)
                guard_start = max(0, int(start) - 1)
                guard_stop = min(len(candidate), stop + 1)
                if not candidate[guard_start:guard_stop].any():
                    candidate[int(start):stop] = True
                    placed = True
                    break
            if not placed:
                valid = False
                break
        if not valid or int(candidate.sum()) != int(physical.sum()):
            continue
        union = int(np.logical_or(candidate, physical).sum())
        overlap = int(np.logical_and(candidate, physical).sum())
        if overlap / max(union, 1) > maximum_jaccard:
            continue
        key = candidate.tobytes()
        if key in seen:
            continue
        seen.add(key)
        output.append(candidate)
    if len(output) != count:
        raise RuntimeError(
            f"Could generate only {len(output)}/{count} equal-width masks"
        )
    return np.stack(output)


def shifted_masks(mask: np.ndarray, offsets: Sequence[int]) -> np.ndarray:
    physical = np.asarray(mask, dtype=bool)
    output = []
    for offset in offsets:
        if int(offset) == 0:
            raise ValueError("A shifted control cannot use zero offset")
        output.append(np.roll(physical, int(offset)))
    return np.stack(output)


def _binned_products(
    residual_scaled: np.ndarray, jacobian_scaled: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sum(r^2), sum(J^2), and sum(rJ) in 80 x 25 nm bins."""
    residual = np.asarray(residual_scaled, dtype=np.float32)[:, :2000]
    jacobian = np.asarray(jacobian_scaled, dtype=np.float32)[:, :2000]
    if residual.ndim != 2 or residual.shape[1] != 2000:
        raise ValueError(f"Invalid residual shape: {residual.shape}")
    if jacobian.shape != residual.shape:
        raise ValueError(f"Invalid Jacobian column shape: {jacobian.shape}")
    r = residual.reshape(len(residual), 80, 25)
    j = jacobian.reshape(len(jacobian), 80, 25)
    return (
        np.sum(r * r, axis=2, dtype=np.float64),
        np.sum(j * j, axis=2, dtype=np.float64),
        np.sum(r * j, axis=2, dtype=np.float64),
    )


def mask_metrics(
    residual_energy: np.ndarray,
    jacobian_energy: np.ndarray,
    residual_jacobian: np.ndarray,
    masks: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute mask-local residual enrichment, alignment, and J support."""
    r2 = np.asarray(residual_energy, dtype=np.float64)
    j2 = np.asarray(jacobian_energy, dtype=np.float64)
    rj = np.asarray(residual_jacobian, dtype=np.float64)
    support = np.atleast_2d(np.asarray(masks, dtype=np.float64))
    if r2.shape != j2.shape or r2.shape != rj.shape or r2.shape[1] != 80:
        raise ValueError("Binned products must all have shape [N,80]")
    if support.shape[1] != 80:
        raise ValueError("Masks must have 80 bins")
    widths = support.sum(axis=1) * 25.0
    if np.any(widths <= 0):
        raise ValueError("Masks may not be empty")
    r_mass = r2 @ support.T
    j_mass = j2 @ support.T
    rj_mass = rj @ support.T
    full_r_mean = r2.sum(axis=1, keepdims=True) / 2000.0
    local_r_mean = r_mass / widths[None]
    enrichment = np.log(
        (local_r_mean + 1e-12) / (full_r_mean + 1e-12)
    )
    alignment = rj_mass / np.sqrt(np.maximum(r_mass * j_mass, 1e-24))
    j_support = j_mass / np.maximum(j2.sum(axis=1, keepdims=True), 1e-24)
    return {
        "energy": enrichment.astype(np.float32),
        "alignment": alignment.astype(np.float32),
        "jsupport": j_support.astype(np.float32),
        "jmass": j_mass.astype(np.float64),
    }


@dataclass(frozen=True)
class Exp31FConfig:
    random_mask_count: int = 32
    sensitivity_mask_count: int = 56
    shifted_bin_offsets: tuple[int, ...] = (-12, -6, 6, 12)
    maximum_random_physical_jaccard: float = 0.10
    maximum_sensitivity_physical_jaccard: float = 0.75
    physical_batch_size: int = 192
    ridge_alpha: float = 10.0
    error_floor: float = 1e-4
    minimum_source_labels: int = 30
    minimum_source_domains: int = 2
    minimum_target_labels: int = 30
    minimum_supported_traits: int = 2
    positive_domain_fraction_gate: float = 0.60
    construct_positive_unit_fraction_gate: float = 0.60
    sensitivity_log_mass_error_gate: float = 0.10
    bootstrap_repeats: int = 2000
    seed: int = 20260817

    def __post_init__(self) -> None:
        if self.random_mask_count < 16:
            raise ValueError("At least sixteen random masks are required")
        if self.sensitivity_mask_count < 32:
            raise ValueError("At least thirty-two sensitivity candidates are required")
        if self.physical_batch_size < 1:
            raise ValueError("physical_batch_size must be positive")
        if not 0 <= self.maximum_random_physical_jaccard < 1:
            raise ValueError("Invalid random-mask Jaccard limit")
        if not 0 <= self.maximum_sensitivity_physical_jaccard < 1:
            raise ValueError("Invalid sensitivity-mask Jaccard limit")
        if self.minimum_supported_traits < 1:
            raise ValueError("minimum_supported_traits must be positive")


class Exp31FPhysicalBandAnchor:
    """Two-stage, resumable physical-band localization audit."""

    def __init__(
        self,
        *,
        exp31e_protocol: Exp31ECurrentStateJacobian,
        output_root: str | Path,
        config: Exp31FConfig = Exp31FConfig(),
    ) -> None:
        self.exp31e = exp31e_protocol
        self.config = config
        self.output_root = Path(output_root).expanduser().resolve()
        self.output_dir = self.output_root / OUTPUT_NAME
        self.seed_dir = self.output_dir / "seed_cache"
        self.sample_dir = self.output_dir / "target_sample_features"
        self.postlabel_dir = self.output_dir / "postlabel"
        for path in (self.output_dir, self.seed_dir, self.sample_dir, self.postlabel_dir):
            path.mkdir(parents=True, exist_ok=True)

        self.masks = registered_trait_masks()
        self.random_masks = {
            trait: random_equal_width_masks(
                mask,
                count=self.config.random_mask_count,
                seed=self.config.seed + 1009 * index,
                maximum_jaccard=self.config.maximum_random_physical_jaccard,
            )
            for index, (trait, mask) in enumerate(self.masks.items())
        }
        # A separate, conservative candidate bank is allowed to overlap the
        # registered mask.  This makes close Jacobian-mass matching possible;
        # the chosen candidate is still never identical to the physical mask.
        self.sensitivity_masks = {
            trait: random_equal_width_masks(
                mask,
                count=self.config.sensitivity_mask_count,
                seed=self.config.seed + 500_009 + 2017 * index,
                maximum_jaccard=self.config.maximum_sensitivity_physical_jaccard,
            )
            for index, (trait, mask) in enumerate(self.masks.items())
        }
        self.shift_masks = {
            trait: shifted_masks(mask, self.config.shifted_bin_offsets)
            for trait, mask in self.masks.items()
        }

        self.manifest_path = self.output_dir / "protocol_manifest.json"
        self.mask_registry_path = self.output_dir / "frozen_mask_registry.csv"
        self.checkpoint_path = self.output_dir / "checkpoint_registry.csv"
        self.construct_detail_path = self.output_dir / "pp_localization_by_unit.csv"
        self.construct_summary_path = self.output_dir / "pp_localization_summary.csv"
        self.source_cv_path = self.output_dir / "source_risk_cv.csv.gz"
        self.source_model_path = self.output_dir / "source_model_comparison.csv"
        self.source_gain_path = self.output_dir / "source_paired_gains.csv"
        self.target_prediction_path = self.output_dir / "target_risk_predictions.csv.gz"
        self.lock_path = self.output_dir / "target_label_free_lock.json"
        self.status_path = self.output_dir / "label_free_status.json"

        self._validate_parent()
        self._write_or_validate_manifest()
        self._write_or_validate_mask_registry()

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(int(seed) for seed in self.exp31e.config.seeds)

    def _validate_parent(self) -> None:
        if not isinstance(self.exp31e, Exp31ECurrentStateJacobian):
            raise TypeError("exp31e_protocol must be Exp31ECurrentStateJacobian")
        self.exp31e._verify_lock()
        if not self.exp31e.target_prediction_path.is_file():
            raise FileNotFoundError("Exp31E frozen target predictions are missing")
        if tuple(self.masks) != tuple(PRIMARY_TRAITS):
            raise RuntimeError("Primary-trait mask order changed")

    @staticmethod
    def _mask_sha256(mask: np.ndarray) -> str:
        return hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()

    def _manifest(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "protocol": "frozen PROSPECT-PRO physical-band localization and risk audit",
            "config": asdict(self.config),
            "traits": PRIMARY_TRAITS,
            "registered_windows": REGISTERED_WINDOWS,
            "physical_mask_sha256": {
                trait: self._mask_sha256(mask) for trait, mask in self.masks.items()
            },
            "random_mask_sha256": {
                trait: self._mask_sha256(mask)
                for trait, mask in self.random_masks.items()
            },
            "sensitivity_candidate_mask_sha256": {
                trait: self._mask_sha256(mask)
                for trait, mask in self.sensitivity_masks.items()
            },
            "parent_exp31e_lock": str(self.exp31e.lock_path),
            "parent_exp31e_lock_sha256": _sha256(self.exp31e.lock_path),
            "parent_exp31e_manifest_sha256": _sha256(self.exp31e.manifest_path),
            "model_contract": {
                "M0": "same-model spectral/state OOD and encoder uncertainty",
                "M1": "M0 plus full-spectrum closure severity and signed q_c",
                "M2": "M1 plus registered physical-band localization",
                "controls": "same-capacity wrong, shifted, equal-width, and PP-sensitivity-matched masks",
            },
            "sensitivity_control": (
                "selected per sample by local J_c energy only; observed residual and "
                "target labels are prohibited"
            ),
            "target_spectra_read": True,
            "source_labels_read": True,
            "target_labels_read": False,
            "training": False,
            "target_predictions_frozen_before_labels": True,
            "claim_boundary": (
                "Localization is relative to PROSPECT-PRO windows and cannot identify "
                "a causal single-trait change in passive real spectra."
            ),
        }

    def _write_or_validate_manifest(self) -> None:
        payload = _jsonable(self._manifest())
        if self.manifest_path.is_file():
            previous = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if previous != payload:
                raise RuntimeError("Exp31F manifest changed; use a new output root")
        else:
            _write_json(self.manifest_path, payload)

    def _mask_registry(self) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        window_names = {
            trait: [name for name, _, _, traits in REGISTERED_WINDOWS if trait in traits]
            for trait in PRIMARY_TRAITS
        }
        for trait in PRIMARY_TRAITS:
            banks = {
                "physical": self.masks[trait][None],
                "shifted": self.shift_masks[trait],
                "equal_width_random": self.random_masks[trait],
                "sensitivity_candidate": self.sensitivity_masks[trait],
            }
            for arm, bank in banks.items():
                for index, mask in enumerate(bank):
                    bins = np.flatnonzero(mask)
                    rows.append({
                        "trait": trait,
                        "arm": arm,
                        "mask_id": int(index),
                        "support_bins": int(mask.sum()),
                        "support_nm": int(mask.sum() * 25),
                        "first_nm": int(400 + 25 * bins.min()),
                        "last_nm": int(424 + 25 * bins.max()),
                        "physical_jaccard": float(
                            np.logical_and(mask, self.masks[trait]).sum()
                            / max(np.logical_or(mask, self.masks[trait]).sum(), 1)
                        ),
                        "registered_nodes": ";".join(window_names[trait]) if arm == "physical" else "",
                        "mask_sha256": self._mask_sha256(mask),
                    })
        return pd.DataFrame(rows)

    def _write_or_validate_mask_registry(self) -> None:
        expected = self._mask_registry()
        if self.mask_registry_path.is_file():
            previous = pd.read_csv(self.mask_registry_path)
            if previous.to_csv(index=False) != expected.to_csv(index=False):
                raise RuntimeError("Frozen Exp31F mask registry changed")
        else:
            expected.to_csv(self.mask_registry_path, index=False)

    def _reference(self, seed: int) -> dict[str, np.ndarray]:
        path = self.exp31e.seed_dir / f"seed_{seed}" / "reference.npz"
        with np.load(path, allow_pickle=False) as bank:
            return {key: bank[key] for key in bank.files}

    def _source_spectra(self, domain: str, sample_ids: Sequence[str]) -> torch.Tensor:
        spectra = self.exp31e.source_validation[str(domain)][0]
        indices = []
        for sample_id in np.asarray(sample_ids).astype(str):
            prefix, suffix = sample_id.rsplit("_", 1)
            if prefix != str(domain) or not suffix.isdigit():
                raise RuntimeError(f"Unexpected Exp31E source sample ID: {sample_id}")
            indices.append(int(suffix))
        if any(index < 0 or index >= len(spectra) for index in indices):
            raise RuntimeError(f"Source sample index outside {domain}")
        return spectra[np.asarray(indices, dtype=np.int64)]

    def _target_spectra(self, domain: str, sample_ids: Sequence[str]) -> torch.Tensor:
        spectra, registry_ids = self.exp31e.targets[str(domain)]
        lookup = pd.Series(np.arange(len(registry_ids)), index=np.asarray(registry_ids).astype(str))
        requested = np.asarray(sample_ids).astype(str)
        try:
            indices = lookup.loc[requested].to_numpy(dtype=np.int64)
        except KeyError as error:
            raise RuntimeError(f"Target sample alignment failed for {domain}") from error
        return spectra[indices]

    @staticmethod
    def _take_selected(values: np.ndarray, indices: np.ndarray) -> np.ndarray:
        return values[np.arange(len(values)), indices]

    def _arm_metrics(
        self,
        residual_scaled: np.ndarray,
        jacobian_scaled: np.ndarray,
        trait: str,
    ) -> dict[str, np.ndarray]:
        r2, j2, rj = _binned_products(residual_scaled, jacobian_scaled)
        physical = mask_metrics(r2, j2, rj, self.masks[trait])
        wrong_bank = np.stack([
            self.masks[other] for other in PRIMARY_TRAITS if other != trait
        ])
        wrong = mask_metrics(r2, j2, rj, wrong_bank)
        shifted = mask_metrics(r2, j2, rj, self.shift_masks[trait])
        random = mask_metrics(r2, j2, rj, self.random_masks[trait])
        sensitivity = mask_metrics(r2, j2, rj, self.sensitivity_masks[trait])

        target_mass = physical["jmass"][:, 0]
        mass_error = np.abs(
            np.log((sensitivity["jmass"] + 1e-24) / (target_mass[:, None] + 1e-24))
        )
        selected = np.argmin(mass_error, axis=1)
        output: dict[str, np.ndarray] = {}
        for name in ("energy", "alignment", "jsupport"):
            output[f"L_phys_{name}_{trait}"] = physical[name][:, 0]
            output[f"L_wrong_{name}_{trait}"] = np.median(wrong[name], axis=1)
            output[f"L_shift_{name}_{trait}"] = np.median(shifted[name], axis=1)
            output[f"L_width_random_{name}_{trait}"] = np.median(random[name], axis=1)
            output[f"L_sensitivity_random_{name}_{trait}"] = self._take_selected(
                sensitivity[name], selected
            )
        output[f"L_sensitivity_match_log_mass_error_{trait}"] = self._take_selected(
            mass_error, selected
        ).astype(np.float32)
        output[f"L_sensitivity_random_mask_id_{trait}"] = selected.astype(np.int16)
        return output

    def _augment_rows(
        self,
        *,
        parent: pd.DataFrame,
        spectra: torch.Tensor,
        decoder: torch.nn.Module,
        residual_scale: np.ndarray,
        progress_label: str = "",
    ) -> pd.DataFrame:
        if len(parent) != len(spectra):
            raise RuntimeError("Parent feature/spectrum count mismatch")
        output = parent.copy().reset_index(drop=True)
        theta_columns = [f"theta_hat_{trait}" for trait in TRAITS]
        states = output[theta_columns].to_numpy(np.float32)
        observed = spectra[:, 0].numpy().astype(np.float32)
        added: dict[str, list[np.ndarray]] = {}
        started = time.monotonic()
        batch_count = int(math.ceil(len(output) / self.config.physical_batch_size))
        report_every = max(1, batch_count // 10)
        for batch_index, start in enumerate(
            range(0, len(output), self.config.physical_batch_size), start=1
        ):
            stop = min(start + self.config.physical_batch_size, len(output))
            state = states[start:stop]
            reconstructed = self.exp31e._decode(decoder, state)
            residual_scaled = (observed[start:stop] - reconstructed) / residual_scale[None]
            jacobian = self.exp31e._jacobian(
                decoder, state, self.exp31e.config.primary_step
            ) / residual_scale[None, :, None]
            for trait_index, trait in enumerate(TRAITS):
                if trait not in PRIMARY_TRAITS:
                    continue
                values = self._arm_metrics(
                    residual_scaled, jacobian[:, :, trait_index], trait
                )
                for name, value in values.items():
                    added.setdefault(name, []).append(np.asarray(value))
            del reconstructed, residual_scaled, jacobian
            if progress_label and (
                batch_index == 1
                or batch_index == batch_count
                or batch_index % report_every == 0
            ):
                minutes = (time.monotonic() - started) / 60.0
                print(
                    f"  {progress_label}: {stop}/{len(output)} "
                    f"physical batches={batch_index}/{batch_count}, minutes={minutes:.1f}",
                    flush=True,
                )
        for name, parts in added.items():
            output[name] = np.concatenate(parts)
        return output

    def _seed_complete(self, seed: int) -> bool:
        status_path = self.seed_dir / f"seed_{seed}" / "status.json"
        if not status_path.is_file():
            return False
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("status") != "complete_seed_physical_band_features":
            return False
        for relative, expected in status.get("artifact_sha256", {}).items():
            path = self.output_dir / relative
            if not path.is_file() or _sha256(path) != expected:
                return False
        return True

    def _run_seed(self, seed: int) -> dict[str, Any]:
        directory = self.seed_dir / f"seed_{seed}"
        directory.mkdir(parents=True, exist_ok=True)
        print(f"[Exp31F seed {seed}] loading frozen Exp31A checkpoint", flush=True)
        encoder, decoder, checkpoint = self.exp31e._load_models(seed)
        reference = self._reference(seed)
        residual_scale = np.asarray(reference["residual_scale"], dtype=np.float32)

        parent_source = pd.read_csv(
            self.exp31e.seed_dir / f"seed_{seed}" / "source_validation_features.csv.gz",
            dtype={"sample_id": str},
        )
        source_parts = []
        for domain, part in parent_source.groupby("domain", sort=True):
            spectra = self._source_spectra(domain, part.sample_id)
            source_parts.append(self._augment_rows(
                parent=part.reset_index(drop=True),
                spectra=spectra,
                decoder=decoder,
                residual_scale=residual_scale,
                progress_label=f"seed {seed} source {domain}",
            ))
        source = pd.concat(source_parts, ignore_index=True)
        source_path = directory / "source_physical_features.csv.gz"
        source.to_csv(source_path, index=False, compression="gzip")

        target_paths = []
        for domain in sorted(self.exp31e.targets):
            parent_path = self.exp31e.sample_dir / f"seed_{seed}__{domain}.csv.gz"
            parent = pd.read_csv(parent_path, dtype={"sample_id": str})
            spectra = self._target_spectra(domain, parent.sample_id)
            target = self._augment_rows(
                parent=parent,
                spectra=spectra,
                decoder=decoder,
                residual_scale=residual_scale,
                progress_label=f"seed {seed} target {domain}",
            )
            path = self.sample_dir / f"seed_{seed}__{domain}.csv.gz"
            target.to_csv(path, index=False, compression="gzip")
            target_paths.append(path)
            del target
            gc.collect()

        checkpoint_path = directory / "checkpoint.json"
        _write_json(checkpoint_path, checkpoint)
        artifacts = [source_path, checkpoint_path, *target_paths]
        hashes = {
            str(path.relative_to(self.output_dir)).replace("\\", "/"): _sha256(path)
            for path in artifacts
        }
        status = {
            "schema": SCHEMA,
            "status": "complete_seed_physical_band_features",
            "seed": int(seed),
            "source_n": int(len(source)),
            "target_domains": int(len(target_paths)),
            "target_labels_read": False,
            "artifact_sha256": hashes,
        }
        _write_json(directory / "status.json", status)
        del encoder, decoder, source, reference
        gc.collect()
        if self.exp31e.device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[Exp31F seed {seed}] complete", flush=True)
        return status

    def _read_source(self) -> pd.DataFrame:
        return pd.concat([
            pd.read_csv(
                self.seed_dir / f"seed_{seed}" / "source_physical_features.csv.gz",
                dtype={"sample_id": str},
            )
            for seed in self.seeds
        ], ignore_index=True)

    def _read_target(self, seed: int | None = None) -> pd.DataFrame:
        seeds = self.seeds if seed is None else (int(seed),)
        return pd.concat([
            pd.read_csv(
                self.sample_dir / f"seed_{item}__{domain}.csv.gz",
                dtype={"sample_id": str},
            )
            for item in seeds
            for domain in sorted(self.exp31e.targets)
        ], ignore_index=True)

    @staticmethod
    def _feature_models(trait: str) -> dict[str, tuple[str, ...]]:
        covariate = (
            "spectral_ood", "state_ood", "encoder_uncertainty", "clip_fraction"
        )
        signed_dres = covariate + (
            "closure_rms", "residual_anomaly_rms", f"q_{trait}"
        )
        arms = {
            "M2_physical_anchor": "phys",
            "M3_wrong_trait_anchor": "wrong",
            "M4_shifted_anchor": "shift",
            "M5_equal_width_random": "width_random",
            "M6_sensitivity_matched_random": "sensitivity_random",
        }
        output = {
            "M0_covariate": covariate,
            "M1_covariate_signed_dres": signed_dres,
        }
        for model, arm in arms.items():
            output[model] = signed_dres + tuple(
                f"L_{arm}_{metric}_{trait}"
                for metric in ("energy", "alignment", "jsupport")
            )
        return output

    def _construct_summary(self, source: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        rows = []
        for (seed, domain), part in source.groupby(["seed", "domain"]):
            for trait in PRIMARY_TRAITS:
                row = {"seed": int(seed), "domain": domain, "trait": trait, "n": len(part)}
                physical = part[f"L_phys_jsupport_{trait}"].to_numpy(float)
                row["physical_jacobian_support"] = float(np.nanmedian(physical))
                for arm in ("wrong", "shift", "width_random", "sensitivity_random"):
                    values = part[f"L_{arm}_jsupport_{trait}"].to_numpy(float)
                    row[f"{arm}_jacobian_support"] = float(np.nanmedian(values))
                    row[f"margin_over_{arm}"] = float(np.nanmedian(physical - values))
                row["sensitivity_match_log_mass_error"] = float(np.nanmedian(
                    part[f"L_sensitivity_match_log_mass_error_{trait}"].to_numpy(float)
                ))
                rows.append(row)
        detail = pd.DataFrame(rows)
        detail.to_csv(self.construct_detail_path, index=False)
        summaries = []
        negative_arms = ("wrong", "shift", "width_random")
        for trait, part in detail.groupby("trait"):
            row = {
                "trait": trait,
                "seed_domain_units": int(len(part)),
                "physical_jacobian_support": float(part.physical_jacobian_support.median()),
                "sensitivity_match_log_mass_error": float(
                    part.sensitivity_match_log_mass_error.median()
                ),
            }
            arm_gates = []
            for arm in negative_arms:
                margin = part[f"margin_over_{arm}"].to_numpy(float)
                row[f"median_margin_over_{arm}"] = float(np.nanmedian(margin))
                row[f"positive_unit_fraction_over_{arm}"] = float(np.nanmean(margin > 0))
                arm_gates.append(
                    row[f"median_margin_over_{arm}"] > 0
                    and row[f"positive_unit_fraction_over_{arm}"]
                    >= self.config.construct_positive_unit_fraction_gate
                )
            row["sensitivity_match_calibrated"] = bool(
                row["sensitivity_match_log_mass_error"]
                <= self.config.sensitivity_log_mass_error_gate
            )
            row["pp_localization_supported"] = bool(
                all(arm_gates) and row["sensitivity_match_calibrated"]
            )
            summaries.append(row)
        summary = pd.DataFrame(summaries)
        summary.to_csv(self.construct_summary_path, index=False)
        return detail, summary

    def _fit_risk_models(self, source: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        cv_rows: list[dict[str, Any]] = []
        target_rows: list[dict[str, Any]] = []
        for seed in self.seeds:
            source_seed = source[source.seed == seed].copy()
            target_seed = self._read_target(seed)
            for trait in PRIMARY_TRAITS:
                error_column = f"abs_error_{trait}"
                valid = np.isfinite(source_seed[error_column].to_numpy(float))
                train_table = source_seed.loc[valid].copy()
                if (
                    len(train_table) < self.config.minimum_source_labels
                    or train_table.domain.nunique() < self.config.minimum_source_domains
                ):
                    continue
                truth = np.log(
                    train_table[error_column].to_numpy(float) + self.config.error_floor
                )
                for model, columns in self._feature_models(trait).items():
                    for heldout in sorted(train_table.domain.unique()):
                        train = train_table.domain != heldout
                        test = ~train
                        if train.sum() < 10 or test.sum() < 5:
                            continue
                        x_train, medians = _finite_matrix(
                            train_table.loc[train, list(columns)].to_numpy(float)
                        )
                        x_test, _ = _finite_matrix(
                            train_table.loc[test, list(columns)].to_numpy(float), medians
                        )
                        scaler = StandardScaler().fit(x_train)
                        estimator = Ridge(alpha=self.config.ridge_alpha).fit(
                            scaler.transform(x_train), truth[train]
                        )
                        prediction = estimator.predict(scaler.transform(x_test))
                        for row_index, expected, estimate in zip(
                            train_table.index[test], truth[test], prediction
                        ):
                            cv_rows.append({
                                "seed": int(seed),
                                "trait": trait,
                                "held_out_domain": heldout,
                                "sample_id": str(train_table.loc[row_index, "sample_id"]),
                                "model": model,
                                "truth_log_abs_error": float(expected),
                                "predicted_log_abs_error": float(estimate),
                                "absolute_log_error": float(abs(expected - estimate)),
                            })

                    x_source, medians = _finite_matrix(
                        train_table.loc[:, list(columns)].to_numpy(float)
                    )
                    x_target, _ = _finite_matrix(
                        target_seed.loc[:, list(columns)].to_numpy(float), medians
                    )
                    scaler = StandardScaler().fit(x_source)
                    estimator = Ridge(alpha=self.config.ridge_alpha).fit(
                        scaler.transform(x_source), truth
                    )
                    prediction = estimator.predict(scaler.transform(x_target))
                    for (_, row), estimate in zip(target_seed.iterrows(), prediction):
                        target_rows.append({
                            "seed": int(seed),
                            "domain": str(row.domain),
                            "sample_id": str(row.sample_id),
                            "trait": trait,
                            "model": model,
                            "predicted_log_abs_error": float(estimate),
                            "predicted_abs_error": float(max(
                                math.exp(float(estimate)) - self.config.error_floor, 0.0
                            )),
                        })
        cv = pd.DataFrame(cv_rows)
        predictions = pd.DataFrame(target_rows)
        cv.to_csv(self.source_cv_path, index=False, compression="gzip")
        predictions.to_csv(self.target_prediction_path, index=False, compression="gzip")
        comparison = self._model_comparison(
            cv,
            group_columns=("trait", "model"),
            truth="truth_log_abs_error",
            prediction="predicted_log_abs_error",
        )
        comparison.to_csv(self.source_model_path, index=False)
        gains = self._paired_gains_from_sample_cv(cv, stage="source")
        gains.to_csv(self.source_gain_path, index=False)
        return comparison, gains

    @staticmethod
    def _model_comparison(
        table: pd.DataFrame,
        *,
        group_columns: tuple[str, ...],
        truth: str,
        prediction: str,
    ) -> pd.DataFrame:
        rows = []
        for keys, part in table.groupby(list(group_columns)):
            if not isinstance(keys, tuple):
                keys = (keys,)
            row = dict(zip(group_columns, keys))
            row.update({
                "n": int(len(part)),
                "log_error_mae": float(np.mean(np.abs(
                    part[prediction].to_numpy(float) - part[truth].to_numpy(float)
                ))),
                "spearman": _safe_spearman(part[prediction], part[truth]),
            })
            rows.append(row)
        return pd.DataFrame(rows)

    def _paired_gains_from_sample_cv(self, cv: pd.DataFrame, *, stage: str) -> pd.DataFrame:
        unit_columns = ["seed", "trait"] + (["held_out_domain"] if stage == "source" else ["domain"])
        rows = []
        for keys, part in cv.groupby(unit_columns + ["model"]):
            *unit, model = keys
            truth_column = "truth_log_abs_error" if stage == "source" else "actual_log_abs_error"
            prediction_column = "predicted_log_abs_error"
            rows.append({
                **dict(zip(unit_columns, unit)),
                "model": model,
                "rho": _safe_spearman(part[prediction_column], part[truth_column]),
                "mae": float(np.mean(np.abs(
                    part[prediction_column].to_numpy(float)
                    - part[truth_column].to_numpy(float)
                ))),
            })
        units = pd.DataFrame(rows)
        if units.empty:
            return pd.DataFrame()
        index = unit_columns
        rho = units.pivot_table(index=index, columns="model", values="rho")
        mae = units.pivot_table(index=index, columns="model", values="mae")
        gains = []
        for comparator in COMPARATORS:
            if "M2_physical_anchor" not in rho or comparator not in rho:
                continue
            common = rho[["M2_physical_anchor", comparator]].dropna().index.intersection(
                mae[["M2_physical_anchor", comparator]].dropna().index
            )
            for key in common:
                key_tuple = key if isinstance(key, tuple) else (key,)
                gains.append({
                    **dict(zip(index, key_tuple)),
                    "comparator": comparator,
                    "rho_gain_physical": float(
                        rho.loc[key, "M2_physical_anchor"] - rho.loc[key, comparator]
                    ),
                    "mae_gain_physical": float(
                        mae.loc[key, comparator] - mae.loc[key, "M2_physical_anchor"]
                    ),
                })
        return pd.DataFrame(gains)

    def _trait_gain_gate(self, gains: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for trait in PRIMARY_TRAITS:
            part = gains[gains.trait == trait]
            row: dict[str, Any] = {"trait": trait}
            gates = []
            for comparator in COMPARATORS:
                values = part[part.comparator == comparator]
                rho = values.rho_gain_physical.to_numpy(float)
                mae = values.mae_gain_physical.to_numpy(float)
                prefix = comparator.split("_", 1)[0]
                row[f"{prefix}_rho_gain"] = float(np.nanmean(rho)) if len(rho) else math.nan
                row[f"{prefix}_mae_gain"] = float(np.nanmean(mae)) if len(mae) else math.nan
                row[f"{prefix}_rho_positive_fraction"] = float(np.nanmean(rho > 0)) if len(rho) else math.nan
                row[f"{prefix}_mae_positive_fraction"] = float(np.nanmean(mae > 0)) if len(mae) else math.nan
                gates.append(bool(
                    len(values)
                    and row[f"{prefix}_rho_gain"] > 0
                    and row[f"{prefix}_mae_gain"] > 0
                    and row[f"{prefix}_rho_positive_fraction"]
                    >= self.config.positive_domain_fraction_gate
                    and row[f"{prefix}_mae_positive_fraction"]
                    >= self.config.positive_domain_fraction_gate
                ))
            row["physical_increment_supported"] = bool(all(gates))
            rows.append(row)
        return pd.DataFrame(rows)

    def _verify_lock(self) -> dict[str, Any]:
        if not self.lock_path.is_file():
            raise RuntimeError("Run Exp31F label-free stage before reading target labels")
        lock = json.loads(self.lock_path.read_text(encoding="utf-8"))
        if lock.get("status") != "complete_target_label_free_physical_band_lock":
            raise RuntimeError("Invalid Exp31F label-free lock")
        if lock.get("target_labels_read") is not False:
            raise RuntimeError("Exp31F target-label firewall is invalid")
        for relative, expected in lock.get("artifact_sha256", {}).items():
            path = self.output_dir / relative
            if not path.is_file() or _sha256(path) != expected:
                raise RuntimeError(f"Locked Exp31F artifact changed: {path}")
        if _sha256(self.exp31e.lock_path) != self._manifest()["parent_exp31e_lock_sha256"]:
            raise RuntimeError("Parent Exp31E label-free lock changed")
        return lock

    def run_label_free(self) -> dict[str, Any]:
        if self.lock_path.is_file():
            self._verify_lock()
            return json.loads(self.status_path.read_text(encoding="utf-8"))
        checkpoint_rows = []
        for seed in self.seeds:
            if not self._seed_complete(seed):
                self._run_seed(seed)
            checkpoint_rows.append(json.loads(
                (self.seed_dir / f"seed_{seed}" / "checkpoint.json").read_text(encoding="utf-8")
            ))
        pd.DataFrame(checkpoint_rows).to_csv(self.checkpoint_path, index=False)

        source = self._read_source()
        _, construct = self._construct_summary(source)
        _, source_gains = self._fit_risk_models(source)
        source_gate_table = self._trait_gain_gate(source_gains)
        source_gate_table.to_csv(
            self.output_dir / "source_trait_gate_summary.csv", index=False
        )
        localized_traits = construct.loc[
            construct.pp_localization_supported, "trait"
        ].astype(str).tolist()
        source_only_supported = source_gate_table.loc[
            source_gate_table.physical_increment_supported, "trait"
        ].astype(str).tolist()
        source_supported_traits = sorted(
            set(localized_traits) & set(source_only_supported)
        )
        construct_gate = len(localized_traits) >= self.config.minimum_supported_traits
        source_gate = len(source_supported_traits) >= self.config.minimum_supported_traits
        if not construct_gate:
            route = "registered_physical_windows_not_localizing_pp_response_stop"
        elif not source_gate:
            route = "pp_localization_only_no_source_risk_value_stop"
        else:
            route = "pp_localization_and_source_risk_value_supported_ready_for_target"
        status = {
            "schema": SCHEMA,
            "status": "complete_label_free_physical_band_anchor_test",
            "route": route,
            "complete_seed_count": len(self.seeds),
            "target_domain_count": len(self.exp31e.targets),
            "target_labels_read": False,
            "target_predictions_frozen": True,
            "ready_for_postlabel": True,
            "pp_localization_gate": bool(construct_gate),
            "source_incremental_risk_gate": bool(source_gate),
            "localized_traits": localized_traits,
            "source_supported_traits": source_supported_traits,
        }
        _write_json(self.status_path, status)
        artifacts = {}
        for path in sorted(self.output_dir.rglob("*")):
            if not path.is_file() or path == self.lock_path or self.postlabel_dir in path.parents:
                continue
            relative = str(path.relative_to(self.output_dir)).replace("\\", "/")
            artifacts[relative] = _sha256(path)
        lock = {
            "schema": SCHEMA,
            "status": "complete_target_label_free_physical_band_lock",
            "target_spectra_read": True,
            "target_labels_read": False,
            "artifact_sha256": artifacts,
        }
        _write_json(self.lock_path, lock)
        return status

    def _actual_target_errors(
        self, normalized_labels: Mapping[str, tuple[np.ndarray, np.ndarray]]
    ) -> pd.DataFrame:
        rows = []
        for seed in self.seeds:
            for domain in sorted(self.exp31e.targets):
                feature = pd.read_csv(
                    self.sample_dir / f"seed_{seed}__{domain}.csv.gz",
                    dtype={"sample_id": str},
                )
                values, ids = normalized_labels[domain]
                label_frame = pd.DataFrame({"sample_id": np.asarray(ids).astype(str)})
                for trait_index, trait in enumerate(TRAITS):
                    label_frame[f"label_{trait}"] = values[:, trait_index]
                merged = feature.merge(
                    label_frame, on="sample_id", how="left", validate="one_to_one", indicator=True
                )
                missing = merged._merge != "both"
                if missing.any():
                    examples = merged.loc[missing, "sample_id"].head(5).tolist()
                    raise RuntimeError(
                        f"Target label alignment lost {int(missing.sum())} samples for "
                        f"{domain}; examples={examples}"
                    )
                for trait in PRIMARY_TRAITS:
                    prediction = merged[f"mu_{trait}"].to_numpy(float)
                    truth = merged[f"label_{trait}"].to_numpy(float)
                    valid = np.isfinite(prediction) & np.isfinite(truth)
                    error = np.abs(prediction[valid] - truth[valid])
                    for sample_id, value in zip(merged.loc[valid, "sample_id"], error):
                        rows.append({
                            "seed": int(seed),
                            "domain": domain,
                            "sample_id": str(sample_id),
                            "trait": trait,
                            "actual_abs_error": float(value),
                            "actual_log_abs_error": float(math.log(
                                float(value) + self.config.error_floor
                            )),
                        })
        return pd.DataFrame(rows)

    def _bootstrap_gain_summary(self, gains: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for (trait, comparator), part in gains.groupby(["trait", "comparator"]):
            for metric in ("rho_gain_physical", "mae_gain_physical"):
                by_domain = part.groupby("domain")[metric].mean().dropna().to_numpy(float)
                if not len(by_domain):
                    continue
                rng = np.random.default_rng(
                    self.config.seed + sum(map(ord, trait + comparator + metric))
                )
                bootstrap = np.empty(self.config.bootstrap_repeats, dtype=np.float32)
                for repeat in range(self.config.bootstrap_repeats):
                    bootstrap[repeat] = np.mean(
                        rng.choice(by_domain, len(by_domain), replace=True)
                    )
                rows.append({
                    "trait": trait,
                    "comparator": comparator,
                    "metric": metric,
                    "domain_mean": float(np.mean(by_domain)),
                    "bootstrap_q025": float(np.quantile(bootstrap, 0.025)),
                    "bootstrap_q975": float(np.quantile(bootstrap, 0.975)),
                    "positive_domain_fraction": float(np.mean(by_domain > 0)),
                    "domains": int(len(by_domain)),
                })
        return pd.DataFrame(rows)

    def run_postlabel(
        self, target_labels: Mapping[str, tuple[torch.Tensor, Sequence[str]]]
    ) -> dict[str, Any]:
        self._verify_lock()
        final_path = self.postlabel_dir / "final_status.json"
        if final_path.is_file():
            return json.loads(final_path.read_text(encoding="utf-8"))
        normalized: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        label_hashes = {}
        for domain, pair in target_labels.items():
            labels, ids = pair
            value = labels.detach().float().cpu().contiguous()
            sample_ids = np.asarray(ids).astype(str)
            if value.shape != (len(sample_ids), 8):
                raise ValueError(f"Invalid target label shape for {domain}")
            if len(pd.unique(sample_ids)) != len(sample_ids):
                raise ValueError(f"Duplicate target label IDs for {domain}")
            normalized[str(domain)] = (value.numpy(), sample_ids)
            label_hashes[str(domain)] = _tensor_sha256(value)
        if set(normalized) != set(self.exp31e.targets):
            raise RuntimeError("Post-label domains differ from the frozen target registry")

        actual = self._actual_target_errors(normalized)
        predictions = pd.read_csv(
            self.target_prediction_path, dtype={"sample_id": str}
        )
        analysis = predictions.merge(
            actual,
            on=["seed", "domain", "sample_id", "trait"],
            how="inner",
            validate="many_to_one",
        )
        analysis["absolute_log_error"] = np.abs(
            analysis.predicted_log_abs_error - analysis.actual_log_abs_error
        )
        analysis.to_csv(
            self.postlabel_dir / "target_sample_risk_evaluation.csv.gz",
            index=False,
            compression="gzip",
        )

        evaluation_rows = []
        for (seed, domain, trait, model), part in analysis.groupby(
            ["seed", "domain", "trait", "model"]
        ):
            if len(part) < self.config.minimum_target_labels:
                continue
            threshold = float(part.predicted_abs_error.quantile(0.80))
            high = part.predicted_abs_error >= threshold
            evaluation_rows.append({
                "seed": int(seed),
                "domain": domain,
                "trait": trait,
                "model": model,
                "n": int(len(part)),
                "sample_spearman": _safe_spearman(
                    part.predicted_abs_error, part.actual_abs_error
                ),
                "log_error_mae": float(part.absolute_log_error.mean()),
                "top20_error_lift": float(
                    part.loc[high, "actual_abs_error"].mean()
                    / max(float(part.actual_abs_error.mean()), EPS)
                ),
                "predicted_risk": float(part.predicted_abs_error.mean()),
                "actual_mse": float(np.mean(part.actual_abs_error.to_numpy(float) ** 2)),
            })
        evaluation = pd.DataFrame(evaluation_rows)
        evaluation.to_csv(
            self.postlabel_dir / "target_domain_model_evaluation.csv", index=False
        )
        model_summary = evaluation.groupby(["trait", "model"], as_index=False).agg(
            macro_sample_spearman=("sample_spearman", "mean"),
            macro_log_error_mae=("log_error_mae", "mean"),
            macro_top20_error_lift=("top20_error_lift", "mean"),
            domains=("domain", "nunique"),
            seed_domain_units=("domain", "size"),
        )
        model_summary.to_csv(
            self.postlabel_dir / "target_model_comparison.csv", index=False
        )

        sample_view = analysis.rename(columns={
            "actual_log_abs_error": "actual_log_abs_error"
        })
        gains = self._paired_gains_from_sample_cv(sample_view, stage="target")
        gains.to_csv(self.postlabel_dir / "target_paired_gains.csv", index=False)
        bootstrap = self._bootstrap_gain_summary(gains)
        bootstrap.to_csv(
            self.postlabel_dir / "target_gain_bootstrap_by_domain.csv", index=False
        )
        target_gate_table = self._trait_gain_gate(gains)

        domain = evaluation.groupby(["domain", "trait", "model"], as_index=False).agg(
            predicted_risk=("predicted_risk", "mean"),
            actual_mse=("actual_mse", "mean"),
        )
        domain.to_csv(self.postlabel_dir / "domain_transfer_risk.csv", index=False)
        domain_rows = []
        for (trait, model), part in domain.groupby(["trait", "model"]):
            domain_rows.append({
                "trait": trait,
                "model": model,
                "domain_risk_spearman": _safe_spearman(
                    part.predicted_risk, part.actual_mse, minimum=3
                ),
                "domains": int(part.domain.nunique()),
            })
        domain_summary = pd.DataFrame(domain_rows)
        domain_summary.to_csv(
            self.postlabel_dir / "domain_transfer_risk_summary.csv", index=False
        )

        domain_pivot = domain_summary.pivot_table(
            index="trait", columns="model", values="domain_risk_spearman"
        )
        domain_supported = {}
        for trait in PRIMARY_TRAITS:
            if trait not in domain_pivot.index or "M2_physical_anchor" not in domain_pivot:
                domain_supported[trait] = False
                continue
            physical = float(domain_pivot.loc[trait, "M2_physical_anchor"])
            controls = [
                float(domain_pivot.loc[trait, model])
                for model in COMPARATORS
                if model in domain_pivot and np.isfinite(domain_pivot.loc[trait, model])
            ]
            domain_supported[trait] = bool(
                np.isfinite(physical) and physical > 0 and len(controls) == len(COMPARATORS)
                and all(physical > value for value in controls)
            )
        target_gate_table["domain_risk_supported"] = target_gate_table.trait.map(
            domain_supported
        )
        target_gate_table["complete_target_support"] = (
            target_gate_table.physical_increment_supported
            & target_gate_table.domain_risk_supported
        )
        prelabel = json.loads(self.status_path.read_text(encoding="utf-8"))
        target_only_supported = target_gate_table.loc[
            target_gate_table.complete_target_support, "trait"
        ].astype(str).tolist()
        eligible = set(prelabel["localized_traits"]) & set(
            prelabel["source_supported_traits"]
        )
        target_supported = sorted(eligible & set(target_only_supported))
        target_gate_table["all_stage_support"] = target_gate_table.trait.isin(
            target_supported
        )
        target_gate_table.to_csv(
            self.postlabel_dir / "target_trait_gate_summary.csv", index=False
        )
        target_gate = len(target_supported) >= self.config.minimum_supported_traits
        if not prelabel["pp_localization_gate"]:
            route = "registered_physical_windows_not_localizing_pp_response_stop"
        elif not prelabel["source_incremental_risk_gate"]:
            route = "pp_localization_only_no_source_risk_value_stop"
        elif not target_gate:
            route = "source_band_risk_not_transferable_to_unseen_domains_stop"
        else:
            route = "physical_band_anchor_adds_unseen_domain_risk_value"

        access = {
            "schema": SCHEMA,
            "label_free_lock_sha256": _sha256(self.lock_path),
            "target_labels_read_after_lock": True,
            "target_label_sha256": label_hashes,
            "prelabel_artifacts_modified": False,
        }
        _write_json(self.postlabel_dir / "target_label_access_log.json", access)
        status = {
            "schema": SCHEMA,
            "status": "complete_postlabel_physical_band_anchor_test",
            "route": route,
            "pp_localization_gate": bool(prelabel["pp_localization_gate"]),
            "source_incremental_risk_gate": bool(
                prelabel["source_incremental_risk_gate"]
            ),
            "target_incremental_and_domain_risk_gate": bool(target_gate),
            "localized_traits": prelabel["localized_traits"],
            "source_supported_traits": prelabel["source_supported_traits"],
            "target_supported_traits": target_supported,
            "target_labels_read_after_lock": True,
            "claim_boundary": (
                "Even a positive route establishes a PROSPECT-PRO-relative localized "
                "risk diagnostic, not causal identification of a single changed trait."
            ),
        }
        _write_json(final_path, status)
        return status


__all__ = [
    "Exp31FConfig",
    "Exp31FPhysicalBandAnchor",
    "MODEL_NAMES",
    "OUTPUT_NAME",
    "REGISTERED_WINDOWS",
    "SCHEMA",
    "mask_metrics",
    "random_equal_width_masks",
    "rehydrate_exp31e_parent",
    "registered_trait_masks",
    "shifted_masks",
]
