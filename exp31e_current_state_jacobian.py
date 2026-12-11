"""Exp31E: continuous current-state PROSPECT-PRO closure diagnosis.

The protocol deliberately separates four claims:

1. numerical geometry: a finite-difference Jacobian evaluated at each frozen
   encoder state is a stable local chart of the PROSPECT-PRO decoder;
2. observed state specificity: the closure residual is better aligned with
   the matched current-state chart than with global, K=16 atlas, or shuffled
   state charts of the same rank;
3. label-free risk prediction: source-only calibrators predict the same
   encoder's error on unseen target spectra before target labels are read;
4. post-label confirmation: after a SHA-256 lock, target labels only score the
   already frozen predictions.

The tangent component is "locally RTM-expressible".  It is not evidence that
one particular trait truly changed.  The normal component is "locally RTM-
inexpressible" at the chosen state; it is not synonymous with non-physical.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import gc
import hashlib
import json
import math

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


SCHEMA = "exp31e_continuous_current_state_jacobian_v1"
OUTPUT_NAME = "exp31e_current_state_jacobian_v1"
EPS = 1e-8

TRAITS = ("N", "Cab", "Car", "Anth", "Brown", "Cw", "Prot", "CBC")
PRIMARY_TRAITS = ("N", "Cab", "Car", "Cw", "Prot", "CBC")
BLOCKS = {
    "pigment": ("Cab", "Car"),
    "hydrated_structure": ("N", "Cw"),
    "dry_matrix": ("Prot", "CBC"),
    "leaf_matrix": ("N", "Cw", "Prot", "CBC"),
    "primary_joint": PRIMARY_TRAITS,
    "all_pp8": TRAITS,
}

X_MIN = np.asarray([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
X_MAX = np.asarray([5.0, 200.0, 50.0, 40.0, 2.0, 0.06, 0.005, 0.05], dtype=np.float32)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set)):
        return [_jsonable(item) for item in value]
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(dict(payload)), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor_sha256(value: torch.Tensor) -> str:
    array = np.ascontiguousarray(value.detach().cpu().numpy())
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode())
    digest.update(str(array.dtype).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _state_dict_sha256(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        array = np.ascontiguousarray(value.detach().cpu().numpy())
        digest.update(name.encode())
        digest.update(str(array.shape).encode())
        digest.update(str(array.dtype).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _torch_load(path: Path, device: torch.device) -> Any:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _rms(value: np.ndarray, axis: int = 1) -> np.ndarray:
    return np.sqrt(np.mean(np.asarray(value, dtype=np.float64) ** 2, axis=axis)).astype(np.float32)


def _robust_fit(value: np.ndarray) -> dict[str, np.ndarray]:
    array = np.asarray(value, dtype=np.float64)
    center = np.nanmedian(array, axis=0)
    scale = 1.4826 * np.nanmedian(np.abs(array - center), axis=0)
    finite = scale[np.isfinite(scale) & (scale > 0)]
    floor = max(1e-5, 0.01 * float(np.median(finite)) if len(finite) else 1e-5)
    scale = np.where(np.isfinite(scale) & (scale >= floor), scale, floor)
    return {"center": center.astype(np.float32), "scale": scale.astype(np.float32)}


def _safe_spearman(left: np.ndarray, right: np.ndarray) -> float:
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 5 or np.ptp(x[valid]) < EPS or np.ptp(y[valid]) < EPS:
        return math.nan
    return float(spearmanr(x[valid], y[valid]).statistic)


def _cosine(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return (np.sum(a * b, axis=1) / np.maximum(denominator, EPS)).astype(np.float32)


@dataclass(frozen=True)
class Exp31EConfig:
    seeds: tuple[int, ...] = (11, 22, 33, 44, 55)
    primary_trait: str = "Cw"
    encoder_batch_size: int = 4
    decoder_batch_size: int = 256
    source_reference_per_domain: int = 128
    source_validation_per_domain: int = 256
    target_max_per_domain: int = 768
    jacobian_steps: tuple[float, ...] = (0.005, 0.01, 0.02)
    primary_step: float = 0.01
    svd_relative_cutoff: float = 1e-4
    atlas_k: int = 16
    state_shuffle_repeats: int = 20
    state_shuffle_bins: int = 4
    local_probe_radius: float = 0.02
    ridge_alpha: float = 10.0
    error_floor: float = 1e-4
    minimum_source_labels: int = 30
    minimum_source_domains: int = 2
    minimum_target_labels: int = 30
    bootstrap_repeats: int = 2000
    geometry_median_error_gate: float = 0.10
    geometry_q90_error_gate: float = 0.25
    step_angle_gate_deg: float = 15.0
    coordinate_reliable_fraction_gate: float = 0.75
    state_specific_domain_fraction_gate: float = 0.75
    prediction_positive_domain_fraction_gate: float = 0.60
    use_amp: bool = True
    amp_dtype: str = "float16"
    seed: int = 20260816

    def __post_init__(self) -> None:
        if self.primary_trait not in TRAITS:
            raise ValueError(f"Unknown primary trait: {self.primary_trait}")
        steps = tuple(float(item) for item in self.jacobian_steps)
        if len(steps) < 3 or self.primary_step not in steps:
            raise ValueError("jacobian_steps must include primary_step and at least three values")
        if any(item <= 0 or item >= 0.25 for item in steps):
            raise ValueError("Jacobian steps must lie in (0, 0.25)")
        if self.atlas_k < 1:
            raise ValueError("atlas_k must be positive")


class Exp31ECurrentStateJacobian:
    """Resumable two-stage current-state Jacobian closure protocol."""

    RISK_MODELS = {
        "M0_constant": (),
        "M1_nonphysical": (
            "spectral_ood",
            "state_ood",
            "encoder_uncertainty",
            "clip_fraction",
        ),
        "M2_closure_severity": (
            "closure_rms",
            "residual_anomaly_rms",
            "spectral_ood",
            "state_ood",
            "encoder_uncertainty",
            "clip_fraction",
        ),
        "M3_global_J": (
            "closure_rms",
            "residual_anomaly_rms",
            "spectral_ood",
            "state_ood",
            "encoder_uncertainty",
            "clip_fraction",
            "global_tangent_rms",
            "global_normal_rms",
            "global_tangent_fraction",
        ),
        "M4_atlas_K16": (
            "closure_rms",
            "residual_anomaly_rms",
            "spectral_ood",
            "state_ood",
            "encoder_uncertainty",
            "clip_fraction",
            "atlas_tangent_rms",
            "atlas_normal_rms",
            "atlas_tangent_fraction",
            "nearest_anchor_distance",
        ),
        "M5_current_state_J": (
            "closure_rms",
            "residual_anomaly_rms",
            "spectral_ood",
            "state_ood",
            "encoder_uncertainty",
            "clip_fraction",
            "current_tangent_rms",
            "current_normal_rms",
            "current_tangent_fraction",
            "step_max_angle_deg",
            "jacobian_log10_condition",
            "pigment_tangent_fraction",
            "leaf_matrix_tangent_fraction",
        ),
        "M6_shuffled_state_J": (
            "closure_rms",
            "residual_anomaly_rms",
            "spectral_ood",
            "state_ood",
            "encoder_uncertainty",
            "clip_fraction",
            "shuffled_tangent_rms",
            "shuffled_normal_rms",
            "shuffled_tangent_fraction",
            "shuffled_step_max_angle_deg",
            "shuffled_jacobian_log10_condition",
            "shuffled_pigment_tangent_fraction",
            "shuffled_leaf_matrix_tangent_fraction",
        ),
    }

    DIAGNOSTIC_METRICS = (
        "closure_rms",
        "spectral_ood",
        "state_ood",
        "encoder_uncertainty",
        "current_tangent_rms",
        "current_normal_rms",
        "current_tangent_fraction",
        "global_tangent_fraction",
        "atlas_tangent_fraction",
        "shuffled_tangent_fraction",
        "matched_minus_shuffled_fraction",
        "matched_minus_global_fraction",
        "step_max_angle_deg",
        "taylor_relative_error",
        "nearest_anchor_distance",
        "jacobian_log10_condition",
    )

    def __init__(
        self,
        *,
        output_root: str | Path,
        exp31a_dir: str | Path,
        device: torch.device,
        encoder_factory: Callable[[], torch.nn.Module],
        decoder_factory: Callable[[], torch.nn.Module],
        source_train_domains: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
        source_validation_domains: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
        target_spectra: Mapping[str, tuple[torch.Tensor, Sequence[str]]],
        target_registry: pd.DataFrame,
        config: Exp31EConfig,
    ) -> None:
        self.output_root = Path(output_root).expanduser().resolve()
        self.output_dir = self.output_root / OUTPUT_NAME
        self.seed_dir = self.output_dir / "seed_cache"
        self.sample_dir = self.output_dir / "target_sample_features"
        self.postlabel_dir = self.output_dir / "postlabel"
        for path in (self.output_dir, self.seed_dir, self.sample_dir, self.postlabel_dir):
            path.mkdir(parents=True, exist_ok=True)
        self.exp31a_dir = Path(exp31a_dir).expanduser().resolve()
        self.device = device
        self.encoder_factory = encoder_factory
        self.decoder_factory = decoder_factory
        self.config = config
        self.source_train = self._clean_source(source_train_domains)
        self.source_validation = self._clean_source(source_validation_domains)
        self.targets = self._clean_targets(target_spectra)
        self.target_registry = target_registry.copy()

        self.manifest_path = self.output_dir / "protocol_manifest.json"
        self.checkpoint_path = self.output_dir / "checkpoint_registry.csv"
        self.source_summary_path = self.output_dir / "source_construct_summary.csv"
        self.specificity_path = self.output_dir / "state_specificity_summary.csv"
        self.source_cv_path = self.output_dir / "source_risk_cv.csv"
        self.model_comparison_path = self.output_dir / "source_model_comparison.csv"
        self.target_prediction_path = self.output_dir / "target_risk_predictions.csv.gz"
        self.target_diagnostic_path = self.output_dir / "target_domain_diagnostics.csv"
        self.lock_path = self.output_dir / "target_label_free_lock.json"
        self.status_path = self.output_dir / "label_free_status.json"
        self.primary_index = TRAITS.index(self.config.primary_trait)

        self._validate_inputs()
        self._write_or_validate_manifest()

    @staticmethod
    def _spectra(value: torch.Tensor) -> torch.Tensor:
        tensor = value.detach().float().cpu().contiguous()
        if tensor.ndim != 3 or tuple(tensor.shape[1:]) != (1, 2001):
            raise ValueError(f"Expected spectra [N,1,2001], got {tuple(tensor.shape)}")
        if not torch.isfinite(tensor).all():
            raise ValueError("Spectra contain non-finite values")
        return tensor

    @classmethod
    def _clean_source(cls, value):
        output = {}
        for name, (spectra, labels) in value.items():
            x = cls._spectra(spectra)
            y = labels.detach().float().cpu().contiguous()
            if y.shape != (len(x), 8):
                raise ValueError(f"Invalid labels for {name}: {tuple(y.shape)}")
            output[str(name)] = (x, y)
        return output

    @classmethod
    def _clean_targets(cls, value):
        output = {}
        for name, (spectra, ids) in value.items():
            x = cls._spectra(spectra)
            sample_ids = np.asarray(ids).astype(str)
            if len(sample_ids) != len(x) or len(pd.unique(sample_ids)) != len(sample_ids):
                raise ValueError(f"Invalid target IDs for {name}")
            output[str(name)] = (x, sample_ids)
        return output

    def _validate_inputs(self) -> None:
        status_path = self.exp31a_dir / "five_seed_status.json"
        manifest_path = self.exp31a_dir / "protocol_manifest.json"
        if not status_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError("Exp31A status or manifest is missing")
        status = json.loads(status_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if status.get("ready_for_exp31b") is not True:
            raise RuntimeError("Exp31A clean five-seed output is incomplete")
        if int(status.get("complete_seed_count", 0)) != len(self.config.seeds):
            raise RuntimeError("Exp31A seed count mismatch")
        if manifest.get("target_spectra_read") is not False or manifest.get("target_labels_read") is not False:
            raise RuntimeError("Exp31A target-data firewall is invalid")
        for registry_name, current in (
            ("train_domains", self.source_train),
            ("validation_domains", self.source_validation),
        ):
            expected = manifest.get(registry_name, {})
            for name, (spectra, labels) in current.items():
                if name not in expected:
                    raise RuntimeError(f"{name} absent from Exp31A {registry_name}")
                if _tensor_sha256(spectra) != expected[name].get("spectra_sha256"):
                    raise RuntimeError(f"Spectra hash mismatch: {name}")
                if _tensor_sha256(labels) != expected[name].get("labels_sha256"):
                    raise RuntimeError(f"Label hash mismatch: {name}")
        if set(self.targets) != set(self.target_registry.domain.astype(str)):
            raise RuntimeError("Target registry mismatch")
        if set(self.targets) & set(self.source_train):
            raise RuntimeError("Source and target domain names overlap")
        for seed in self.config.seeds:
            for filename in ("best.pt", "best_validation_metrics.csv", "status.json"):
                path = self.exp31a_dir / f"seed_{seed}" / filename
                if not path.is_file():
                    raise FileNotFoundError(path)

    def _manifest(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "protocol": "continuous current-state PROSPECT-PRO tangent-normal closure",
            "config": asdict(self.config),
            "traits": TRAITS,
            "blocks": BLOCKS,
            "coordinate": {
                "state": "frozen source-only encoder theta_hat",
                "linearization": "finite-difference J(theta_hat) for every sample",
                "atlas_role": "K=16 computational control, not the primary coordinate",
                "global_role": "source-balanced median-state control",
                "shuffled_role": "same-domain residual-energy-stratified state control",
            },
            "claim_boundary": {
                "tangent": "locally RTM-expressible, not trait-causal",
                "normal": "locally RTM-inexpressible at theta_hat, not non-physical",
            },
            "exp31a_dir": str(self.exp31a_dir),
            "exp31a_status_sha256": _sha256(self.exp31a_dir / "five_seed_status.json"),
            "exp31a_manifest_sha256": _sha256(self.exp31a_dir / "protocol_manifest.json"),
            "source_train": {
                name: {"n": len(x), "spectra_sha256": _tensor_sha256(x), "labels_sha256": _tensor_sha256(y)}
                for name, (x, y) in self.source_train.items()
            },
            "source_validation": {
                name: {"n": len(x), "spectra_sha256": _tensor_sha256(x), "labels_sha256": _tensor_sha256(y)}
                for name, (x, y) in self.source_validation.items()
            },
            "target_spectra": {
                name: {
                    "n": len(x),
                    "spectra_sha256": _tensor_sha256(x),
                    "sample_id_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                }
                for name, (x, ids) in self.targets.items()
            },
            "target_spectra_read": True,
            "target_labels_read": False,
            "target_predictions_frozen_before_labels": True,
        }

    def _write_or_validate_manifest(self) -> None:
        payload = _jsonable(self._manifest())
        if self.manifest_path.is_file():
            previous = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if previous != payload:
                raise RuntimeError("Exp31E manifest changed; use a new output directory")
        else:
            _write_json(self.manifest_path, payload)
            self.target_registry.to_csv(self.output_dir / "target_registry.csv", index=False)

    def _amp_context(self):
        if not self.config.use_amp or self.device.type != "cuda":
            return nullcontext()
        dtype = torch.bfloat16 if self.config.amp_dtype == "bfloat16" else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype)

    def _load_models(self, seed: int):
        path = self.exp31a_dir / f"seed_{seed}" / "best.pt"
        payload = _torch_load(path, self.device)
        if payload.get("schema") != "exp31a_source_only_clean_retrain_v1":
            raise RuntimeError(f"Unexpected checkpoint schema: {path}")
        encoder = self.encoder_factory().to(self.device)
        decoder = self.decoder_factory().to(self.device)
        encoder.load_state_dict(payload["encoder_state_dict"], strict=True)
        decoder.load_state_dict(payload["decoder_state_dict"], strict=True)
        encoder.eval()
        decoder.eval()
        for module in (encoder, decoder):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        info = {
            "seed": int(seed),
            "checkpoint": str(path),
            "checkpoint_sha256": _sha256(path),
            "best_iteration": int(payload["iteration"]),
            "source_validation_score": float(payload["source_validation_score"]),
            "encoder_state_sha256": str(payload.get("encoder_state_sha256", "")),
            "decoder_state_sha256": _state_dict_sha256(decoder),
        }
        return encoder, decoder, info

    @torch.inference_mode()
    def _encode(self, encoder: torch.nn.Module, spectra: torch.Tensor):
        mus, logvars = [], []
        for start in range(0, len(spectra), self.config.encoder_batch_size):
            value = spectra[start : start + self.config.encoder_batch_size].to(self.device)
            with self._amp_context():
                mu, logvar, _ = encoder(value, return_kl=True)
            mus.append(mu.detach().float().cpu())
            logvars.append(logvar.detach().float().cpu())
        return torch.cat(mus).numpy(), torch.cat(logvars).numpy()

    @torch.inference_mode()
    def _decode(self, decoder: torch.nn.Module, states: np.ndarray) -> np.ndarray:
        tensor = torch.as_tensor(np.asarray(states, dtype=np.float32))
        parts = []
        for start in range(0, len(tensor), self.config.decoder_batch_size):
            value = decoder(tensor[start : start + self.config.decoder_batch_size].to(self.device))
            if isinstance(value, (tuple, list)):
                value = value[0]
            parts.append(value.detach().float().cpu())
        output = torch.cat(parts)
        if output.ndim == 3 and output.shape[1] == 1:
            output = output[:, 0]
        if output.ndim != 2 or output.shape[1] != 2001:
            raise RuntimeError(f"Decoder output shape invalid: {tuple(output.shape)}")
        return output.numpy()

    def _base(self, encoder, decoder, spectra: torch.Tensor) -> dict[str, np.ndarray]:
        observed = spectra[:, 0].numpy().astype(np.float32)
        mu, logvar = self._encode(encoder, spectra)
        state = np.clip(mu, 0.0, 1.0).astype(np.float32)
        reconstructed = self._decode(decoder, state)
        return {
            "observed": observed,
            "mu": mu.astype(np.float32),
            "logvar": logvar.astype(np.float32),
            "state": state,
            "reconstructed": reconstructed.astype(np.float32),
            "residual": (observed - reconstructed).astype(np.float32),
        }

    def _jacobian(self, decoder, states: np.ndarray, step: float) -> np.ndarray:
        """Second-order finite differences with state-dependent boundary rules."""
        theta = np.clip(np.asarray(states, dtype=np.float32), 0.0, 1.0)
        count = len(theta)
        f0 = self._decode(decoder, theta)
        output = np.empty((count, 2001, 8), dtype=np.float32)
        h = float(step)
        for trait in range(8):
            first = theta.copy()
            second = theta.copy()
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
            f1, f2 = np.split(self._decode(decoder, np.concatenate([first, second])), 2)
            output[central, :, trait] = (f2[central] - f1[central]) / (2.0 * h)
            output[low, :, trait] = (
                -3.0 * f0[low] + 4.0 * f1[low] - f2[low]
            ) / (2.0 * h)
            output[high, :, trait] = (
                3.0 * f0[high] - 4.0 * f1[high] + f2[high]
            ) / (2.0 * h)
        return output

    def _decomposition(
        self,
        jacobian: np.ndarray,
        residual_scaled: np.ndarray,
        residual_scale: np.ndarray,
        active: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        indices = np.arange(8) if active is None else np.asarray(active, dtype=np.int64)
        matrix = np.asarray(jacobian[:, indices], dtype=np.float64) / residual_scale[:, None]
        u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
        cutoff = self.config.svd_relative_cutoff * max(float(singular[0]), EPS)
        rank = int(np.sum(singular > cutoff))
        if rank:
            basis = u[:, :rank]
            scores = basis.T @ np.asarray(residual_scaled, dtype=np.float64)
            tangent = basis @ scores
            correction_active = vt[:rank].T @ (scores / singular[:rank])
            smallest = max(float(singular[rank - 1]), EPS)
            condition = float(singular[0] / smallest)
        else:
            basis = np.zeros((len(residual_scaled), 0), dtype=np.float64)
            tangent = np.zeros_like(residual_scaled, dtype=np.float64)
            correction_active = np.zeros(len(indices), dtype=np.float64)
            condition = math.inf
        normal = np.asarray(residual_scaled, dtype=np.float64) - tangent
        et = float(np.sqrt(np.mean(tangent**2)))
        en = float(np.sqrt(np.mean(normal**2)))
        total = max(et * et + en * en, EPS)
        correction = np.zeros(8, dtype=np.float32)
        correction[indices] = correction_active.astype(np.float32)
        stable_rank = float(np.sum(singular**2) / max(float(singular[0] ** 2), EPS)) if len(singular) else 0.0
        return {
            "basis": basis.astype(np.float32),
            "singular": singular.astype(np.float32),
            "rank": rank,
            "condition": condition,
            "stable_rank": stable_rank,
            "tangent": tangent.astype(np.float32),
            "normal": normal.astype(np.float32),
            "tangent_rms": et,
            "normal_rms": en,
            "tangent_fraction": et * et / total,
            "correction": correction,
        }

    @staticmethod
    def _project_basis(basis: np.ndarray, residual: np.ndarray) -> tuple[float, float, float]:
        q = np.asarray(basis, dtype=np.float64)
        r = np.asarray(residual, dtype=np.float64)
        tangent = q @ (q.T @ r) if q.shape[1] else np.zeros_like(r)
        normal = r - tangent
        et = float(np.sqrt(np.mean(tangent**2)))
        en = float(np.sqrt(np.mean(normal**2)))
        fraction = et * et / max(et * et + en * en, EPS)
        return et, en, fraction

    @staticmethod
    def _principal_angle(left: np.ndarray, right: np.ndarray) -> float:
        a = np.asarray(left, dtype=np.float64)
        b = np.asarray(right, dtype=np.float64)
        if a.shape[1] == 0 and b.shape[1] == 0:
            return 0.0
        if a.shape[1] != b.shape[1] or a.shape[1] == 0:
            return 90.0
        cosine = np.linalg.svd(a.T @ b, compute_uv=False)
        return float(np.degrees(np.arccos(np.clip(np.min(cosine), -1.0, 1.0))))

    @staticmethod
    def _distance(left: np.ndarray, right: np.ndarray, scale: np.ndarray) -> np.ndarray:
        a = np.asarray(left, dtype=np.float32)
        b = np.asarray(right, dtype=np.float32)
        return np.sqrt(np.mean(((a[:, None] - b[None]) / scale[None, None]) ** 2, axis=2))

    def _nested_medoids(self, states: np.ndarray, scale: np.ndarray, maximum: int) -> np.ndarray:
        values = np.asarray(states, dtype=np.float32)
        center = np.median(values, axis=0)
        first = int(np.argmin(np.sqrt(np.mean(((values - center) / scale) ** 2, axis=1))))
        chosen = [first]
        minimum = self._distance(values, values[[first]], scale)[:, 0]
        while len(chosen) < min(maximum, len(values)):
            order = np.argsort(-minimum, kind="stable")
            candidate = next(int(item) for item in order if int(item) not in chosen)
            chosen.append(candidate)
            minimum = np.minimum(
                minimum, self._distance(values, values[[candidate]], scale)[:, 0]
            )
        return np.asarray(chosen, dtype=np.int64)

    def _balanced_sample(self, registry, count: int, seed: int, labels: bool):
        spectra_parts, label_parts, domains, ids = [], [], [], []
        for offset, (domain, pair) in enumerate(sorted(registry.items())):
            spectra = pair[0]
            n = min(len(spectra), int(count))
            # Keep the physical leaves identical across encoder seeds.
            rng = np.random.default_rng(self.config.seed + offset * 100_003)
            index = np.sort(rng.choice(len(spectra), n, replace=False))
            spectra_parts.append(spectra[index])
            domains.extend([domain] * n)
            ids.extend([f"{domain}_{item:07d}" for item in index])
            if labels:
                label_parts.append(pair[1][index])
        x = torch.cat(spectra_parts)
        y = torch.cat(label_parts) if labels else None
        return x, y, np.asarray(domains), np.asarray(ids)

    def _build_reference(self, encoder, decoder, seed: int):
        spectra, _, domains, ids = self._balanced_sample(
            self.source_train, self.config.source_reference_per_domain, seed, labels=True
        )
        base = self._base(encoder, decoder, spectra)
        residual_fit = _robust_fit(base["residual"])
        observed_fit = _robust_fit(base["observed"])
        state_fit = _robust_fit(base["state"])
        state_scale = np.maximum(state_fit["scale"], 0.02).astype(np.float32)
        global_state = np.median(base["state"], axis=0).astype(np.float32)
        global_j = self._jacobian(decoder, global_state[None], self.config.primary_step)[0]
        zero = np.zeros(2001, dtype=np.float32)
        global_basis = self._decomposition(
            global_j, zero, residual_fit["scale"]
        )["basis"]
        medoid_index = self._nested_medoids(base["state"], state_scale, self.config.atlas_k)
        anchors = base["state"][medoid_index]
        anchor_j = self._jacobian(decoder, anchors, self.config.primary_step)
        anchor_bases = np.zeros((len(anchors), 2001, 8), dtype=np.float32)
        anchor_ranks = np.zeros(len(anchors), dtype=np.int16)
        for index, item in enumerate(anchor_j):
            decomposition = self._decomposition(item, zero, residual_fit["scale"])
            rank = int(decomposition["rank"])
            anchor_ranks[index] = rank
            anchor_bases[index, :, :rank] = decomposition["basis"]
        return {
            "residual_center": residual_fit["center"],
            "residual_scale": residual_fit["scale"],
            "observed_center": observed_fit["center"],
            "observed_scale": observed_fit["scale"],
            "state_center": state_fit["center"],
            "state_scale": state_scale,
            "state_low": np.quantile(base["state"], 0.01, axis=0).astype(np.float32),
            "state_high": np.quantile(base["state"], 0.99, axis=0).astype(np.float32),
            "global_state": global_state,
            "global_basis": global_basis,
            "anchors": anchors,
            "anchor_bases": anchor_bases,
            "anchor_ranks": anchor_ranks,
            "anchor_source_domain": domains[medoid_index],
            "anchor_source_id": ids[medoid_index],
        }

    def _reference_npz(self, path: Path, reference: Mapping[str, Any]) -> None:
        payload = {
            key: np.asarray(value)
            for key, value in reference.items()
            if key not in ("anchor_source_domain", "anchor_source_id")
        }
        payload["anchor_source_domain"] = np.asarray(reference["anchor_source_domain"]).astype("U")
        payload["anchor_source_id"] = np.asarray(reference["anchor_source_id"]).astype("U")
        np.savez_compressed(path, **payload)

    def _shuffle_permutations(self, energy: np.ndarray, seed: int, domain: str) -> list[np.ndarray]:
        count = len(energy)
        if count < 2:
            return [np.arange(count)] * self.config.state_shuffle_repeats
        quantiles = np.quantile(energy, np.linspace(0, 1, self.config.state_shuffle_bins + 1))
        bins = np.digitize(energy, quantiles[1:-1], right=True)
        output = []
        for repeat in range(self.config.state_shuffle_repeats):
            rng = np.random.default_rng(
                self.config.seed + seed * 1_000_003 + repeat * 1009 + sum(map(ord, domain))
            )
            permutation = np.arange(count)
            for value in np.unique(bins):
                index = np.flatnonzero(bins == value)
                if len(index) > 1:
                    shuffled = rng.permutation(index)
                    if np.all(shuffled == index):
                        shuffled = np.roll(index, 1)
                    permutation[index] = shuffled
            output.append(permutation)
        return output

    def _sample_features(
        self,
        *,
        encoder,
        decoder,
        spectra: torch.Tensor,
        sample_ids: Sequence[str],
        domain: str,
        seed: int,
        reference: Mapping[str, Any],
        labels: np.ndarray | None = None,
    ) -> pd.DataFrame:
        base = self._base(encoder, decoder, spectra)
        count = len(spectra)
        residual_scale = np.asarray(reference["residual_scale"], dtype=np.float32)
        residual_scaled = base["residual"] / residual_scale[None]
        residual_anomaly = (
            base["residual"] - reference["residual_center"][None]
        ) / residual_scale[None]
        observed_scaled = (
            base["observed"] - reference["observed_center"][None]
        ) / reference["observed_scale"][None]
        state_scaled = (
            base["state"] - reference["state_center"][None]
        ) / reference["state_scale"][None]

        primary_j = self._jacobian(decoder, base["state"], self.config.primary_step)
        basis_bank = np.zeros((count, 2001, 8), dtype=np.float32)
        block_basis_banks = {
            "pigment": np.zeros((count, 2001, len(BLOCKS["pigment"])), dtype=np.float32),
            "leaf_matrix": np.zeros((count, 2001, len(BLOCKS["leaf_matrix"])), dtype=np.float32),
        }
        current_tangent_rms = np.empty(count, dtype=np.float32)
        current_normal_rms = np.empty(count, dtype=np.float32)
        current_fraction = np.empty(count, dtype=np.float32)
        current_rank = np.empty(count, dtype=np.int16)
        current_stable_rank = np.empty(count, dtype=np.float32)
        condition = np.empty(count, dtype=np.float64)
        block_values = {name: np.empty(count, dtype=np.float32) for name in BLOCKS}
        unique_values = {
            name: np.empty(count, dtype=np.float32)
            for name in ("pigment", "hydrated_structure", "dry_matrix", "leaf_matrix")
        }
        correction = np.empty((count, 8), dtype=np.float32)
        trait_projection = np.empty((count, 8), dtype=np.float32)
        all_indices = np.arange(8)
        for index in range(count):
            item = self._decomposition(
                primary_j[index], residual_scaled[index], residual_scale
            )
            rank = int(item["rank"])
            basis_bank[index, :, :rank] = item["basis"]
            current_tangent_rms[index] = item["tangent_rms"]
            current_normal_rms[index] = item["normal_rms"]
            current_fraction[index] = item["tangent_fraction"]
            current_rank[index] = rank
            current_stable_rank[index] = item["stable_rank"]
            condition[index] = item["condition"]
            correction[index] = item["correction"]
            total_energy = max(float(np.mean(residual_scaled[index] ** 2)), EPS)
            full_capture = float(item["tangent_rms"] ** 2 / total_energy)
            for trait in range(8):
                direction = primary_j[index, :, trait] / residual_scale
                norm = float(np.linalg.norm(direction))
                trait_projection[index, trait] = float(
                    residual_scaled[index] @ direction / max(norm, EPS)
                )
            for name, names in BLOCKS.items():
                active = [TRAITS.index(trait) for trait in names]
                part = self._decomposition(
                    primary_j[index], residual_scaled[index], residual_scale, active
                )
                block_values[name][index] = part["tangent_fraction"]
                if name in block_basis_banks:
                    block_rank = int(part["rank"])
                    block_basis_banks[name][index, :, :block_rank] = part["basis"]
            for name in unique_values:
                removed = set(TRAITS.index(trait) for trait in BLOCKS[name])
                remaining = [item_index for item_index in all_indices if item_index not in removed]
                complement = self._decomposition(
                    primary_j[index], residual_scaled[index], residual_scale, remaining
                )
                complement_capture = float(complement["tangent_rms"] ** 2 / total_energy)
                unique_values[name][index] = max(0.0, full_capture - complement_capture)

        step_angles = np.zeros(count, dtype=np.float32)
        step_fraction_min = current_fraction.copy()
        step_fraction_max = step_fraction_min.copy()
        step_rank_stable = np.ones(count, dtype=bool)
        for step in self.config.jacobian_steps:
            if math.isclose(float(step), float(self.config.primary_step)):
                continue
            alternative_j = self._jacobian(decoder, base["state"], float(step))
            for index in range(count):
                alternative = self._decomposition(
                    alternative_j[index], residual_scaled[index], residual_scale
                )
                matched_basis = basis_bank[index, :, : current_rank[index]]
                angle = self._principal_angle(matched_basis, alternative["basis"])
                step_angles[index] = max(step_angles[index], angle)
                step_fraction_min[index] = min(
                    step_fraction_min[index], alternative["tangent_fraction"]
                )
                step_fraction_max[index] = max(
                    step_fraction_max[index], alternative["tangent_fraction"]
                )
                step_rank_stable[index] &= alternative["rank"] == current_rank[index]
            del alternative_j

        global_tangent = np.empty((count, 3), dtype=np.float32)
        atlas_tangent = np.empty((count, 3), dtype=np.float32)
        distance = self._distance(
            base["state"], reference["anchors"], reference["state_scale"]
        )
        assignment = np.argmin(distance, axis=1)
        for index in range(count):
            global_tangent[index] = self._project_basis(
                reference["global_basis"], residual_scaled[index]
            )
            atlas_tangent[index] = self._project_basis(
                reference["anchor_bases"][assignment[index]], residual_scaled[index]
            )

        energy = _rms(residual_scaled)
        permutations = self._shuffle_permutations(energy, seed, domain)
        shuffled_bank = np.empty((len(permutations), count, 3), dtype=np.float32)
        total_energy = np.mean(
            np.asarray(residual_scaled, dtype=np.float64) ** 2, axis=1
        )
        shuffled_block_bank = {
            name: np.empty((len(permutations), count), dtype=np.float32)
            for name in block_basis_banks
        }
        for repeat, permutation in enumerate(permutations):
            scores = np.einsum(
                "bwr,bw->br",
                basis_bank[permutation],
                residual_scaled,
                optimize=True,
            ).astype(np.float64)
            tangent_energy = np.sum(scores**2, axis=1) / residual_scaled.shape[1]
            normal_energy = np.maximum(total_energy - tangent_energy, 0.0)
            shuffled_bank[repeat, :, 0] = np.sqrt(tangent_energy)
            shuffled_bank[repeat, :, 1] = np.sqrt(normal_energy)
            shuffled_bank[repeat, :, 2] = tangent_energy / np.maximum(
                total_energy, EPS
            )
            for name, bank in block_basis_banks.items():
                block_scores = np.einsum(
                    "bwr,bw->br",
                    bank[permutation],
                    residual_scaled,
                    optimize=True,
                ).astype(np.float64)
                block_energy = np.sum(block_scores**2, axis=1) / residual_scaled.shape[1]
                shuffled_block_bank[name][repeat] = block_energy / np.maximum(
                    total_energy, EPS
                )
        shuffled = np.median(shuffled_bank, axis=0).astype(np.float32)
        shuffled_pigment = np.median(shuffled_block_bank["pigment"], axis=0)
        shuffled_leaf_matrix = np.median(shuffled_block_bank["leaf_matrix"], axis=0)

        rng = np.random.default_rng(
            self.config.seed + sum(map(ord, domain))
        )
        direction = rng.normal(size=base["state"].shape).astype(np.float32)
        direction /= _rms(direction, axis=1)[:, None].clip(EPS)
        endpoint = np.clip(
            base["state"] + self.config.local_probe_radius * direction, 0.0, 1.0
        ).astype(np.float32)
        delta = endpoint - base["state"]
        exact = self._decode(decoder, endpoint) - base["reconstructed"]
        linear = np.einsum("bwp,bp->bw", primary_j, delta).astype(np.float32)
        exact_scaled = exact / residual_scale[None]
        linear_scaled = linear / residual_scale[None]
        taylor_denominator = np.maximum(_rms(exact_scaled), EPS)
        taylor_error = _rms(exact_scaled - linear_scaled) / taylor_denominator
        taylor_cosine = _cosine(exact_scaled, linear_scaled)

        inside = (
            (base["state"] >= reference["state_low"][None])
            & (base["state"] <= reference["state_high"][None])
        )
        clip_fraction = np.mean(
            (base["mu"] < 0.0) | (base["mu"] > 1.0), axis=1
        ).astype(np.float32)
        log_condition = np.log10(np.maximum(condition, 1.0)).astype(np.float32)
        permutation_array = np.stack(permutations)
        shuffled_step_angle = np.median(step_angles[permutation_array], axis=0)
        shuffled_log_condition = np.median(log_condition[permutation_array], axis=0)
        coordinate_reliable = (
            (inside.mean(axis=1) >= 0.75)
            & (clip_fraction <= 0.25)
            & step_rank_stable
            & (step_angles <= self.config.step_angle_gate_deg)
            & (taylor_error <= self.config.geometry_q90_error_gate)
            & np.isfinite(log_condition)
            & (log_condition <= 6.0)
        )

        table = pd.DataFrame({
            "seed": int(seed),
            "domain": str(domain),
            "sample_id": np.asarray(sample_ids).astype(str),
            "closure_rms": _rms(residual_scaled),
            "residual_anomaly_rms": _rms(residual_anomaly),
            "spectral_ood": _rms(observed_scaled),
            "state_ood": _rms(state_scaled),
            "encoder_uncertainty": _rms(np.exp(0.5 * base["logvar"])),
            "clip_fraction": clip_fraction,
            "source_state_coverage_fraction": inside.mean(axis=1),
            "current_tangent_rms": current_tangent_rms,
            "current_normal_rms": current_normal_rms,
            "current_tangent_fraction": current_fraction,
            "global_tangent_rms": global_tangent[:, 0],
            "global_normal_rms": global_tangent[:, 1],
            "global_tangent_fraction": global_tangent[:, 2],
            "atlas_tangent_rms": atlas_tangent[:, 0],
            "atlas_normal_rms": atlas_tangent[:, 1],
            "atlas_tangent_fraction": atlas_tangent[:, 2],
            "shuffled_tangent_rms": shuffled[:, 0],
            "shuffled_normal_rms": shuffled[:, 1],
            "shuffled_tangent_fraction": shuffled[:, 2],
            "shuffled_step_max_angle_deg": shuffled_step_angle,
            "shuffled_jacobian_log10_condition": shuffled_log_condition,
            "shuffled_pigment_tangent_fraction": shuffled_pigment,
            "shuffled_leaf_matrix_tangent_fraction": shuffled_leaf_matrix,
            "matched_minus_shuffled_fraction": current_fraction - shuffled[:, 2],
            "matched_minus_global_fraction": current_fraction - global_tangent[:, 2],
            "matched_minus_atlas_fraction": current_fraction - atlas_tangent[:, 2],
            "nearest_anchor_distance": distance[np.arange(count), assignment],
            "anchor_id": assignment,
            "step_max_angle_deg": step_angles,
            "step_tangent_fraction_range": step_fraction_max - step_fraction_min,
            "step_rank_stable": step_rank_stable,
            "jacobian_rank": current_rank,
            "jacobian_stable_rank": current_stable_rank,
            "jacobian_log10_condition": log_condition,
            "taylor_relative_error": taylor_error,
            "taylor_cosine": taylor_cosine,
            "coordinate_reliable": coordinate_reliable,
        })
        for name in BLOCKS:
            table[f"{name}_tangent_fraction"] = block_values[name]
        for name in unique_values:
            table[f"{name}_unique_fraction"] = unique_values[name]
        physical_correction = correction * (X_MAX - X_MIN)[None]
        for trait_index, trait in enumerate(TRAITS):
            table[f"mu_{trait}"] = base["mu"][:, trait_index]
            table[f"logvar_{trait}"] = base["logvar"][:, trait_index]
            table[f"theta_hat_{trait}"] = base["state"][:, trait_index]
            table[f"q_{trait}"] = trait_projection[:, trait_index]
            table[f"delta_{trait}_normalized"] = correction[:, trait_index]
            table[f"delta_{trait}_physical"] = physical_correction[:, trait_index]
        if labels is not None:
            value = np.asarray(labels, dtype=np.float32)
            if value.shape != (count, 8):
                raise ValueError(f"Label shape mismatch: {value.shape}")
            for trait_index, trait in enumerate(TRAITS):
                table[f"label_{trait}"] = value[:, trait_index]
                table[f"abs_error_{trait}"] = np.abs(
                    base["mu"][:, trait_index] - value[:, trait_index]
                )
        return table

    def _seed_complete(self, seed: int) -> bool:
        directory = self.seed_dir / f"seed_{seed}"
        status_path = directory / "status.json"
        if not status_path.is_file():
            return False
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("status") != "complete_seed":
            return False
        for relative, expected in status.get("artifact_sha256", {}).items():
            path = self.output_dir / relative
            if not path.is_file() or _sha256(path) != expected:
                return False
        return True

    def _run_seed(self, seed: int) -> dict[str, Any]:
        directory = self.seed_dir / f"seed_{seed}"
        directory.mkdir(parents=True, exist_ok=True)
        encoder, decoder, checkpoint = self._load_models(seed)
        reference = self._build_reference(encoder, decoder, seed)
        reference_path = directory / "reference.npz"
        self._reference_npz(reference_path, reference)

        source_parts = []
        for offset, (domain, (spectra, labels)) in enumerate(sorted(self.source_validation.items())):
            count = min(len(spectra), self.config.source_validation_per_domain)
            rng = np.random.default_rng(self.config.seed + offset * 100_003 + 17)
            index = np.sort(rng.choice(len(spectra), count, replace=False))
            source_parts.append(self._sample_features(
                encoder=encoder,
                decoder=decoder,
                spectra=spectra[index],
                sample_ids=[f"{domain}_{item:07d}" for item in index],
                domain=domain,
                seed=seed,
                reference=reference,
                labels=labels[index].numpy(),
            ))
        source = pd.concat(source_parts, ignore_index=True)
        source_path = directory / "source_validation_features.csv.gz"
        source.to_csv(source_path, index=False, compression="gzip")

        target_paths = []
        for offset, (domain, (spectra, sample_ids)) in enumerate(sorted(self.targets.items())):
            count = min(len(spectra), self.config.target_max_per_domain)
            rng = np.random.default_rng(self.config.seed + offset * 1_000_003 + 31)
            index = np.sort(rng.choice(len(spectra), count, replace=False))
            table = self._sample_features(
                encoder=encoder,
                decoder=decoder,
                spectra=spectra[index],
                sample_ids=sample_ids[index],
                domain=domain,
                seed=seed,
                reference=reference,
            )
            path = self.sample_dir / f"seed_{seed}__{domain}.csv.gz"
            table.to_csv(path, index=False, compression="gzip")
            target_paths.append(path)
            del table
            gc.collect()

        checkpoint_path = directory / "checkpoint.json"
        _write_json(checkpoint_path, checkpoint)
        artifacts = [reference_path, source_path, checkpoint_path, *target_paths]
        hashes = {
            str(path.relative_to(self.output_dir)).replace("\\", "/"): _sha256(path)
            for path in artifacts
        }
        status = {
            "schema": SCHEMA,
            "status": "complete_seed",
            "seed": int(seed),
            "source_n": int(len(source)),
            "target_domains": int(len(target_paths)),
            "target_labels_read": False,
            "artifact_sha256": hashes,
        }
        _write_json(directory / "status.json", status)
        del encoder, decoder, reference, source
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return status

    def _read_source_features(self) -> pd.DataFrame:
        return pd.concat([
            pd.read_csv(self.seed_dir / f"seed_{seed}" / "source_validation_features.csv.gz")
            for seed in self.config.seeds
        ], ignore_index=True)

    def _read_target_features(self, seed: int | None = None) -> pd.DataFrame:
        seeds = self.config.seeds if seed is None else (seed,)
        pieces = []
        for item in seeds:
            for domain in sorted(self.targets):
                path = self.sample_dir / f"seed_{item}__{domain}.csv.gz"
                pieces.append(pd.read_csv(path, dtype={"sample_id": str}))
        return pd.concat(pieces, ignore_index=True)

    def _construct_summaries(self, source: pd.DataFrame):
        rows = []
        for (seed, domain), part in source.groupby(["seed", "domain"]):
            rows.append({
                "seed": int(seed),
                "domain": domain,
                "n": int(len(part)),
                "median_taylor_relative_error": float(part.taylor_relative_error.median()),
                "q90_taylor_relative_error": float(part.taylor_relative_error.quantile(0.90)),
                "median_taylor_cosine": float(part.taylor_cosine.median()),
                "median_step_max_angle_deg": float(part.step_max_angle_deg.median()),
                "step_rank_stable_fraction": float(part.step_rank_stable.mean()),
                "coordinate_reliable_fraction": float(part.coordinate_reliable.mean()),
                "median_matched_minus_shuffled_fraction": float(
                    part.matched_minus_shuffled_fraction.median()
                ),
                "positive_matched_minus_shuffled_fraction": float(
                    (part.matched_minus_shuffled_fraction > 0).mean()
                ),
                "median_matched_minus_global_fraction": float(
                    part.matched_minus_global_fraction.median()
                ),
                "median_matched_minus_atlas_fraction": float(
                    part.matched_minus_atlas_fraction.median()
                ),
            })
        construct = pd.DataFrame(rows)
        construct.to_csv(self.source_summary_path, index=False)

        median_error = float(source.taylor_relative_error.median())
        q90_error = float(source.taylor_relative_error.quantile(0.90))
        median_angle = float(source.step_max_angle_deg.median())
        reliable_fraction = float(source.coordinate_reliable.mean())
        positive_domain_fraction = float(
            (construct.median_matched_minus_shuffled_fraction > 0).mean()
        )
        specificity = pd.DataFrame([{
            "n_samples": int(len(source)),
            "n_seed_domain_units": int(len(construct)),
            "median_taylor_relative_error": median_error,
            "q90_taylor_relative_error": q90_error,
            "median_step_max_angle_deg": median_angle,
            "coordinate_reliable_fraction": reliable_fraction,
            "median_matched_minus_shuffled_fraction": float(
                source.matched_minus_shuffled_fraction.median()
            ),
            "positive_seed_domain_fraction": positive_domain_fraction,
            "numerical_geometry_gate": bool(
                median_error <= self.config.geometry_median_error_gate
                and q90_error <= self.config.geometry_q90_error_gate
                and median_angle <= self.config.step_angle_gate_deg
                and reliable_fraction >= self.config.coordinate_reliable_fraction_gate
            ),
            "observed_state_specificity_gate": bool(
                source.matched_minus_shuffled_fraction.median() > 0
                and positive_domain_fraction >= self.config.state_specific_domain_fraction_gate
            ),
        }])
        specificity.to_csv(self.specificity_path, index=False)
        return construct, specificity.iloc[0].to_dict()

    @staticmethod
    def _finite_matrix(value: np.ndarray, medians: np.ndarray | None = None):
        matrix = np.asarray(value, dtype=np.float64)
        if medians is None:
            medians = np.nanmedian(np.where(np.isfinite(matrix), matrix, np.nan), axis=0)
            medians = np.where(np.isfinite(medians), medians, 0.0)
        matrix = np.where(np.isfinite(matrix), matrix, medians[None])
        return matrix, np.asarray(medians, dtype=np.float64)

    def _fit_risk_models(self, source: pd.DataFrame):
        cv_rows = []
        target_rows = []
        for seed in self.config.seeds:
            source_seed = source[source.seed == seed].copy()
            target_seed = self._read_target_features(seed)
            for trait in TRAITS:
                error_column = f"abs_error_{trait}"
                valid = np.isfinite(source_seed[error_column].to_numpy(float))
                train_table = source_seed.loc[valid].copy()
                if (
                    len(train_table) < self.config.minimum_source_labels
                    or train_table.domain.nunique() < self.config.minimum_source_domains
                ):
                    continue
                y_all = np.log(
                    train_table[error_column].to_numpy(float) + self.config.error_floor
                )
                for model, columns in self.RISK_MODELS.items():
                    for heldout in sorted(train_table.domain.unique()):
                        train = train_table.domain != heldout
                        test = ~train
                        if train.sum() < 10 or test.sum() < 5:
                            continue
                        if columns:
                            x_train, medians = self._finite_matrix(
                                train_table.loc[train, list(columns)].to_numpy(float)
                            )
                            x_test, _ = self._finite_matrix(
                                train_table.loc[test, list(columns)].to_numpy(float), medians
                            )
                            scaler = StandardScaler().fit(x_train)
                            estimator = Ridge(alpha=self.config.ridge_alpha).fit(
                                scaler.transform(x_train), y_all[train]
                            )
                            prediction = estimator.predict(scaler.transform(x_test))
                        else:
                            prediction = np.full(test.sum(), np.median(y_all[train]))
                        for row_index, truth, estimate in zip(
                            train_table.index[test], y_all[test], prediction
                        ):
                            cv_rows.append({
                                "seed": int(seed),
                                "trait": trait,
                                "held_out_domain": heldout,
                                "sample_id": str(train_table.loc[row_index, "sample_id"]),
                                "model": model,
                                "truth_log_abs_error": float(truth),
                                "predicted_log_abs_error": float(estimate),
                                "absolute_log_error": float(abs(truth - estimate)),
                            })

                    if columns:
                        x_source, medians = self._finite_matrix(
                            train_table.loc[:, list(columns)].to_numpy(float)
                        )
                        x_target, _ = self._finite_matrix(
                            target_seed.loc[:, list(columns)].to_numpy(float), medians
                        )
                        scaler = StandardScaler().fit(x_source)
                        estimator = Ridge(alpha=self.config.ridge_alpha).fit(
                            scaler.transform(x_source), y_all
                        )
                        prediction = estimator.predict(scaler.transform(x_target))
                    else:
                        prediction = np.full(len(target_seed), np.median(y_all))
                    for (_, row), estimate in zip(target_seed.iterrows(), prediction):
                        target_rows.append({
                            "seed": int(seed),
                            "domain": str(row.domain),
                            "sample_id": str(row.sample_id),
                            "trait": trait,
                            "model": model,
                            "predicted_log_abs_error": float(estimate),
                            "predicted_abs_error": float(
                                max(math.exp(float(estimate)) - self.config.error_floor, 0.0)
                            ),
                        })
        cv = pd.DataFrame(cv_rows)
        predictions = pd.DataFrame(target_rows)
        cv.to_csv(self.source_cv_path, index=False)
        predictions.to_csv(self.target_prediction_path, index=False, compression="gzip")
        if len(cv):
            comparison = cv.groupby(["trait", "model"], as_index=False).agg(
                source_lodo_log_mae=("absolute_log_error", "mean"),
                n=("absolute_log_error", "size"),
            )
            correlations = []
            for (trait, model), part in cv.groupby(["trait", "model"]):
                correlations.append({
                    "trait": trait,
                    "model": model,
                    "source_lodo_spearman": _safe_spearman(
                        part.predicted_log_abs_error, part.truth_log_abs_error
                    ),
                })
            comparison = comparison.merge(pd.DataFrame(correlations), on=["trait", "model"])
        else:
            comparison = pd.DataFrame()
        comparison.to_csv(self.model_comparison_path, index=False)
        return cv, predictions, comparison

    def _target_diagnostics(self, source: pd.DataFrame) -> pd.DataFrame:
        target = self._read_target_features()
        rows = []
        for (seed, domain), part in target.groupby(["seed", "domain"]):
            source_seed = source[source.seed == seed]
            row = {
                "seed": int(seed),
                "domain": domain,
                "n": int(len(part)),
                "coordinate_reliable_fraction": float(part.coordinate_reliable.mean()),
            }
            for metric in self.DIAGNOSTIC_METRICS:
                value = float(part[metric].median())
                null = source_seed[metric].to_numpy(float)
                center = float(np.nanmedian(null))
                scale = float(1.4826 * np.nanmedian(np.abs(null - center)))
                scale = max(scale, EPS)
                row[metric] = value
                row[f"{metric}_source_Z"] = (value - center) / scale
            rows.append(row)
        diagnostics = pd.DataFrame(rows)
        diagnostics.to_csv(self.target_diagnostic_path, index=False)
        return diagnostics

    def _verify_lock(self) -> dict[str, Any]:
        if not self.lock_path.is_file():
            raise RuntimeError("Run and freeze the label-free stage first")
        lock = json.loads(self.lock_path.read_text(encoding="utf-8"))
        if lock.get("status") != "complete_target_label_free_lock":
            raise RuntimeError("Invalid Exp31E lock status")
        if lock.get("target_labels_read") is not False:
            raise RuntimeError("Target-label firewall is invalid")
        for relative, expected in lock.get("artifact_sha256", {}).items():
            path = self.output_dir / relative
            if not path.is_file() or _sha256(path) != expected:
                raise RuntimeError(f"Locked artifact hash mismatch: {path}")
        return lock

    def run_label_free(self) -> dict[str, Any]:
        if self.lock_path.is_file():
            self._verify_lock()
            return json.loads(self.status_path.read_text(encoding="utf-8"))
        checkpoints = []
        for seed in self.config.seeds:
            if not self._seed_complete(seed):
                self._run_seed(seed)
            checkpoints.append(json.loads(
                (self.seed_dir / f"seed_{seed}" / "checkpoint.json").read_text(encoding="utf-8")
            ))
        pd.DataFrame(checkpoints).to_csv(self.checkpoint_path, index=False)
        source = self._read_source_features()
        _, specificity = self._construct_summaries(source)
        self._fit_risk_models(source)
        self._target_diagnostics(source)
        geometry = bool(specificity["numerical_geometry_gate"])
        state_specific = bool(specificity["observed_state_specificity_gate"])
        if geometry and state_specific:
            route = "continuous_geometry_and_observed_state_specificity_supported"
        elif geometry:
            route = "continuous_geometry_supported_but_observed_state_specificity_failed"
        else:
            route = "continuous_current_state_coordinate_numerically_unstable"
        status = {
            "schema": SCHEMA,
            "status": "complete_label_free_current_state_diagnosis",
            "route": route,
            "complete_seed_count": len(self.config.seeds),
            "target_domain_count": len(self.targets),
            "target_labels_read": False,
            "target_risk_predictions_frozen": True,
            "ready_for_postlabel": True,
            "numerical_geometry_gate": geometry,
            "observed_state_specificity_gate": state_specific,
            "specificity": specificity,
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
            "status": "complete_target_label_free_lock",
            "target_spectra_read": True,
            "target_labels_read": False,
            "complete_seed_count": len(self.config.seeds),
            "target_domain_count": len(self.targets),
            "artifact_sha256": artifacts,
        }
        _write_json(self.lock_path, lock)
        return status

    def _normalize_target_labels(self, target_labels):
        normalized = {}
        hashes = {}
        for domain, (labels, ids) in target_labels.items():
            value = labels.detach().float().cpu().contiguous()
            sample_ids = np.asarray(ids).astype(str)
            if value.ndim != 2 or value.shape[1] != 8 or len(value) != len(sample_ids):
                raise ValueError(f"Invalid target labels for {domain}")
            if len(pd.unique(sample_ids)) != len(sample_ids):
                raise ValueError(f"Duplicate target label IDs for {domain}")
            normalized[str(domain)] = (value.numpy(), sample_ids)
            hashes[str(domain)] = _tensor_sha256(value)
        if set(normalized) != set(self.targets):
            raise RuntimeError("Post-label domains differ from locked target registry")
        return normalized, hashes

    def _actual_target_errors(self, labels) -> pd.DataFrame:
        rows = []
        for seed in self.config.seeds:
            for domain in sorted(self.targets):
                feature = pd.read_csv(
                    self.sample_dir / f"seed_{seed}__{domain}.csv.gz",
                    dtype={"sample_id": str},
                )
                value, ids = labels[domain]
                label_frame = pd.DataFrame({"sample_id": ids.astype(str)})
                for trait_index, trait in enumerate(TRAITS):
                    label_frame[f"label_{trait}"] = value[:, trait_index]
                merged = feature.merge(
                    label_frame,
                    on="sample_id",
                    how="left",
                    validate="one_to_one",
                    indicator=True,
                )
                missing = merged["_merge"] != "both"
                if missing.any():
                    examples = merged.loc[missing, "sample_id"].astype(str).head(5).tolist()
                    raise RuntimeError(
                        f"Target label alignment lost {int(missing.sum())} sample IDs for "
                        f"{domain}; examples={examples}"
                    )
                merged = merged.drop(columns="_merge")
                for trait in TRAITS:
                    prediction = merged[f"mu_{trait}"].to_numpy(float)
                    truth = merged[f"label_{trait}"].to_numpy(float)
                    valid = np.isfinite(prediction) & np.isfinite(truth)
                    for sample_id, error in zip(
                        merged.loc[valid, "sample_id"], np.abs(prediction[valid] - truth[valid])
                    ):
                        rows.append({
                            "seed": int(seed),
                            "domain": domain,
                            "sample_id": str(sample_id),
                            "trait": trait,
                            "actual_abs_error": float(error),
                            "actual_log_abs_error": float(
                                math.log(float(error) + self.config.error_floor)
                            ),
                        })
        return pd.DataFrame(rows)

    def _bootstrap_domain_gain(self, table: pd.DataFrame, column: str) -> dict[str, float]:
        by_domain = table.groupby("domain")[column].mean().dropna()
        if len(by_domain) == 0:
            return {
                "mean": math.nan,
                "q025": math.nan,
                "q975": math.nan,
                "positive_domain_fraction": math.nan,
            }
        values = by_domain.to_numpy(float)
        rng = np.random.default_rng(self.config.seed + 900_001 + sum(map(ord, column)))
        bootstrap = np.empty(self.config.bootstrap_repeats, dtype=np.float32)
        for repeat in range(self.config.bootstrap_repeats):
            bootstrap[repeat] = np.mean(rng.choice(values, len(values), replace=True))
        return {
            "mean": float(np.mean(values)),
            "q025": float(np.quantile(bootstrap, 0.025)),
            "q975": float(np.quantile(bootstrap, 0.975)),
            "positive_domain_fraction": float(np.mean(values > 0)),
        }

    def run_postlabel(
        self, target_labels: Mapping[str, tuple[torch.Tensor, Sequence[str]]]
    ) -> dict[str, Any]:
        self._verify_lock()
        final_path = self.postlabel_dir / "final_status.json"
        if final_path.is_file():
            return json.loads(final_path.read_text(encoding="utf-8"))
        normalized, label_hashes = self._normalize_target_labels(target_labels)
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

        rows = []
        for (seed, domain, trait, model), part in analysis.groupby(
            ["seed", "domain", "trait", "model"]
        ):
            if len(part) < self.config.minimum_target_labels:
                continue
            threshold = float(part.predicted_abs_error.quantile(0.80))
            high = part.predicted_abs_error >= threshold
            lift = float(
                part.loc[high, "actual_abs_error"].mean()
                / max(float(part.actual_abs_error.mean()), EPS)
            )
            rows.append({
                "seed": int(seed),
                "domain": domain,
                "trait": trait,
                "model": model,
                "n": int(len(part)),
                "sample_spearman": _safe_spearman(
                    part.predicted_abs_error, part.actual_abs_error
                ),
                "log_error_mae": float(part.absolute_log_error.mean()),
                "top20_error_lift": lift,
                "predicted_error_mean": float(part.predicted_abs_error.mean()),
                "actual_error_mean": float(part.actual_abs_error.mean()),
                "actual_mse": float(np.mean(part.actual_abs_error.to_numpy(float) ** 2)),
            })
        evaluation = pd.DataFrame(rows)
        evaluation.to_csv(self.postlabel_dir / "target_domain_model_evaluation.csv", index=False)
        summary = evaluation.groupby(["trait", "model"], as_index=False).agg(
            macro_sample_spearman=("sample_spearman", "mean"),
            macro_log_error_mae=("log_error_mae", "mean"),
            macro_top20_error_lift=("top20_error_lift", "mean"),
            seed_domain_units=("domain", "size"),
            domains=("domain", "nunique"),
        )
        summary.to_csv(self.postlabel_dir / "target_model_comparison.csv", index=False)

        index = ["seed", "domain", "trait"]
        rho = evaluation.pivot_table(index=index, columns="model", values="sample_spearman")
        mae = evaluation.pivot_table(index=index, columns="model", values="log_error_mae")
        required = {
            "M1_nonphysical",
            "M2_closure_severity",
            "M5_current_state_J",
            "M6_shuffled_state_J",
        }
        comparison_columns = [
            *index,
            "rho_gain_current_over_nonphysical",
            "rho_gain_current_over_closure",
            "rho_gain_current_over_shuffled",
            "log_mae_gain_current_over_nonphysical",
            "log_mae_gain_current_over_closure",
            "log_mae_gain_current_over_shuffled",
        ]
        comparison = pd.DataFrame(columns=comparison_columns)
        if required.issubset(rho.columns) and required.issubset(mae.columns):
            comparison = pd.DataFrame({
                "rho_gain_current_over_nonphysical": (
                    rho["M5_current_state_J"] - rho["M1_nonphysical"]
                ),
                "rho_gain_current_over_closure": (
                    rho["M5_current_state_J"] - rho["M2_closure_severity"]
                ),
                "rho_gain_current_over_shuffled": (
                    rho["M5_current_state_J"] - rho["M6_shuffled_state_J"]
                ),
                "log_mae_gain_current_over_nonphysical": (
                    mae["M1_nonphysical"] - mae["M5_current_state_J"]
                ),
                "log_mae_gain_current_over_closure": (
                    mae["M2_closure_severity"] - mae["M5_current_state_J"]
                ),
                "log_mae_gain_current_over_shuffled": (
                    mae["M6_shuffled_state_J"] - mae["M5_current_state_J"]
                ),
            }).reset_index()
        comparison.to_csv(self.postlabel_dir / "paired_model_gains.csv", index=False)

        domain_rows = []
        for (seed, domain, trait, model), part in analysis.groupby(
            ["seed", "domain", "trait", "model"]
        ):
            if len(part) < self.config.minimum_target_labels:
                continue
            domain_rows.append({
                "seed": int(seed),
                "domain": domain,
                "trait": trait,
                "model": model,
                "predicted_risk": float(part.predicted_abs_error.mean()),
                "actual_mse": float(np.mean(part.actual_abs_error.to_numpy(float) ** 2)),
            })
        domain_risk = pd.DataFrame(domain_rows)
        domain_risk.to_csv(self.postlabel_dir / "domain_transfer_risk.csv", index=False)
        domain_summary_rows = []
        for (trait, model), part in domain_risk.groupby(["trait", "model"]):
            domain_summary_rows.append({
                "trait": trait,
                "model": model,
                "domain_risk_spearman": _safe_spearman(
                    part.predicted_risk, part.actual_mse
                ),
                "domains": int(part.domain.nunique()),
                "seed_domain_rows": int(len(part)),
            })
        domain_summary = pd.DataFrame(
            domain_summary_rows,
            columns=["trait", "model", "domain_risk_spearman", "domains", "seed_domain_rows"],
        )
        domain_summary.to_csv(self.postlabel_dir / "domain_transfer_risk_summary.csv", index=False)

        primary = comparison[comparison.trait == self.config.primary_trait].copy()
        n_domains = int(primary.domain.nunique()) if len(primary) else 0
        rho_nonphysical = self._bootstrap_domain_gain(
            primary, "rho_gain_current_over_nonphysical"
        ) if len(primary) else {}
        rho_baseline = self._bootstrap_domain_gain(
            primary, "rho_gain_current_over_closure"
        ) if len(primary) else {}
        rho_shuffle = self._bootstrap_domain_gain(
            primary, "rho_gain_current_over_shuffled"
        ) if len(primary) else {}
        mae_nonphysical = self._bootstrap_domain_gain(
            primary, "log_mae_gain_current_over_nonphysical"
        ) if len(primary) else {}
        mae_baseline = self._bootstrap_domain_gain(
            primary, "log_mae_gain_current_over_closure"
        ) if len(primary) else {}
        mae_shuffle = self._bootstrap_domain_gain(
            primary, "log_mae_gain_current_over_shuffled"
        ) if len(primary) else {}

        primary_domain = domain_summary[
            domain_summary.trait == self.config.primary_trait
        ].set_index("model")
        domain_predictive = bool(
            "M5_current_state_J" in primary_domain.index
            and "M2_closure_severity" in primary_domain.index
            and "M6_shuffled_state_J" in primary_domain.index
            and float(primary_domain.loc["M5_current_state_J", "domain_risk_spearman"]) > 0
            and float(primary_domain.loc["M5_current_state_J", "domain_risk_spearman"])
            > float(primary_domain.loc["M2_closure_severity", "domain_risk_spearman"])
            and float(primary_domain.loc["M5_current_state_J", "domain_risk_spearman"])
            > float(primary_domain.loc["M6_shuffled_state_J", "domain_risk_spearman"])
        )
        sample_predictive = bool(
            n_domains >= 3
            and rho_baseline.get("mean", math.nan) > 0
            and rho_shuffle.get("mean", math.nan) > 0
            and mae_baseline.get("mean", math.nan) > 0
            and mae_shuffle.get("mean", math.nan) > 0
            and rho_baseline.get("positive_domain_fraction", 0)
            >= self.config.prediction_positive_domain_fraction_gate
            and rho_shuffle.get("positive_domain_fraction", 0)
            >= self.config.prediction_positive_domain_fraction_gate
        )
        prelabel = json.loads(self.status_path.read_text(encoding="utf-8"))
        observed_state_specific = bool(prelabel.get("observed_state_specificity_gate"))
        geometry = bool(prelabel.get("numerical_geometry_gate"))
        if geometry and observed_state_specific and sample_predictive and domain_predictive:
            route = "same_model_current_state_physical_closure_supported"
        elif sample_predictive or domain_predictive:
            route = "risk_prediction_without_complete_state_specific_mechanism"
        elif geometry:
            route = "local_rtm_geometry_only_no_real_domain_prediction_support"
        else:
            route = "no_operational_current_state_coordinate"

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
            "status": "complete_postlabel_current_state_closure_test",
            "route": route,
            "primary_trait": self.config.primary_trait,
            "n_primary_domains": n_domains,
            "numerical_geometry_gate": geometry,
            "observed_state_specificity_gate": observed_state_specific,
            "sample_error_prediction_gate": sample_predictive,
            "domain_transfer_risk_gate": domain_predictive,
            "rho_gain_current_over_nonphysical": rho_nonphysical,
            "rho_gain_current_over_closure": rho_baseline,
            "rho_gain_current_over_shuffled": rho_shuffle,
            "log_mae_gain_current_over_nonphysical": mae_nonphysical,
            "log_mae_gain_current_over_closure": mae_baseline,
            "log_mae_gain_current_over_shuffled": mae_shuffle,
            "target_labels_read_after_lock": True,
            "claim_boundary": (
                "A positive route supports a same-model state-conditioned RTM risk "
                "diagnostic; it does not identify a causal single-trait change."
            ),
        }
        _write_json(final_path, status)
        return status


__all__ = [
    "Exp31EConfig",
    "Exp31ECurrentStateJacobian",
    "SCHEMA",
    "OUTPUT_NAME",
    "TRAITS",
    "BLOCKS",
]
