"""Exp31A source-only clean retraining for the same-model closure experiment.

This module deliberately contains no target-domain registry.  It trains a fresh
StructuredEncoderV12d_TraitSMC from source spectra only, selects checkpoints
with source validation domains, and supports memory-constrained AMP training
through micro-batches, gradient accumulation, and sequential backward passes.

The physical decoder is supplied by the notebook because its PROSPECT-PRO
coefficient tensors are constructed from the local/cloud data installation.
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
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


EXP31A_SCHEMA = "exp31a_source_only_clean_retrain_v1"
EPS = 1e-8


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(dict(payload)), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _torch_load(path: Path, *, map_location: torch.device) -> Any:
    """Load trusted, locally produced checkpoints across PyTorch versions."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _tensor_sha256(value: torch.Tensor) -> str:
    array = np.ascontiguousarray(value.detach().cpu().numpy())
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("utf-8"))
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _state_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().contiguous().cpu()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _spectrum_fingerprints(value: torch.Tensor, decimals: int = 6) -> set[bytes]:
    array = value.detach().cpu().numpy()
    if array.ndim == 3 and array.shape[1] == 1:
        array = array[:, 0]
    array = np.round(array.astype(np.float64), decimals).astype(np.float32)
    return {
        hashlib.sha256(np.ascontiguousarray(row).tobytes()).digest()
        for row in array
    }


@dataclass(frozen=True)
class Exp31ATrainConfig:
    seeds: tuple[int, ...] = (11, 22, 33, 44, 55)
    stage1_iters: int = 3000
    stage2_iters: int = 30000
    stage2_warmup_iters: int = 5000
    encoder_lr: float = 1e-4
    physics_lr: float = 1e-4
    weight_decay: float = 1e-4
    lambda_band_prior: float = 1e-3
    lambda_cycle: float = 0.1
    lambda_cw_rank: float = 1.0
    lambda_cw_mse: float = 0.3
    lambda_cw_nll: float = 0.1
    lambda_kl: float = 0.0
    labeled_micro_batch: int = 2
    labeled_accum_steps: int = 10
    unlabeled_micro_batch: int = 2
    unlabeled_accum_steps: int = 16
    cabo_micro_batch: int = 2
    cabo_accum_steps: int = 10
    validation_batch_size: int = 4
    validation_every: int = 500
    checkpoint_every: int = 500
    early_stop_checks: int = 10
    minimum_joint_iters_before_stop: int = 5000
    gradient_clip_norm: float = 1.0
    use_amp: bool = True
    amp_dtype: str = "float16"
    gradient_checkpointing: bool = True
    primary_validation_traits: tuple[int, ...] = (1, 2, 5)
    swir_start: int = 600
    base_seed: int = 20260812
    log_every: int = 50

    @property
    def total_iters(self) -> int:
        return int(self.stage1_iters + self.stage2_iters)


class Exp31ACleanRetrain:
    """Five-seed, source-only V12d training protocol."""

    def __init__(
        self,
        *,
        output_root: str | Path,
        device: torch.device,
        encoder_factory: Callable[[], torch.nn.Module],
        decoder_factory: Callable[[], torch.nn.Module],
        train_domains: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
        validation_domains: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
        unlabeled_source_domains: Mapping[str, torch.Tensor],
        cabo_domain: str,
        config: Exp31ATrainConfig,
        split_registry: pd.DataFrame | None = None,
    ) -> None:
        self.output_root = Path(output_root).expanduser().resolve()
        self.output_dir = self.output_root / "exp31a_source_only_models_v1"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.encoder_factory = encoder_factory
        self.decoder_factory = decoder_factory
        self.config = config
        self.cabo_domain = str(cabo_domain)
        self.train_domains = self._clean_labeled(train_domains, "train")
        self.validation_domains = self._clean_labeled(
            validation_domains, "validation"
        )
        self.unlabeled_source_domains = {
            str(name): self._spectra_cpu(value)
            for name, value in unlabeled_source_domains.items()
        }
        self.split_registry = (
            split_registry.copy()
            if split_registry is not None
            else pd.DataFrame()
        )
        if self.cabo_domain not in self.train_domains:
            raise ValueError(f"CABO domain {self.cabo_domain!r} is not in train_domains.")
        if len(self.train_domains) < 2 or len(self.validation_domains) < 2:
            raise ValueError("Exp31A requires multiple source train/validation domains.")
        if not self.unlabeled_source_domains:
            raise ValueError("Exp31A unlabeled source registry is empty.")
        self._preflight()
        self._write_or_validate_manifest()

    @staticmethod
    def _spectra_cpu(value: torch.Tensor) -> torch.Tensor:
        tensor = value.detach().float().cpu().contiguous()
        if tensor.ndim != 3 or tensor.shape[1:] != (1, 2001):
            raise ValueError(f"Expected spectra [N,1,2001], got {tuple(tensor.shape)}")
        if not torch.isfinite(tensor[tensor >= 0]).all():
            raise ValueError("Spectra contain non-finite values.")
        return tensor

    @classmethod
    def _clean_labeled(
        cls,
        domains: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
        role: str,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        output: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for name, (spectra, labels) in domains.items():
            x = cls._spectra_cpu(spectra)
            y = labels.detach().float().cpu().contiguous()
            if y.ndim != 2 or y.shape[1] != 8 or len(x) != len(y):
                raise ValueError(
                    f"Invalid {role} domain {name}: spectra={tuple(x.shape)}, "
                    f"labels={tuple(y.shape)}"
                )
            if not torch.isfinite(y).any():
                raise ValueError(f"{role} domain {name} has no finite labels.")
            output[str(name)] = (x, y)
        return output

    def _preflight(self) -> None:
        train_fp: dict[str, set[bytes]] = {
            name: _spectrum_fingerprints(value[0])
            for name, value in self.train_domains.items()
        }
        validation_fp: dict[str, set[bytes]] = {
            name: _spectrum_fingerprints(value[0])
            for name, value in self.validation_domains.items()
        }
        rows: list[dict[str, Any]] = []
        overlap_total = 0
        for train_name, left in train_fp.items():
            for val_name, right in validation_fp.items():
                overlap = len(left & right)
                overlap_total += overlap
                rows.append({
                    "train_domain": train_name,
                    "validation_domain": val_name,
                    "rounded_spectrum_overlap": overlap,
                })
        pd.DataFrame(rows).to_csv(
            self.output_dir / "data_overlap_audit.csv", index=False
        )
        if overlap_total:
            raise RuntimeError(
                f"Exp31A found {overlap_total} rounded spectrum overlaps between "
                "source train and source validation. Resolve the split before training."
            )
        if not self.split_registry.empty:
            self.split_registry.to_csv(
                self.output_dir / "source_split_registry.csv", index=False
            )

    def _manifest(self) -> dict[str, Any]:
        return {
            "schema": EXP31A_SCHEMA,
            "protocol": "source-only clean StructuredEncoderV12d retraining",
            "output_dir": str(self.output_dir),
            "config": asdict(self.config),
            "train_domains": {
                name: {
                    "n": len(value[0]),
                    "spectra_sha256": _tensor_sha256(value[0]),
                    "labels_sha256": _tensor_sha256(value[1]),
                    "finite_labels": torch.isfinite(value[1]).sum(0).tolist(),
                }
                for name, value in self.train_domains.items()
            },
            "validation_domains": {
                name: {
                    "n": len(value[0]),
                    "spectra_sha256": _tensor_sha256(value[0]),
                    "labels_sha256": _tensor_sha256(value[1]),
                    "finite_labels": torch.isfinite(value[1]).sum(0).tolist(),
                }
                for name, value in self.validation_domains.items()
            },
            "unlabeled_source_domains": {
                name: {"n": len(value), "spectra_sha256": _tensor_sha256(value)}
                for name, value in self.unlabeled_source_domains.items()
            },
            "cabo_domain": self.cabo_domain,
            "target_spectra_read": False,
            "target_labels_read": False,
            "old_encoder_checkpoint_loaded": False,
            "checkpoint_selection": "macro source-validation MSE for Cab, Car, Cw",
        }

    def _write_or_validate_manifest(self) -> None:
        path = self.output_dir / "protocol_manifest.json"
        payload = _jsonable(self._manifest())
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            if previous != payload:
                raise RuntimeError(
                    "Exp31A manifest/config/data changed. Use a new output directory "
                    "rather than mixing incompatible runs."
                )
        else:
            _write_json(path, payload)

    def _amp_enabled(self) -> bool:
        return bool(self.config.use_amp and self.device.type == "cuda")

    def _amp_dtype(self) -> torch.dtype:
        if self.config.amp_dtype.lower() == "bfloat16":
            return torch.bfloat16
        if self.config.amp_dtype.lower() == "float16":
            return torch.float16
        raise ValueError(f"Unsupported amp_dtype={self.config.amp_dtype!r}")

    def _autocast(self):
        if not self._amp_enabled():
            return nullcontext()
        return torch.autocast(
            device_type="cuda", dtype=self._amp_dtype(), enabled=True
        )

    def _new_scaler(self):
        enabled = bool(self._amp_enabled() and self._amp_dtype() == torch.float16)
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except (AttributeError, TypeError):
            return torch.cuda.amp.GradScaler(enabled=enabled)

    def _new_models(self, seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        encoder = self.encoder_factory().to(self.device)
        encoder.gradient_checkpointing = bool(
            self.config.gradient_checkpointing
        )
        decoder = self.decoder_factory().to(self.device)
        for parameter in decoder.parameters():
            parameter.requires_grad_(False)
        encoder.train()
        decoder.train()
        return encoder, decoder

    def _new_optimizers(self, encoder: torch.nn.Module):
        gate_names = {"gate_pig", "gate_comp", "gate_str", "gate_cw", "gate_car"}
        context = [
            parameter
            for name, parameter in encoder.named_parameters()
            if "ctx_gate" in name
        ]
        gates = [
            parameter
            for name, parameter in encoder.named_parameters()
            if name in gate_names
        ]
        other = [
            parameter
            for name, parameter in encoder.named_parameters()
            if "ctx_gate" not in name and name not in gate_names
        ]
        encoder_optimizer = torch.optim.AdamW(
            [
                {"params": other, "lr": self.config.encoder_lr},
                {"params": context, "lr": self.config.encoder_lr * 20.0},
                {"params": gates, "lr": self.config.encoder_lr * 10.0},
            ],
            weight_decay=self.config.weight_decay,
        )
        motif = list(encoder.motif_ctx.parameters())
        head = list(encoder.head_comp.parameters())
        physics_parameters = motif + head
        if len({id(p) for p in physics_parameters}) != len(physics_parameters):
            raise RuntimeError("Duplicate parameters in Exp31A physics optimizer.")
        physics_optimizer = torch.optim.AdamW(
            [
                {"params": motif, "lr": self.config.physics_lr * 0.1},
                {"params": head, "lr": self.config.physics_lr * 0.03},
            ],
            weight_decay=self.config.weight_decay,
        )
        return encoder_optimizer, physics_optimizer, physics_parameters

    @staticmethod
    def _sample_mapping(
        domains: Mapping[str, Any], batch_size: int, key: int
    ) -> tuple[str, Any, np.ndarray]:
        names = sorted(domains)
        rng = np.random.default_rng(int(key) % (2**63 - 1))
        name = names[int(rng.integers(0, len(names)))]
        value = domains[name]
        n = len(value[0]) if isinstance(value, tuple) else len(value)
        index = rng.integers(0, n, size=int(batch_size), endpoint=False)
        return name, value, index

    @staticmethod
    def _branch_key(seed: int, iteration: int, branch: int, micro: int) -> int:
        return (
            int(seed) * 100_000_007
            + int(iteration) * 1_000_003
            + int(branch) * 10_007
            + int(micro) * 101
        )

    def _sample_labeled(
        self, seed: int, iteration: int, branch: int, micro: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, value, index = self._sample_mapping(
            self.train_domains,
            self.config.labeled_micro_batch,
            self._branch_key(seed, iteration, branch, micro),
        )
        x, y = value
        index_t = torch.as_tensor(index, dtype=torch.long)
        return x[index_t].to(self.device), y[index_t].to(self.device)

    def _sample_unlabeled(
        self, seed: int, iteration: int, branch: int, micro: int
    ) -> torch.Tensor:
        _, value, index = self._sample_mapping(
            self.unlabeled_source_domains,
            self.config.unlabeled_micro_batch,
            self._branch_key(seed, iteration, branch, micro),
        )
        index_t = torch.as_tensor(index, dtype=torch.long)
        return value[index_t].to(self.device)

    def _sample_cabo(
        self, seed: int, iteration: int, branch: int, micro: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self.train_domains[self.cabo_domain]
        rng = np.random.default_rng(
            self._branch_key(seed, iteration, branch, micro)
        )
        index = rng.integers(
            0, len(x), size=self.config.cabo_micro_batch, endpoint=False
        )
        index_t = torch.as_tensor(index, dtype=torch.long)
        return x[index_t].to(self.device), y[index_t].to(self.device)

    @staticmethod
    def _decoder_output(decoder: torch.nn.Module, traits: torch.Tensor) -> torch.Tensor:
        # PROSPECT-PRO/torchrtm is kept in FP32 even when the encoder uses AMP.
        with torch.autocast(
            device_type=traits.device.type,
            enabled=False,
        ) if traits.device.type == "cuda" else nullcontext():
            result = decoder(traits.float())
        if isinstance(result, (tuple, list)):
            result = result[0]
        return result.float()

    def _supervised_loss(
        self,
        encoder: torch.nn.Module,
        x: torch.Tensor,
        target: torch.Tensor,
        *,
        include_band_prior: bool,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        with self._autocast():
            if include_band_prior and self.config.lambda_band_prior > 0:
                mu, logvar, kl, band_prior = encoder(
                    x,
                    return_kl=True,
                    return_band_prior_loss=True,
                )
            else:
                mu, logvar, kl = encoder(x, return_kl=True)
                band_prior = None
        mu = mu.float()
        logvar = logvar.float()
        target = target.float()
        non_cw = [0, 1, 2, 3, 4, 6, 7]
        valid = torch.isfinite(target[:, non_cw])
        if bool(valid.any()):
            difference = target[:, non_cw][valid] - mu[:, non_cw][valid]
            trait_nll = 0.5 * (
                difference.square() * (-logvar[:, non_cw][valid]).exp()
                + logvar[:, non_cw][valid]
            ).mean()
        else:
            trait_nll = mu.sum() * 0.0

        cw_valid = torch.isfinite(target[:, 5])
        if int(cw_valid.sum()) >= 2:
            p = mu[cw_valid, 5]
            t = target[cw_valid, 5]
            i, j = torch.triu_indices(len(p), len(p), offset=1, device=p.device)
            sign = (t[i] - t[j]).sign()
            keep = sign != 0
            cw_rank = (
                F.margin_ranking_loss(p[i][keep], p[j][keep], sign[keep], margin=0.01)
                if bool(keep.any())
                else mu.sum() * 0.0
            )
        else:
            cw_rank = mu.sum() * 0.0
        cw_mse = (
            F.mse_loss(mu[cw_valid, 5], target[cw_valid, 5])
            if bool(cw_valid.any())
            else mu.sum() * 0.0
        )
        if bool(cw_valid.any()):
            difference = target[cw_valid, 5] - mu[cw_valid, 5].detach()
            cw_nll = 0.5 * (
                difference.square() * (-logvar[cw_valid, 5]).exp()
                + logvar[cw_valid, 5]
            ).mean()
        else:
            cw_nll = mu.sum() * 0.0
        total = (
            trait_nll
            + self.config.lambda_cw_rank * cw_rank
            + self.config.lambda_cw_mse * cw_mse
            + self.config.lambda_cw_nll * cw_nll
            + self.config.lambda_kl * kl.float()
        )
        if band_prior is not None:
            total = total + self.config.lambda_band_prior * band_prior.float()
        metrics = {
            "trait_nll": float(trait_nll.detach()),
            "cw_rank": float(cw_rank.detach()),
            "cw_mse": float(cw_mse.detach()),
            "cw_nll": float(cw_nll.detach()),
            "kl": float(kl.detach()),
            "band_prior": (
                float(band_prior.detach()) if band_prior is not None else math.nan
            ),
        }
        return total, metrics

    def _warmup(self, iteration: int) -> float:
        if iteration < self.config.stage1_iters:
            return 0.0
        joint_iteration = iteration - self.config.stage1_iters
        return min(
            1.0,
            joint_iteration / max(1, self.config.stage2_warmup_iters),
        )

    def _training_step(
        self,
        *,
        seed: int,
        iteration: int,
        encoder: torch.nn.Module,
        decoder: torch.nn.Module,
        encoder_optimizer: torch.optim.Optimizer,
        physics_optimizer: torch.optim.Optimizer,
        physics_parameters: Sequence[torch.nn.Parameter],
        scaler: Any,
    ) -> dict[str, float]:
        config = self.config
        joint = iteration >= config.stage1_iters
        warmup = self._warmup(iteration)
        encoder.train()
        decoder.train()
        encoder_optimizer.zero_grad(set_to_none=True)
        supervised_values: list[float] = []
        last_supervised: dict[str, float] = {}
        for micro in range(config.labeled_accum_steps):
            x, target = self._sample_labeled(seed, iteration, 1, micro)
            loss, last_supervised = self._supervised_loss(
                encoder, x, target, include_band_prior=not joint
            )
            supervised_values.append(float(loss.detach()))
            scaler.scale(loss / config.labeled_accum_steps).backward()

        cycle_values: list[float] = []
        if joint and warmup > 0:
            for micro in range(config.unlabeled_accum_steps):
                x = self._sample_unlabeled(seed, iteration, 2, micro)
                with torch.no_grad(), self._autocast():
                    target_traits = encoder(x).float()
                with torch.no_grad():
                    reconstructed = self._decoder_output(decoder, target_traits)
                with self._autocast():
                    cycle_traits = encoder(reconstructed).float()
                cycle = F.mse_loss(cycle_traits, target_traits.detach())
                cycle_values.append(float(cycle.detach()))
                scaled = warmup * config.lambda_cycle * cycle
                scaler.scale(scaled / config.unlabeled_accum_steps).backward()

        if config.gradient_clip_norm > 0:
            scaler.unscale_(encoder_optimizer)
            torch.nn.utils.clip_grad_norm_(
                encoder.parameters(), config.gradient_clip_norm
            )
        scaler.step(encoder_optimizer)

        lab_recon_values: list[float] = []
        unl_recon_values: list[float] = []
        cabo_recon_values: list[float] = []
        if joint and warmup > 0:
            physics_optimizer.zero_grad(set_to_none=True)
            for micro in range(config.labeled_accum_steps):
                x, _ = self._sample_labeled(seed, iteration, 3, micro)
                with torch.no_grad(), self._autocast():
                    base_traits = encoder(x).float()
                with torch.no_grad():
                    approx = self._decoder_output(decoder, base_traits)
                    residual = (x.float() - approx).clamp(-0.5, 0.5)
                with self._autocast():
                    traits = encoder(x, r_residual=residual).float()
                reconstruction = self._decoder_output(decoder, traits)
                loss = F.mse_loss(reconstruction, x.float())
                lab_recon_values.append(float(loss.detach()))
                scaler.scale(
                    warmup * loss / config.labeled_accum_steps
                ).backward()

            for micro in range(config.unlabeled_accum_steps):
                x = self._sample_unlabeled(seed, iteration, 4, micro)
                with self._autocast():
                    traits = encoder(x).float()
                reconstruction = self._decoder_output(decoder, traits)
                loss = F.mse_loss(reconstruction, x.float())
                unl_recon_values.append(float(loss.detach()))
                scaler.scale(
                    warmup * loss / config.unlabeled_accum_steps
                ).backward()

            for micro in range(config.cabo_accum_steps):
                x, target = self._sample_cabo(seed, iteration, 5, micro)
                with self._autocast():
                    prediction = encoder(x).float()
                decoder_traits = torch.cat(
                    [
                        target[:, :3].float(),
                        prediction[:, 3:4],
                        torch.zeros_like(prediction[:, 4:5]),
                        target[:, 5:].float(),
                    ],
                    dim=1,
                )
                decoder_traits = torch.where(
                    torch.isfinite(decoder_traits), decoder_traits, prediction
                )
                reconstruction = self._decoder_output(decoder, decoder_traits)
                loss = F.mse_loss(
                    reconstruction[:, :, config.swir_start :],
                    x.float()[:, :, config.swir_start :],
                )
                cabo_recon_values.append(float(loss.detach()))
                scaler.scale(
                    warmup * loss / config.cabo_accum_steps
                ).backward()

            if config.gradient_clip_norm > 0:
                scaler.unscale_(physics_optimizer)
                torch.nn.utils.clip_grad_norm_(
                    physics_parameters, config.gradient_clip_norm
                )
            scaler.step(physics_optimizer)
        scaler.update()
        return {
            "iteration": float(iteration + 1),
            "joint": float(joint),
            "warmup": float(warmup),
            "supervised": float(np.mean(supervised_values)),
            "cycle": float(np.mean(cycle_values)) if cycle_values else 0.0,
            "lab_recon": (
                float(np.mean(lab_recon_values)) if lab_recon_values else 0.0
            ),
            "unl_recon": (
                float(np.mean(unl_recon_values)) if unl_recon_values else 0.0
            ),
            "cabo_recon": (
                float(np.mean(cabo_recon_values)) if cabo_recon_values else 0.0
            ),
            **last_supervised,
        }

    @torch.inference_mode()
    def evaluate(
        self, encoder: torch.nn.Module
    ) -> tuple[float, pd.DataFrame]:
        encoder.eval()
        rows: list[dict[str, Any]] = []
        for domain, (spectra, labels) in self.validation_domains.items():
            predictions: list[torch.Tensor] = []
            for start in range(0, len(spectra), self.config.validation_batch_size):
                x = spectra[
                    start : start + self.config.validation_batch_size
                ].to(self.device)
                with self._autocast():
                    predictions.append(encoder(x).float().cpu())
            prediction = torch.cat(predictions)
            for trait in range(8):
                valid = torch.isfinite(labels[:, trait])
                if not bool(valid.any()):
                    continue
                error = F.mse_loss(
                    prediction[valid, trait], labels[valid, trait]
                ).item()
                rows.append({
                    "domain": domain,
                    "trait_index": trait,
                    "n": int(valid.sum()),
                    "mse_normalized": float(error),
                    "primary": trait in self.config.primary_validation_traits,
                })
        table = pd.DataFrame(rows)
        primary = table.loc[table["primary"], "mse_normalized"]
        score = float(primary.mean()) if len(primary) else math.inf
        encoder.train()
        return score, table

    def constant_validation_score(self) -> float:
        train_labels = torch.cat([value[1] for value in self.train_domains.values()])
        means = []
        for trait in self.config.primary_validation_traits:
            valid = torch.isfinite(train_labels[:, trait])
            means.append(float(train_labels[valid, trait].mean()))
        center = dict(zip(self.config.primary_validation_traits, means))
        errors: list[float] = []
        for _, labels in self.validation_domains.values():
            for trait in self.config.primary_validation_traits:
                valid = torch.isfinite(labels[:, trait])
                if bool(valid.any()):
                    errors.append(float(torch.mean(
                        (labels[valid, trait] - center[trait]) ** 2
                    )))
        return float(np.mean(errors)) if errors else math.inf

    @staticmethod
    def _rng_payload() -> dict[str, Any]:
        return {
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
        }

    @staticmethod
    def _restore_rng(payload: Mapping[str, Any]) -> None:
        if payload.get("python_rng") is not None:
            random.setstate(payload["python_rng"])
        if payload.get("numpy_rng") is not None:
            np.random.set_state(payload["numpy_rng"])
        if payload.get("torch_rng") is not None:
            torch.set_rng_state(payload["torch_rng"].detach().cpu())
        if torch.cuda.is_available() and payload.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([
                value.detach().cpu() for value in payload["cuda_rng"]
            ])

    def _save_last(
        self,
        *,
        path: Path,
        seed: int,
        iteration: int,
        encoder: torch.nn.Module,
        decoder: torch.nn.Module,
        encoder_optimizer: torch.optim.Optimizer,
        physics_optimizer: torch.optim.Optimizer,
        scaler: Any,
        best_score: float,
        best_iteration: int,
        checks_without_improvement: int,
    ) -> None:
        torch.save(
            {
                "schema": EXP31A_SCHEMA,
                "seed": int(seed),
                "next_iteration": int(iteration + 1),
                "encoder_state_dict": encoder.state_dict(),
                "decoder_state_dict": decoder.state_dict(),
                "encoder_optimizer_state_dict": encoder_optimizer.state_dict(),
                "physics_optimizer_state_dict": physics_optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_score": float(best_score),
                "best_iteration": int(best_iteration),
                "checks_without_improvement": int(checks_without_improvement),
                **self._rng_payload(),
            },
            path,
        )

    def train_seed(self, seed: int, *, force_restart: bool = False) -> Path:
        seed = int(seed)
        if seed not in self.config.seeds:
            raise ValueError(f"Unregistered Exp31A seed: {seed}")
        seed_dir = self.output_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        last_path = seed_dir / "last.pt"
        best_path = seed_dir / "best.pt"
        status_path = seed_dir / "status.json"
        history_path = seed_dir / "history.csv"
        validation_path = seed_dir / "best_validation_metrics.csv"
        if status_path.exists() and not force_restart:
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if status.get("complete") is True and best_path.exists():
                print(f"[Exp31A] seed {seed} already complete; skip.")
                return best_path
        if force_restart and (last_path.exists() or status_path.exists()):
            raise RuntimeError(
                "force_restart cannot overwrite an existing formal seed directory. "
                "Move the old directory or use a new output version."
            )

        encoder, decoder = self._new_models(seed)
        encoder_optimizer, physics_optimizer, physics_parameters = (
            self._new_optimizers(encoder)
        )
        scaler = self._new_scaler()
        start = 0
        best_score = math.inf
        best_iteration = 0
        checks_without_improvement = 0
        history: list[dict[str, Any]] = []
        if history_path.exists():
            history = pd.read_csv(history_path).to_dict(orient="records")
        if last_path.exists():
            payload = _torch_load(last_path, map_location=self.device)
            if payload.get("schema") != EXP31A_SCHEMA or int(payload.get("seed")) != seed:
                raise RuntimeError(f"Invalid Exp31A resume checkpoint: {last_path}")
            encoder.load_state_dict(payload["encoder_state_dict"], strict=True)
            decoder.load_state_dict(payload["decoder_state_dict"], strict=True)
            encoder_optimizer.load_state_dict(
                payload["encoder_optimizer_state_dict"]
            )
            physics_optimizer.load_state_dict(
                payload["physics_optimizer_state_dict"]
            )
            scaler.load_state_dict(payload["scaler_state_dict"])
            start = int(payload["next_iteration"])
            best_score = float(payload["best_score"])
            best_iteration = int(payload["best_iteration"])
            checks_without_improvement = int(
                payload["checks_without_improvement"]
            )
            self._restore_rng(payload)
            print(f"[Exp31A] resume seed {seed} at iteration {start}.")

        constant_score = self.constant_validation_score()
        started = time.time()
        stopped_early = False
        for iteration in range(start, self.config.total_iters):
            metrics = self._training_step(
                seed=seed,
                iteration=iteration,
                encoder=encoder,
                decoder=decoder,
                encoder_optimizer=encoder_optimizer,
                physics_optimizer=physics_optimizer,
                physics_parameters=physics_parameters,
                scaler=scaler,
            )
            if (iteration + 1) % self.config.log_every == 0:
                elapsed = (time.time() - started) / 60.0
                print(
                    f"[seed {seed}] {iteration + 1}/{self.config.total_iters} "
                    f"sup={metrics['supervised']:.5f} "
                    f"cy={metrics['cycle']:.5f} "
                    f"phy={(metrics['lab_recon'] + metrics['unl_recon'] + metrics['cabo_recon']):.5f} "
                    f"minutes={elapsed:.1f}",
                    flush=True,
                )

            validate = (iteration + 1) % self.config.validation_every == 0
            checkpoint = (iteration + 1) % self.config.checkpoint_every == 0
            if validate:
                score, table = self.evaluate(encoder)
                improved = bool(np.isfinite(score) and score < best_score)
                if improved:
                    best_score = score
                    best_iteration = iteration + 1
                    checks_without_improvement = 0
                    torch.save(
                        {
                            "schema": EXP31A_SCHEMA,
                            "seed": seed,
                            "iteration": iteration + 1,
                            "source_validation_score": score,
                            "constant_validation_score": constant_score,
                            "encoder_state_dict": encoder.state_dict(),
                            "decoder_state_dict": decoder.state_dict(),
                            "encoder_state_sha256": _state_sha256(encoder),
                            "target_labels_read": False,
                        },
                        best_path,
                    )
                    table.to_csv(validation_path, index=False)
                else:
                    checks_without_improvement += 1
                history.append({
                    **metrics,
                    "seed": seed,
                    "validation_score": score,
                    "best_score": best_score,
                    "best_iteration": best_iteration,
                    "constant_validation_score": constant_score,
                    "checks_without_improvement": checks_without_improvement,
                })
                pd.DataFrame(history).to_csv(history_path, index=False)
                print(
                    f"  validation={score:.6f}, best={best_score:.6f}"
                    f"@{best_iteration}, constant={constant_score:.6f}",
                    flush=True,
                )

            if checkpoint or validate:
                self._save_last(
                    path=last_path,
                    seed=seed,
                    iteration=iteration,
                    encoder=encoder,
                    decoder=decoder,
                    encoder_optimizer=encoder_optimizer,
                    physics_optimizer=physics_optimizer,
                    scaler=scaler,
                    best_score=best_score,
                    best_iteration=best_iteration,
                    checks_without_improvement=checks_without_improvement,
                )

            joint_done = iteration + 1 - self.config.stage1_iters
            if (
                iteration + 1 >= self.config.stage1_iters
                and joint_done >= self.config.minimum_joint_iters_before_stop
                and checks_without_improvement >= self.config.early_stop_checks
            ):
                stopped_early = True
                print(f"[Exp31A] early stop seed {seed} at {iteration + 1}.")
                break

        if not best_path.exists():
            score, table = self.evaluate(encoder)
            best_score = score
            best_iteration = min(self.config.total_iters, max(start, 1))
            torch.save(
                {
                    "schema": EXP31A_SCHEMA,
                    "seed": seed,
                    "iteration": best_iteration,
                    "source_validation_score": score,
                    "constant_validation_score": constant_score,
                    "encoder_state_dict": encoder.state_dict(),
                    "decoder_state_dict": decoder.state_dict(),
                    "encoder_state_sha256": _state_sha256(encoder),
                    "target_labels_read": False,
                },
                best_path,
            )
            table.to_csv(validation_path, index=False)

        status = {
            "schema": EXP31A_SCHEMA,
            "seed": seed,
            "complete": True,
            "stopped_early": stopped_early,
            "best_iteration": best_iteration,
            "best_source_validation_score": best_score,
            "constant_validation_score": constant_score,
            "source_quality_gate_passed": bool(best_score < constant_score),
            "best_checkpoint": str(best_path.resolve()),
            "target_spectra_read": False,
            "target_labels_read": False,
            "elapsed_minutes_this_session": (time.time() - started) / 60.0,
        }
        _write_json(status_path, status)
        return best_path

    def memory_probe(self, seed: int = 11) -> pd.DataFrame:
        if self.device.type != "cuda":
            raise RuntimeError("Exp31A memory probe requires CUDA.")
        rows: list[dict[str, Any]] = []
        for phase, iteration in (
            ("stage1", 0),
            (
                "joint_full_warmup",
                self.config.stage1_iters + self.config.stage2_warmup_iters,
            ),
        ):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            encoder, decoder = self._new_models(seed)
            enc_opt, phy_opt, phy_params = self._new_optimizers(encoder)
            scaler = self._new_scaler()
            started = time.time()
            self._training_step(
                seed=seed,
                iteration=iteration,
                encoder=encoder,
                decoder=decoder,
                encoder_optimizer=enc_opt,
                physics_optimizer=phy_opt,
                physics_parameters=phy_params,
                scaler=scaler,
            )
            torch.cuda.synchronize()
            rows.append({
                "phase": phase,
                "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1024**3,
                "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1024**3,
                "elapsed_seconds": time.time() - started,
            })
            del encoder, decoder, enc_opt, phy_opt, phy_params, scaler
            gc.collect()
            torch.cuda.empty_cache()
        table = pd.DataFrame(rows)
        table.to_csv(self.output_dir / "memory_probe.csv", index=False)
        return table

    def train_all(self) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for seed in self.config.seeds:
            checkpoint = self.train_seed(seed)
            status_path = checkpoint.parent / "status.json"
            status = json.loads(status_path.read_text(encoding="utf-8"))
            rows.append(status)
        table = pd.DataFrame(rows)
        table.to_csv(self.output_dir / "five_seed_summary.csv", index=False)
        _write_json(
            self.output_dir / "five_seed_status.json",
            {
                "schema": EXP31A_SCHEMA,
                "complete_seed_count": int(table.complete.sum()),
                "quality_pass_seed_count": int(table.source_quality_gate_passed.sum()),
                "required_quality_pass_seed_count": 4,
                "ready_for_exp31b": bool(
                    table.complete.all()
                    and int(table.source_quality_gate_passed.sum()) >= 4
                ),
                "target_spectra_read": False,
                "target_labels_read": False,
            },
        )
        return table


__all__ = ["Exp31ATrainConfig", "Exp31ACleanRetrain", "EXP31A_SCHEMA"]
