"""Exp31A-aligned retraining for a frozen pure PROSPECT-5B decoder.

The eight-head Peng encoder, source split, five seeds, two-stage schedule,
effective batches, validation endpoint and early-stop rule are identical to the
registered Peng-PRO run.  Only the frozen physical decoder changes.  The bridge
maps the common eight-state chart to PROSPECT-5B by dropping Anth and combining
Prot + CBC into Cm.  No target/test domain is read.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import exp, pow, square
from torchrtm.leaf.fresnel import tav
from torchrtm.leaf.prospect import plate_torch
from torchrtm.utils import exp1

try:
    from pinn_paper_encoder_baseline import Peng2025PROAdaptedEncoder
    ENCODER_DEFINITION_SOURCE = "pinn_paper_encoder_baseline.py"
except ModuleNotFoundError as error:
    if error.name != "pinn_paper_encoder_baseline":
        raise

    class Peng2025PROAdaptedEncoder(torch.nn.Module):
        """Embedded copy used when the standalone baseline module is absent."""

        def __init__(self, input_size: int = 2001, hidden_size: int = 2001, output_size: int = 1, heads: int = 8) -> None:
            super().__init__()
            if output_size != 1 or heads != 8:
                raise ValueError("The registered PRO-adapted Peng encoder requires output_size=1 and heads=8")
            self.input_size = int(input_size)
            self.heads = int(heads)
            self.flatten = torch.nn.Flatten()
            self.attention_layers = torch.nn.ModuleList([
                torch.nn.Sequential(torch.nn.Linear(input_size, hidden_size, bias=False), torch.nn.Sigmoid())
                for _ in range(heads)
            ])
            self.end_layers = torch.nn.ModuleList([
                torch.nn.Sequential(torch.nn.Linear(hidden_size, output_size), torch.nn.Sigmoid())
                for _ in range(heads)
            ])
            self.final_layer = torch.nn.Sequential(torch.nn.Linear(heads, heads), torch.nn.Sigmoid())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            spectra = x[:, 0] if x.ndim == 3 and x.shape[1] == 1 else x
            if spectra.ndim != 2 or spectra.shape[1] != self.input_size:
                raise ValueError(f"Expected [B,2001] or [B,1,2001], received {tuple(x.shape)}")
            outputs = []
            for index in range(self.heads):
                weights = self.attention_layers[index](spectra)
                outputs.append(self.end_layers[index](weights * spectra))
            concatenated = self.flatten(torch.cat(outputs, dim=1))
            return self.final_layer(concatenated) * concatenated

    ENCODER_DEFINITION_SOURCE = "embedded fallback in retrain_peng_pro_adapted_encoder.py"

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "prospectpro_datasets"
PINN_ROOT = ROOT / "pinn_data_submission"
DEFAULT_OUTPUT = ROOT / "experiment_cross_decoder_20260910/peng_5b_exp31a_aligned_v1"
REFERENCE_SPLIT = ROOT / "experiment_v3_20260812/formal_24gb/exp31a_source_only_models_v1/source_split_registry.csv"
EXPECTED_SPLIT_SHA256 = "b768be45de684da9b07fb16043876ee877eff9d33db946f3895a6be0a9edfc38"
SCHEMA = "peng2025_5b_bridge_exp31a_aligned_v1"
LEGACY_COMPATIBLE_SCHEMA = "no_legacy_schema"
ENCODER_REFERENCE_SOURCE_SHA256 = "95e144533d0712cbb7b73e705f2577ad7f5fcc68dc2c4db63d67ed028e95d560"
TRAITS = ("N", "Cab", "Car", "Anth", "Brown", "Cw", "Prot", "CBC")
SEEDS = (11, 22, 33, 44, 55)
PRIMARY_TRAITS = (1, 2, 5)
X_MIN = np.asarray([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
X_MAX = np.asarray([5.0, 200.0, 50.0, 40.0, 2.0, 0.06, 0.005, 0.05], dtype=np.float64)
TRAIT_ALIASES = {
    0: {"n"}, 1: {"cab", "chl", "chlorophyll"},
    2: {"car", "carotenoid"}, 3: {"anth", "ant", "anthocyanin"},
    4: {"brown", "cbrown", "cbr"}, 5: {"cw", "ewa", "water"},
    6: {"prot", "protein"}, 7: {"cbc", "cellulose"},
}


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
    return np.asarray([hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest() for row in rounded])


def normalize_traits_torch(value: torch.Tensor, fitting: bool = True) -> torch.Tensor:
    upper = torch.as_tensor(X_MAX, dtype=value.dtype, device=value.device)
    lower = torch.as_tensor(X_MIN, dtype=value.dtype, device=value.device)
    return (value - lower) / (upper - lower) if fitting else value * (upper - lower) + lower


class Decoder(torch.nn.Module):
    """Frozen pure PROSPECT-5B decoder on the common eight-state chart.

    Input order is [N, Cab, Car, Anth, Brown, Cw, Prot, CBC].  PROSPECT-5B
    receives [N, Cab, Car, Brown, Cw, Cm], with Cm = Prot + CBC.  Anth is
    intentionally outside the 5B state space, so its decoder Jacobian column is
    exactly zero.  This is part of the registered decoder contrast.
    """

    def __init__(self) -> None:
        super().__init__()
        coefficient = pd.read_csv(PINN_ROOT / "CoefMat.csv", index_col=0).to_numpy(dtype=np.float64)
        if coefficient.ndim != 2 or coefficient.shape[1] != 7:
            raise RuntimeError(
                "PROSPECT-5B CoefMat.csv must contain l,n,Cab,Car,Cbrown,Cw,Cm"
            )
        self.register_buffer("alpha_angle", torch.tensor(40.0))
        self.register_buffer("absorption", torch.tensor(coefficient[:, 2:], dtype=torch.float32))
        self.register_buffer("refractive_n", torch.tensor(coefficient[:, 1], dtype=torch.float32))
        self.output_size = 2001

    def forward(self, normalized_traits: torch.Tensor) -> torch.Tensor:
        refractive = self.refractive_n[:self.output_size]
        absorption = self.absorption[:self.output_size]
        traits8 = normalize_traits_torch(normalized_traits, fitting=False)
        layers = traits8[:, 0]
        concentrations = torch.stack(
            (
                traits8[:, 1],                 # Cab
                traits8[:, 2],                 # Car
                traits8[:, 4],                 # Cbrown
                traits8[:, 5],                 # Cw
                traits8[:, 6] + traits8[:, 7], # Cm = Prot + CBC
            ),
            dim=1,
        )
        optical = torch.div(concentrations.T, layers).T
        t12 = tav(self.alpha_angle, refractive)
        tav90n = tav(torch.tensor(90.0, device=refractive.device), refractive)
        t21 = tav90n / pow(refractive, 2)
        r12, r21 = 1 - t12, 1 - t21
        xp = t12 / tav90n
        yp = xp * (tav90n - 1) + 1 - t12
        k_pd = torch.matmul(optical, absorption.t())
        transmittance = (1 - k_pd) * exp(-k_pd) + square(k_pd) * exp1(k_pd.detach().cpu()).to(k_pd.device).squeeze()
        rho = plate_torch(transmittance, r12, t12, t21, r21, xp, yp, layers, print_both=False)
        return rho.unsqueeze(1) if rho.ndim == 2 else rho


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha256(value: torch.Tensor) -> str:
    array = np.ascontiguousarray(value.detach().cpu().numpy())
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode())
    digest.update(str(array.dtype).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def state_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        array = np.ascontiguousarray(value.detach().cpu().numpy())
        digest.update(name.encode())
        digest.update(str(array.shape).encode())
        digest.update(str(array.dtype).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.write_text(json.dumps(dict(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def atomic_torch_save(payload: object, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


@dataclass(frozen=True)
class TrainConfig:
    seeds: tuple[int, ...] = SEEDS
    stage1_iters: int = 3_000
    stage2_iters: int = 30_000
    stage2_warmup_iters: int = 5_000
    encoder_lr: float = 1e-4
    weight_decay: float = 1e-4
    lambda_cycle: float = 0.1
    lambda_cw_rank: float = 1.0
    lambda_cw_mse: float = 0.3
    lambda_labelled_reconstruction: float = 1.0
    lambda_unlabelled_reconstruction: float = 1.0
    lambda_cabo_reconstruction: float = 1.0
    labelled_micro_batch: int = 2
    labelled_accum_steps: int = 10
    unlabelled_micro_batch: int = 2
    unlabelled_accum_steps: int = 16
    cabo_micro_batch: int = 2
    cabo_accum_steps: int = 10
    validation_batch_size: int = 4
    validation_every: int = 500
    checkpoint_every: int = 250
    early_stop_checks: int = 10
    minimum_joint_iters_before_stop: int = 5_000
    gradient_clip_norm: float = 1.0
    use_amp: bool = True
    amp_dtype: str = "float16"
    primary_validation_traits: tuple[int, ...] = PRIMARY_TRAITS
    swir_start: int = 600
    source_split_seed: int = 20260812
    log_every: int = 50

    @property
    def total_iters(self) -> int:
        return self.stage1_iters + self.stage2_iters

    @property
    def effective_labelled_batch(self) -> int:
        return self.labelled_micro_batch * self.labelled_accum_steps

    @property
    def effective_unlabelled_batch(self) -> int:
        return self.unlabelled_micro_batch * self.unlabelled_accum_steps

    @property
    def effective_cabo_batch(self) -> int:
        return self.cabo_micro_batch * self.cabo_accum_steps

    def __post_init__(self) -> None:
        if self.stage1_iters < 1 or self.stage2_iters < 1 or self.stage2_warmup_iters < 1:
            raise ValueError("Stage iteration counts must be positive")
        values = (
            self.labelled_micro_batch, self.labelled_accum_steps,
            self.unlabelled_micro_batch, self.unlabelled_accum_steps,
            self.cabo_micro_batch, self.cabo_accum_steps, self.validation_batch_size,
        )
        if min(values) < 1:
            raise ValueError("Batch and accumulation values must be positive")
        if self.amp_dtype not in {"float16", "bfloat16"}:
            raise ValueError("amp_dtype must be float16 or bfloat16")


def _group_split(group_keys, seed: int) -> tuple[np.ndarray, np.ndarray]:
    keys = np.asarray(group_keys).astype(str)
    unique = np.asarray(sorted(pd.unique(keys)))
    if len(unique) < 2:
        raise ValueError("Need at least two groups")
    rng = np.random.default_rng(seed)
    shuffled = unique[rng.permutation(len(unique))]
    count = min(len(unique) - 1, max(1, int(round(len(unique) * 0.20))))
    val_groups = set(shuffled[:count])
    val = np.asarray([key in val_groups for key in keys], dtype=bool)
    return ~val, val


def _subset(value: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.asarray(value)[np.asarray(mask, dtype=bool)]


def load_source_domains(source_split_seed: int = 20260812):
    """Rebuild the exact Exp31A source-only split and row registry."""
    cabo = DATA_ROOT / "paper_corrected"
    cabo_train_x = pd.read_csv(cabo / "train_spectra.csv", index_col=0)
    cabo_train_y = pd.read_csv(cabo / "train_traits.csv", index_col=0)
    cabo_val_x = pd.read_csv(cabo / "val_spectra.csv", index_col=0)
    cabo_val_y = pd.read_csv(cabo / "val_traits.csv", index_col=0)
    if not cabo_train_x.index.equals(cabo_train_y.index):
        raise RuntimeError("CABO train spectra/trait indices differ")
    if not cabo_val_x.index.equals(cabo_val_y.index):
        raise RuntimeError("CABO validation spectra/trait indices differ")

    lopex_x_df = pd.read_csv(PINN_ROOT / "lopex_spectra.csv", index_col=0)
    lopex_y_df = pd.read_csv(PINN_ROOT / "lopex_traits.csv", index_col=0)
    lopex_x, lopex_y = lopex_x_df.to_numpy()[:, :-50], map_traits(lopex_y_df)
    lopex_train, lopex_val = _group_split(spectrum_keys(lopex_x), source_split_seed + 1)

    angers_x_df = pd.read_csv(PINN_ROOT / "angers_spectra.csv", index_col=0)
    angers_y_df = pd.read_csv(PINN_ROOT / "anger_traits.csv", index_col=0)
    angers_x, angers_y = angers_x_df.to_numpy()[:, :-50], map_traits(angers_y_df)
    angers_train, angers_val = _group_split(spectrum_keys(angers_x), source_split_seed + 2)

    ifgg_x_df = pd.read_csv(PINN_ROOT / "ifgg_spectra.csv", index_col=0, sep=";")
    ifgg_y_df = pd.read_csv(PINN_ROOT / "ifgg_traitsv2.csv", index_col=0, sep=";").iloc[:, 1:]
    ifgg_y_df = ifgg_y_df.replace("#VALUE!", np.nan).apply(pd.to_numeric, errors="coerce")
    ifgg_x, ifgg_y = ifgg_x_df.iloc[:, :2001].to_numpy(), map_traits(ifgg_y_df)
    ifgg_train, ifgg_val = _group_split(ifgg_x_df.index.astype(str), source_split_seed + 3)

    uw_root = DATA_ROOT / "testing_cleaned_by_source/UW"
    uw_x_df = pd.read_csv(uw_root / "all_spectra.csv", index_col=0)
    uw_y_df = pd.read_csv(uw_root / "all_traits.csv", index_col=0)
    uw_ids = uw_x_df.index.intersection(uw_y_df.index, sort=False)
    uw_x_df, uw_y_df = uw_x_df.loc[uw_ids], uw_y_df.loc[uw_ids]
    uw_x, uw_y = uw_x_df.to_numpy(), map_traits(uw_y_df)
    uw_train, uw_val = _group_split(spectrum_keys(uw_x), source_split_seed + 4)

    train = {
        "CABO": (spectrum_tensor(cabo_train_x.to_numpy()), trait_tensor(cabo_train_y)),
        "Lopex": (spectrum_tensor(_subset(lopex_x, lopex_train)), trait_tensor(_subset(lopex_y, lopex_train))),
        "Angers": (spectrum_tensor(_subset(angers_x, angers_train)), trait_tensor(_subset(angers_y, angers_train))),
        "IFGG": (spectrum_tensor(_subset(ifgg_x, ifgg_train)), trait_tensor(_subset(ifgg_y, ifgg_train))),
        "UW": (spectrum_tensor(_subset(uw_x, uw_train)), trait_tensor(_subset(uw_y, uw_train))),
    }
    validation = {
        "CABO": (spectrum_tensor(cabo_val_x.to_numpy()), trait_tensor(cabo_val_y)),
        "Lopex": (spectrum_tensor(_subset(lopex_x, lopex_val)), trait_tensor(_subset(lopex_y, lopex_val))),
        "Angers": (spectrum_tensor(_subset(angers_x, angers_val)), trait_tensor(_subset(angers_y, angers_val))),
        "IFGG": (spectrum_tensor(_subset(ifgg_x, ifgg_val)), trait_tensor(_subset(ifgg_y, ifgg_val))),
        "UW": (spectrum_tensor(_subset(uw_x, uw_val)), trait_tensor(_subset(uw_y, uw_val))),
    }
    unlabelled = {name: train[name][0] for name in ("Lopex", "Angers", "IFGG", "UW")}

    rows: list[dict[str, str]] = []
    def register(domain: str, ids, train_mask=None) -> None:
        ids = np.asarray(ids).astype(str)
        roles = np.full(len(ids), "train", dtype=object) if train_mask is None else np.where(train_mask, "train", "validation")
        rows.extend({"domain": domain, "sample_id": sample_id, "role": str(role)} for sample_id, role in zip(ids, roles))

    register("CABO", cabo_train_x.index)
    rows.extend({"domain": "CABO", "sample_id": str(value), "role": "validation"} for value in cabo_val_x.index)
    register("Lopex", lopex_x_df.index, lopex_train)
    register("Angers", angers_x_df.index, angers_train)
    register("IFGG", np.arange(len(ifgg_x)), ifgg_train)
    register("UW", uw_ids, uw_train)
    return train, validation, unlabelled, pd.DataFrame(rows)


def verify_reference_split(registry: pd.DataFrame, reference: Path | None = None) -> dict[str, object]:
    reference = REFERENCE_SPLIT if reference is None else Path(reference)
    csv_bytes = registry.to_csv(index=False, lineterminator="\n").encode("utf-8")
    actual_hash = hashlib.sha256(csv_bytes).hexdigest()
    if actual_hash != EXPECTED_SPLIT_SHA256:
        raise RuntimeError(
            f"Regenerated source split hash {actual_hash} differs from frozen Exp31A hash {EXPECTED_SPLIT_SHA256}"
        )
    result: dict[str, object] = {
        "reference_path": str(reference),
        "reference_present": reference.is_file(),
        "exact_hash_match": True,
        "registry_sha256": actual_hash,
        "rows": len(registry),
    }
    if reference.is_file():
        expected = pd.read_csv(reference, dtype=str).astype(str).reset_index(drop=True)
        actual = registry.astype(str).reset_index(drop=True)
        same = list(actual.columns) == list(expected.columns) and actual.equals(expected)
        result.update(exact_row_match=bool(same), reference_sha256=sha256_file(reference))
        if not same:
            raise RuntimeError("Regenerated source split differs from frozen Exp31A registry")
    return result


def _sample_mapping(domains: Mapping[str, Any], batch: int, key: int):
    names = sorted(domains)
    rng = np.random.default_rng(int(key) % (2**63 - 1))
    name = names[int(rng.integers(0, len(names)))]
    value = domains[name]
    count = len(value[0]) if isinstance(value, tuple) else len(value)
    index = torch.as_tensor(rng.integers(0, count, size=batch), dtype=torch.long)
    return value, index


def _branch_key(seed: int, iteration: int, branch: int, micro: int) -> int:
    return seed * 100_000_007 + iteration * 1_000_003 + branch * 10_007 + micro * 101


def _masked_mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    valid = torch.isfinite(target)
    return F.mse_loss(prediction[valid], target[valid]) if bool(valid.any()) else prediction.sum() * 0.0


class PengAlignedTrainer:
    def __init__(self, config: TrainConfig, output: Path, device: torch.device, train, validation, unlabelled, split_registry: pd.DataFrame) -> None:
        self.config, self.device = config, device
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.train, self.validation, self.unlabelled = train, validation, unlabelled
        self.split_registry = split_registry
        self.split_check = verify_reference_split(split_registry)
        split_registry.to_csv(self.output / "source_split_registry.csv", index=False, lineterminator="\n")
        self._audit_overlap()
        self.upgraded_from_v2 = False
        self._write_or_check_manifest()

    def _amp_enabled(self) -> bool:
        return bool(self.config.use_amp and self.device.type == "cuda")

    def _autocast(self):
        if not self._amp_enabled():
            return nullcontext()
        dtype = torch.float16 if self.config.amp_dtype == "float16" else torch.bfloat16
        return torch.autocast(device_type="cuda", dtype=dtype)

    def _new_scaler(self):
        enabled = self._amp_enabled() and self.config.amp_dtype == "float16"
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except (AttributeError, TypeError):
            return torch.cuda.amp.GradScaler(enabled=enabled)

    @staticmethod
    def _decoder_output(decoder, traits: torch.Tensor) -> torch.Tensor:
        context = torch.autocast(device_type="cuda", enabled=False) if traits.device.type == "cuda" else nullcontext()
        with context:
            output = decoder(traits.float())
        if isinstance(output, (tuple, list)):
            output = output[0]
        return output.float()

    def _sample_labeled(self, seed: int, iteration: int, branch: int, micro: int, *, cabo: bool = False):
        if cabo:
            x, y = self.train["CABO"]
            rng = np.random.default_rng(_branch_key(seed, iteration, branch, micro))
            index = torch.as_tensor(rng.integers(0, len(x), size=self.config.cabo_micro_batch), dtype=torch.long)
        else:
            value, index = _sample_mapping(self.train, self.config.labelled_micro_batch, _branch_key(seed, iteration, branch, micro))
            x, y = value
        return x[index].to(self.device), y[index].to(self.device)

    def _sample_unlabelled(self, seed: int, iteration: int, branch: int, micro: int):
        value, index = _sample_mapping(self.unlabelled, self.config.unlabelled_micro_batch, _branch_key(seed, iteration, branch, micro))
        return value[index].to(self.device)

    def _supervised_loss(self, prediction: torch.Tensor, target: torch.Tensor):
        non_cw = (0, 1, 2, 3, 4, 6, 7)
        trait_mse_half = 0.5 * _masked_mse(prediction[:, non_cw], target[:, non_cw])
        valid = torch.isfinite(target[:, 5])
        cw_mse = F.mse_loss(prediction[valid, 5], target[valid, 5]) if bool(valid.any()) else prediction.sum() * 0.0
        if int(valid.sum()) >= 2:
            p, t = prediction[valid, 5], target[valid, 5]
            left, right = torch.triu_indices(len(p), len(p), offset=1, device=p.device)
            sign = (t[left] - t[right]).sign()
            keep = sign != 0
            cw_rank = F.margin_ranking_loss(p[left][keep], p[right][keep], sign[keep], margin=0.01) if bool(keep.any()) else prediction.sum() * 0.0
        else:
            cw_rank = prediction.sum() * 0.0
        total = trait_mse_half + self.config.lambda_cw_rank * cw_rank + self.config.lambda_cw_mse * cw_mse
        return total, {
            "trait_mse_half": float(trait_mse_half.detach()),
            "cw_rank": float(cw_rank.detach()),
            "cw_mse": float(cw_mse.detach()),
        }

    def _warmup(self, iteration: int) -> float:
        if iteration < self.config.stage1_iters:
            return 0.0
        return min(1.0, (iteration - self.config.stage1_iters) / self.config.stage2_warmup_iters)

    def _training_step(self, seed, iteration, encoder, decoder, optimizer, scaler):
        config = self.config
        joint = iteration >= config.stage1_iters
        warmup = self._warmup(iteration)
        encoder.train()
        optimizer.zero_grad(set_to_none=True)
        values: dict[str, list[float]] = {name: [] for name in ("supervised", "cycle", "lab_recon", "unl_recon", "cabo_recon")}
        details: dict[str, float] = {}

        for micro in range(config.labelled_accum_steps):
            x, target = self._sample_labeled(seed, iteration, 1, micro)
            with self._autocast():
                prediction = encoder(x).float()
                loss, details = self._supervised_loss(prediction, target.float())
            values["supervised"].append(float(loss.detach()))
            scaler.scale(loss / config.labelled_accum_steps).backward()

        if joint and warmup > 0:
            for micro in range(config.unlabelled_accum_steps):
                x = self._sample_unlabelled(seed, iteration, 2, micro)
                with torch.no_grad(), self._autocast():
                    target_traits = encoder(x).float()
                with torch.no_grad():
                    reconstructed = self._decoder_output(decoder, target_traits)
                with self._autocast():
                    cycled = encoder(reconstructed).float()
                    loss = F.mse_loss(cycled, target_traits)
                values["cycle"].append(float(loss.detach()))
                scaler.scale(warmup * config.lambda_cycle * loss / config.unlabelled_accum_steps).backward()

            for micro in range(config.labelled_accum_steps):
                x, _ = self._sample_labeled(seed, iteration, 3, micro)
                with self._autocast():
                    traits = encoder(x).float()
                reconstructed = self._decoder_output(decoder, traits)
                loss = F.mse_loss(reconstructed, x.float())
                values["lab_recon"].append(float(loss.detach()))
                scaler.scale(warmup * config.lambda_labelled_reconstruction * loss / config.labelled_accum_steps).backward()

            for micro in range(config.unlabelled_accum_steps):
                x = self._sample_unlabelled(seed, iteration, 4, micro)
                with self._autocast():
                    traits = encoder(x).float()
                reconstructed = self._decoder_output(decoder, traits)
                loss = F.mse_loss(reconstructed, x.float())
                values["unl_recon"].append(float(loss.detach()))
                scaler.scale(warmup * config.lambda_unlabelled_reconstruction * loss / config.unlabelled_accum_steps).backward()

            for micro in range(config.cabo_accum_steps):
                x, target = self._sample_labeled(seed, iteration, 5, micro, cabo=True)
                with self._autocast():
                    prediction = encoder(x).float()
                decoder_traits = torch.cat([
                    target[:, :3].float(), prediction[:, 3:4], torch.zeros_like(prediction[:, 4:5]), target[:, 5:].float(),
                ], dim=1)
                decoder_traits = torch.where(torch.isfinite(decoder_traits), decoder_traits, prediction)
                reconstructed = self._decoder_output(decoder, decoder_traits)
                loss = F.mse_loss(reconstructed[:, :, config.swir_start:], x.float()[:, :, config.swir_start:])
                values["cabo_recon"].append(float(loss.detach()))
                scaler.scale(warmup * config.lambda_cabo_reconstruction * loss / config.cabo_accum_steps).backward()

        if config.gradient_clip_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), config.gradient_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        means = {name: float(np.mean(items)) if items else 0.0 for name, items in values.items()}
        return {"iteration": iteration + 1, "joint": int(joint), "warmup": warmup, **means, **details}

    @torch.inference_mode()
    def evaluate(self, encoder, decoder=None):
        encoder.eval()
        rows = []
        for domain, (spectra, labels) in self.validation.items():
            predictions = []
            reconstruction_sum = 0.0
            reconstruction_count = 0
            for start in range(0, len(spectra), self.config.validation_batch_size):
                x = spectra[start:start + self.config.validation_batch_size].to(self.device)
                with self._autocast():
                    prediction_batch = encoder(x).float()
                predictions.append(prediction_batch.cpu())
                if decoder is not None:
                    reconstructed = self._decoder_output(decoder, prediction_batch)
                    reconstruction_sum += float(F.mse_loss(reconstructed, x.float(), reduction="sum"))
                    reconstruction_count += x.numel()
            prediction = torch.cat(predictions)
            reconstruction_mse = (
                reconstruction_sum / reconstruction_count if reconstruction_count else math.nan
            )
            for trait in range(8):
                valid = torch.isfinite(labels[:, trait])
                if bool(valid.any()):
                    rows.append({
                        "domain": domain, "trait_index": trait, "trait": TRAITS[trait],
                        "n": int(valid.sum()),
                        "mse_normalized": float(F.mse_loss(prediction[valid, trait], labels[valid, trait])),
                        "domain_reconstruction_mse": reconstruction_mse,
                        "primary": trait in self.config.primary_validation_traits,
                    })
        table = pd.DataFrame(rows)
        primary = table.loc[table.primary, "mse_normalized"]
        encoder.train()
        return (float(primary.mean()) if len(primary) else math.inf), table

    def constant_validation_score(self) -> float:
        labels = torch.cat([value[1] for value in self.train.values()])
        centers = {}
        for trait in self.config.primary_validation_traits:
            valid = torch.isfinite(labels[:, trait])
            centers[trait] = float(labels[valid, trait].mean())
        errors = []
        for _, target in self.validation.values():
            for trait in self.config.primary_validation_traits:
                valid = torch.isfinite(target[:, trait])
                if bool(valid.any()):
                    errors.append(float(torch.mean((target[valid, trait] - centers[trait]) ** 2)))
        return float(np.mean(errors)) if errors else math.inf

    def _audit_overlap(self) -> None:
        def fingerprints(tensor):
            array = tensor[:, 0].numpy()
            rounded = np.round(array.astype(np.float64), 6).astype(np.float32)
            return {hashlib.sha256(np.ascontiguousarray(row).tobytes()).digest() for row in rounded}

        rows, total = [], 0
        train_fp = {name: fingerprints(value[0]) for name, value in self.train.items()}
        val_fp = {name: fingerprints(value[0]) for name, value in self.validation.items()}
        for train_name, left in train_fp.items():
            for val_name, right in val_fp.items():
                overlap = len(left & right)
                total += overlap
                rows.append({"train_domain": train_name, "validation_domain": val_name, "rounded_spectrum_overlap": overlap})
        pd.DataFrame(rows).to_csv(self.output / "data_overlap_audit.csv", index=False)
        if total:
            raise RuntimeError(f"Found {total} train/validation spectrum overlaps")

    def _manifest(self):
        config = self.config
        return {
            "schema": SCHEMA,
            "protocol": "Exp31A-aligned Peng2025 frozen pure PROSPECT-5B decoder comparator",
            "config": asdict(config),
            "iteration_semantics": "optimizer updates; domain-balanced sampling has no canonical epoch",
            "effective_batches": {
                "labelled": config.effective_labelled_batch,
                "unlabelled": config.effective_unlabelled_batch,
                "cabo": config.effective_cabo_batch,
            },
            "encoder": "Peng2025PROAdaptedEncoder",
            "encoder_trainable_parameters": sum(p.numel() for p in Peng2025PROAdaptedEncoder().parameters()),
            "decoder": "fixed pure PROSPECT-5B bridge Decoder",
            "decoder_state_bridge": {
                "input": list(TRAITS),
                "five_b": ["N", "Cab", "Car", "Brown", "Cw", "Cm"],
                "Cm": "Prot + CBC in physical g/cm2 units",
                "Anth": "ignored by PROSPECT-5B; exact zero Jacobian column",
                "coefficient_sha256": sha256_file(PINN_ROOT / "CoefMat.csv"),
            },
            "trait_order": list(TRAITS),
            "checkpoint_selection": "macro source-validation normalized MSE for Cab, Car, Cw",
            "source_split": {
                "registry_sha256": EXPECTED_SPLIT_SHA256,
                "rows": 3766,
                "exact_hash_match_required": True,
            },
            "train_domains": {
                name: {"n": len(x), "spectra_sha256": tensor_sha256(x), "traits_sha256": tensor_sha256(y)}
                for name, (x, y) in self.train.items()
            },
            "validation_domains": {
                name: {"n": len(x), "spectra_sha256": tensor_sha256(x), "traits_sha256": tensor_sha256(y)}
                for name, (x, y) in self.validation.items()
            },
            "unlabelled_source_domains": {
                name: {"n": len(x), "spectra_sha256": tensor_sha256(x)} for name, x in self.unlabelled.items()
            },
            "common_objectives": [
                "deterministic observed-trait loss", "Cw pairwise rank plus MSE",
                "cycle consistency", "labelled and unlabelled PROSPECT-5B reconstruction",
                "CABO SWIR reconstruction",
            ],
            "unavailable_v12d_mechanisms": [
                "learned log-variance/NLL", "TraitSMC", "band prior", "residual input",
                "motif/head optimizer groups",
            ],
            "target_spectra_read": False,
            "target_labels_read": False,
            "old_checkpoint_loaded": False,
            "code_sha256": sha256_file(Path(__file__)),
            "encoder_reference_source_sha256": ENCODER_REFERENCE_SOURCE_SHA256,
        }

    def _write_or_check_manifest(self) -> None:
        path = self.output / "protocol_manifest.json"
        # Normalize tuples and NumPy-compatible scalars exactly as they appear
        # after JSON serialization, so reopening an unchanged run can resume.
        manifest = json.loads(json.dumps(self._manifest(), ensure_ascii=False))
        if path.is_file():
            previous = json.loads(path.read_text(encoding="utf-8"))
            if previous != manifest:
                stable_keys = (
                    "config", "iteration_semantics", "effective_batches", "encoder",
                    "encoder_trainable_parameters", "decoder", "trait_order",
                    "checkpoint_selection", "train_domains", "validation_domains",
                    "unlabelled_source_domains", "common_objectives",
                    "unavailable_v12d_mechanisms", "target_spectra_read",
                    "target_labels_read", "old_checkpoint_loaded",
                )
                compatible_v2 = (
                    previous.get("schema") == LEGACY_COMPATIBLE_SCHEMA
                    and all(previous.get(key) == manifest.get(key) for key in stable_keys)
                )
                if not compatible_v2:
                    changed = [key for key in stable_keys if previous.get(key) != manifest.get(key)]
                    raise RuntimeError(
                        "Protocol/data/training configuration changed; use a new output directory. "
                        f"Changed stable fields: {changed}"
                    )
                backup = self.output / "protocol_manifest_v2_before_upgrade.json"
                if not backup.is_file():
                    write_json(backup, previous)
                write_json(path, manifest)
                self.upgraded_from_v2 = True
                print("Validated and upgraded the compatible v2 manifest in place; checkpoints will resume.", flush=True)
        else:
            write_json(path, manifest)

    @staticmethod
    def _rng_payload():
        return {
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }

    @staticmethod
    def _restore_rng(payload) -> None:
        if payload.get("python_rng") is not None:
            random.setstate(payload["python_rng"])
        if payload.get("numpy_rng") is not None:
            np.random.set_state(payload["numpy_rng"])
        if payload.get("torch_rng") is not None:
            torch.set_rng_state(payload["torch_rng"].cpu())
        if torch.cuda.is_available() and payload.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([value.cpu() for value in payload["cuda_rng"]])

    def train_seed(self, seed: int):
        if seed not in self.config.seeds:
            raise ValueError(f"Unregistered seed {seed}")
        seed_dir = self.output / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        last_path, best_path = seed_dir / "last.pt", seed_dir / "best.pt"
        status_path = seed_dir / "status.json"
        history_path = seed_dir / "history.csv"
        validation_path = seed_dir / "best_validation_metrics.csv"
        if status_path.is_file() and best_path.is_file():
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if status.get("complete") is True:
                print(f"seed {seed} already complete; skip", flush=True)
                return best_path

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        encoder = Peng2025PROAdaptedEncoder().to(self.device)
        decoder = Decoder().to(self.device).eval()
        for parameter in decoder.parameters():
            parameter.requires_grad_(False)
        optimizer = torch.optim.AdamW(encoder.parameters(), lr=self.config.encoder_lr, weight_decay=self.config.weight_decay)
        scaler = self._new_scaler()
        start, best_score, best_iteration, checks = 0, math.inf, 0, 0
        history = pd.read_csv(history_path).to_dict("records") if history_path.is_file() else []
        if last_path.is_file():
            payload = torch.load(last_path, map_location=self.device, weights_only=False)
            if payload.get("schema") not in {SCHEMA, LEGACY_COMPATIBLE_SCHEMA} or int(payload.get("seed", -1)) != seed:
                raise RuntimeError(f"Invalid resume checkpoint {last_path}")
            encoder.load_state_dict(payload["encoder_state_dict"], strict=True)
            optimizer.load_state_dict(payload["optimizer_state_dict"])
            scaler.load_state_dict(payload["scaler_state_dict"])
            start = int(payload["next_iteration"])
            best_score = float(payload["best_score"])
            best_iteration = int(payload["best_iteration"])
            checks = int(payload["checks_without_improvement"])
            self._restore_rng(payload)
            print(f"resume seed {seed} at iteration {start}", flush=True)

        constant_score = self.constant_validation_score()
        started, stopped_early = time.time(), False
        for iteration in range(start, self.config.total_iters):
            values = self._training_step(seed, iteration, encoder, decoder, optimizer, scaler)
            if (iteration + 1) % self.config.log_every == 0:
                print(
                    f"[seed {seed}] {iteration + 1}/{self.config.total_iters} "
                    f"sup={values['supervised']:.6f} cy={values['cycle']:.6f} "
                    f"recon={values['lab_recon'] + values['unl_recon'] + values['cabo_recon']:.6f}", flush=True,
                )

            validate_now = (iteration + 1) % self.config.validation_every == 0
            checkpoint_now = (iteration + 1) % self.config.checkpoint_every == 0
            if validate_now:
                score, table = self.evaluate(encoder, decoder)
                if np.isfinite(score) and score < best_score:
                    best_score, best_iteration, checks = score, iteration + 1, 0
                    atomic_torch_save({
                        "schema": SCHEMA, "seed": seed, "iteration": iteration + 1,
                        "source_validation_score": score,
                        "constant_validation_score": constant_score,
                        "encoder_state_dict": encoder.state_dict(),
                        "encoder_state_sha256": state_sha256(encoder),
                        "target_spectra_read": False, "target_labels_read": False,
                    }, best_path)
                    table.to_csv(validation_path, index=False)
                else:
                    checks += 1
                history.append({
                    **values, "seed": seed, "validation_score": score,
                    "best_score": best_score, "best_iteration": best_iteration,
                    "constant_validation_score": constant_score,
                    "checks_without_improvement": checks,
                })
                pd.DataFrame(history).to_csv(history_path, index=False)
                print(f"  validation={score:.6f}, best={best_score:.6f}@{best_iteration}, constant={constant_score:.6f}", flush=True)

            if checkpoint_now or validate_now:
                atomic_torch_save({
                    "schema": SCHEMA, "seed": seed, "next_iteration": iteration + 1,
                    "encoder_state_dict": encoder.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "best_score": best_score, "best_iteration": best_iteration,
                    "checks_without_improvement": checks, **self._rng_payload(),
                }, last_path)

            joint_done = iteration + 1 - self.config.stage1_iters
            if (iteration + 1 >= self.config.stage1_iters and
                    joint_done >= self.config.minimum_joint_iters_before_stop and
                    checks >= self.config.early_stop_checks):
                stopped_early = True
                print(f"early stop seed {seed} at {iteration + 1}", flush=True)
                break

        if not best_path.is_file():
            score, table = self.evaluate(encoder, decoder)
            best_score, best_iteration = score, min(self.config.total_iters, max(start, 1))
            atomic_torch_save({
                "schema": SCHEMA, "seed": seed, "iteration": best_iteration,
                "source_validation_score": score,
                "constant_validation_score": constant_score,
                "encoder_state_dict": encoder.state_dict(),
                "encoder_state_sha256": state_sha256(encoder),
                "target_spectra_read": False, "target_labels_read": False,
            }, best_path)
            table.to_csv(validation_path, index=False)

        write_json(status_path, {
            "schema": SCHEMA, "seed": seed, "complete": True,
            "stopped_early": stopped_early, "best_iteration": best_iteration,
            "best_source_validation_score": best_score,
            "constant_validation_score": constant_score,
            "source_quality_gate_passed": bool(best_score < constant_score),
            "best_checkpoint": str(best_path.resolve()),
            "best_checkpoint_sha256": sha256_file(best_path),
            "target_spectra_read": False, "target_labels_read": False,
            "elapsed_minutes_this_session": (time.time() - started) / 60.0,
        })
        return best_path

    def memory_probe(self, seed: int = 11):
        if self.device.type != "cuda":
            raise RuntimeError("Memory probe requires CUDA")
        rows = []
        probes = (
            ("stage1", 0),
            ("stage2_full_warmup", self.config.stage1_iters + self.config.stage2_warmup_iters),
        )
        for phase, iteration in probes:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            encoder = Peng2025PROAdaptedEncoder().to(self.device)
            decoder = Decoder().to(self.device).eval()
            for parameter in decoder.parameters():
                parameter.requires_grad_(False)
            optimizer = torch.optim.AdamW(encoder.parameters(), lr=self.config.encoder_lr, weight_decay=self.config.weight_decay)
            scaler = self._new_scaler()
            started = time.time()
            self._training_step(seed, iteration, encoder, decoder, optimizer, scaler)
            torch.cuda.synchronize()
            rows.append({
                "phase": phase,
                "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1024**3,
                "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1024**3,
                "elapsed_seconds": time.time() - started,
            })
            del encoder, decoder, optimizer, scaler
            gc.collect()
            torch.cuda.empty_cache()
        table = pd.DataFrame(rows)
        table.to_csv(self.output / "memory_probe.csv", index=False)
        return table

    def train_all(self):
        rows = []
        for seed in self.config.seeds:
            checkpoint = self.train_seed(int(seed))
            rows.append(json.loads((checkpoint.parent / "status.json").read_text(encoding="utf-8")))
        table = pd.DataFrame(rows)
        table.to_csv(self.output / "five_seed_summary.csv", index=False)
        write_json(self.output / "five_seed_status.json", {
            "schema": SCHEMA,
            "complete_seed_count": int(table.complete.sum()),
            "quality_pass_seed_count": int(table.source_quality_gate_passed.sum()),
            "required_quality_pass_seed_count": 4,
            "ready_for_frozen_audit": bool(table.complete.all() and int(table.source_quality_gate_passed.sum()) >= 4),
            "target_spectra_read": False,
            "target_labels_read": False,
        })
        return table


def build_protocol(config: TrainConfig, output: Path, device: torch.device):
    train, validation, unlabelled, registry = load_source_domains(config.source_split_seed)
    return PengAlignedTrainer(config, output, device, train, validation, unlabelled, registry)


def profile_config(profile: str, *, mode: str, seeds: tuple[int, ...] = SEEDS) -> TrainConfig:
    profiles = {
        "8gb": dict(labelled_micro_batch=2, labelled_accum_steps=10, unlabelled_micro_batch=2, unlabelled_accum_steps=16, cabo_micro_batch=2, cabo_accum_steps=10, validation_batch_size=2),
        "16gb": dict(labelled_micro_batch=4, labelled_accum_steps=5, unlabelled_micro_batch=4, unlabelled_accum_steps=8, cabo_micro_batch=4, cabo_accum_steps=5, validation_batch_size=4),
        "24gb": dict(labelled_micro_batch=4, labelled_accum_steps=5, unlabelled_micro_batch=4, unlabelled_accum_steps=8, cabo_micro_batch=4, cabo_accum_steps=5, validation_batch_size=4),
        "40gb": dict(labelled_micro_batch=10, labelled_accum_steps=2, unlabelled_micro_batch=8, unlabelled_accum_steps=4, cabo_micro_batch=10, cabo_accum_steps=2, validation_batch_size=8),
        "80gb": dict(labelled_micro_batch=20, labelled_accum_steps=1, unlabelled_micro_batch=32, unlabelled_accum_steps=1, cabo_micro_batch=20, cabo_accum_steps=1, validation_batch_size=32),
    }
    if profile not in profiles:
        raise ValueError(f"Unknown profile {profile!r}")
    if mode not in {"formal", "smoke"}:
        raise ValueError("mode must be formal or smoke")
    schedule = {} if mode == "formal" else dict(
        stage1_iters=2, stage2_iters=3, stage2_warmup_iters=1,
        validation_every=1, checkpoint_every=1,
        minimum_joint_iters_before_stop=3, early_stop_checks=99, log_every=1,
    )
    return TrainConfig(seeds=seeds, **profiles[profile], **schedule)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--profile", choices=("8gb", "16gb", "24gb", "40gb", "80gb"), default="24gb")
    parser.add_argument("--mode", choices=("formal", "smoke"), default="formal")
    parser.add_argument("--memory-probe", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = profile_config(args.profile, mode=args.mode, seeds=tuple(args.seeds))
    protocol = build_protocol(config, args.output, device)
    print("device", device, "output", protocol.output, flush=True)
    print(
        "iterations per seed", config.total_iters,
        "effective batches", config.effective_labelled_batch,
        config.effective_unlabelled_batch, config.effective_cabo_batch,
        flush=True,
    )
    if args.memory_probe:
        print(protocol.memory_probe(seed=int(config.seeds[0])).to_string(index=False), flush=True)
    else:
        print(protocol.train_all().to_string(index=False), flush=True)
