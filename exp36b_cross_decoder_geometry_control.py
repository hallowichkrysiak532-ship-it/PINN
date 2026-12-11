"""Exp36B: cross-decoder geometry control in common physical coordinates.

The experiment separates three factors that were mixed in Exp35A/36A:

1. decoder tangent geometry at exactly the same physical leaf states;
2. fixed-J allocation of exactly the same spectral perturbation;
3. the closed-loop response of the separately retrained PRO and 5B encoders.

No classifier is trained.  All geometric quantities use raw reflectance units.
The common six-dimensional chart is [N, Cab, Car, Brown, Cw, Cm], with Anth=0
and a composition-preserving Cm direction (Cm=Prot+CBC).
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch

import exp35a_cross_decoder_five_seed as exp35
import retrain_peng_pro_adapted_encoder as peng_training
import retrain_peng_5b_aligned_encoder as fiveb_training
from source_encoder_physical_fidelity_stage2 import project_components


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output_source_signed_residual_distribution/exp36b_cross_decoder_geometry_control_v1"
SCHEMA = "exp36b_cross_decoder_geometry_control_v1"
MODELS = ("PengPRO", "Peng5B")
SEEDS = exp35.SEEDS
ROLES = ("train", "validation")
SHARED_NAMES = ("N", "Cab", "Car", "Brown", "Cw", "Cm")
SHARED_NATIVE_INDEX = (0, 1, 2, 4, 5)
EPS = 1e-12


@dataclass(frozen=True)
class Config:
    anchors_per_role: int = 48
    selection_seed: int = 20260912
    jacobian_step: float = 0.005
    state_probe_dose: float = 0.03
    rank_cutoff: float = 1e-4
    encoder_batch_size: int = 32
    decoder_batch_size: int = 128
    use_amp: bool = True
    amp_dtype: str = "float16"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def maximin_indices(values: np.ndarray, count: int) -> np.ndarray:
    """Deterministic space-filling subset, starting nearest the median."""
    value = np.asarray(values, dtype=np.float64)
    scale = np.maximum(np.nanpercentile(value, 75, axis=0) - np.nanpercentile(value, 25, axis=0), 1e-6)
    z = (value - np.nanmedian(value, axis=0)) / scale
    chosen = [int(np.argmin(np.sum(z**2, axis=1)))]
    distance = np.sum((z - z[chosen[0]]) ** 2, axis=1)
    distance[chosen[0]] = -np.inf
    while len(chosen) < min(count, len(z)):
        index = int(np.argmax(distance))
        chosen.append(index)
        distance = np.minimum(distance, np.sum((z - z[index]) ** 2, axis=1))
        distance[chosen] = -np.inf
    return np.asarray(chosen, dtype=int)


def load_common_anchors(config: Config):
    train, validation, _, _ = peng_training.load_source_domains(config.selection_seed)
    spectra, states, rows = [], [], []
    for role, domains in (("train", train), ("validation", validation)):
        current_x, current_y = domains["CABO"]
        y = current_y.detach().cpu().numpy().astype(np.float64)
        valid = np.flatnonzero(np.isfinite(y).all(axis=1))
        selected_local = maximin_indices(y[valid], config.anchors_per_role)
        selected = valid[selected_local]
        x = current_x[selected].detach().cpu().numpy()[:, 0].astype(np.float32)
        theta = y[selected].astype(np.float32)
        theta[:, 3] = 0.0  # shared PRO/5B chart excludes Anth
        spectra.append(x)
        states.append(theta)
        rows.extend(
            {
                "anchor_id": f"CABO_{role}_{int(index):04d}",
                "dataset": "CABO",
                "role": role,
                "source_row_index": int(index),
            }
            for index in selected
        )
    return np.concatenate(spectra), np.concatenate(states), pd.DataFrame(rows)


def instantiate_decoders(device: torch.device):
    output = {
        "PengPRO": peng_training.Decoder().to(device).eval(),
        "Peng5B": fiveb_training.Decoder().to(device).eval(),
    }
    for decoder in output.values():
        for parameter in decoder.parameters():
            parameter.requires_grad_(False)
    return output


def shared_target(theta: np.ndarray, dimension: int, dose: float) -> np.ndarray:
    """Move in one common physical coordinate; dose is a fraction of its range."""
    target = np.asarray(theta, dtype=np.float64).copy()
    if dimension < 5:
        target[:, SHARED_NATIVE_INDEX[dimension]] += dose
    else:
        prot = target[:, 6] * 0.005
        cbc = target[:, 7] * 0.05
        total = prot + cbc
        fraction = np.divide(prot, total, out=np.full_like(total, 0.5), where=total > EPS)
        delta_cm = dose * 0.055
        target[:, 6] = (prot + fraction * delta_cm) / 0.005
        target[:, 7] = (cbc + (1.0 - fraction) * delta_cm) / 0.05
    target[:, 3] = 0.0
    return np.clip(target, 0.0, 1.0).astype(np.float32)


def shared_jacobian(runtime, decoder, theta: np.ndarray, step: float) -> np.ndarray:
    columns = []
    for dimension in range(6):
        low = shared_target(theta, dimension, -step)
        high = shared_target(theta, dimension, step)
        decoded = runtime.decode(decoder, np.concatenate([low, high]))[:, :2000]
        first, second = np.split(decoded, 2)
        columns.append((second - first) / (2.0 * step))
    return np.stack(columns, axis=2).astype(np.float64)


def svd_basis(matrix: np.ndarray, cutoff: float):
    left, singular, _ = np.linalg.svd(np.asarray(matrix, dtype=np.float64), full_matrices=False)
    rank = int(np.sum(singular > cutoff * max(float(singular[0]), EPS)))
    return left[:, :rank], singular, rank


def subspace_metrics(first: np.ndarray, second: np.ndarray, cutoff: float, rank_match: bool = False):
    q1, s1, r1 = svd_basis(first, cutoff)
    q2, s2, r2 = svd_basis(second, cutoff)
    k = min(r1, r2)
    if rank_match:
        q1, q2 = q1[:, :k], q2[:, :k]
    cross = np.linalg.svd(q1.T @ q2, compute_uv=False) if q1.shape[1] and q2.shape[1] else np.empty(0)
    cross = np.clip(cross, 0.0, 1.0)
    angles = np.degrees(np.arccos(cross))
    overlap2 = float(np.sum(cross**2))
    # Algebraic forms avoid materializing 2000x2000 projection matrices.
    p_distance = math.sqrt(max(q1.shape[1] + q2.shape[1] - 2.0 * overlap2, 0.0)) / math.sqrt(max(q1.shape[1] + q2.shape[1], 1))
    contain_1_in_2 = math.sqrt(max(q1.shape[1] - overlap2, 0.0)) / math.sqrt(max(q1.shape[1], 1))
    contain_2_in_1 = math.sqrt(max(q2.shape[1] - overlap2, 0.0)) / math.sqrt(max(q2.shape[1], 1))
    return {
        "rank_pro": r1,
        "rank_5b": r2,
        "rank_compared": k,
        "angle_median_deg": float(np.median(angles)) if len(angles) else np.nan,
        "angle_max_deg": float(np.max(angles)) if len(angles) else np.nan,
        "chordal_mean_sin": float(np.sqrt(np.mean(1.0 - cross**2))) if len(cross) else np.nan,
        "projector_distance": float(p_distance),
        "pro_outside_5b": float(contain_1_in_2),
        "5b_outside_pro": float(contain_2_in_1),
        "pro_s1": float(s1[0]),
        "pro_slast_retained": float(s1[r1 - 1]) if r1 else 0.0,
        "5b_s1": float(s2[0]),
        "5b_slast_retained": float(s2[r2 - 1]) if r2 else 0.0,
    }, q1, q2


def project_fraction(q: np.ndarray, vector: np.ndarray) -> float:
    value = np.asarray(vector, dtype=np.float64)
    tangent = q @ (q.T @ value)
    return float(np.sum(tangent**2) / max(np.sum(value**2), EPS))


def row_metrics(vector: np.ndarray, response: np.ndarray, q: np.ndarray):
    dx = np.asarray(vector, dtype=np.float64)
    df = np.asarray(response, dtype=np.float64)
    dr = dx - df
    dx_norm = max(float(np.linalg.norm(dx)), EPS)
    df_norm = float(np.linalg.norm(df))
    dr_normal = dr - q @ (q.T @ dr)
    return {
        "input_tangent_fraction": project_fraction(q, dx),
        "response_gain": df_norm / dx_norm,
        "response_alignment": float(np.dot(dx, df) / max(dx_norm * df_norm, EPS)),
        "response_error_ratio": float(np.linalg.norm(dr) / dx_norm),
        "residual_change_normal_fraction": float(np.sum(dr_normal**2) / max(np.sum(dr**2), EPS)),
    }


def build_probes(runtime, decoders, theta, decoded, state_probe_dose: float):
    reference = 0.5 * (decoded["PengPRO"][:, :2000] + decoded["Peng5B"][:, :2000])
    probes = []
    for anchor in range(len(theta)):
        base = reference[anchor]
        acquisition = {
            "acq_scale": 0.02 * base,
            "acq_offset": np.full_like(base, 0.005),
            "acq_shift_1nm": np.concatenate(([base[0]], base[:-1])) - base,
        }
        for family, dx in acquisition.items():
            probes.append({"anchor": anchor, "family": family, "generator": "common", "shared_trait": "none", "dx": dx})

    for dimension, trait in enumerate(SHARED_NAMES):
        target = shared_target(theta, dimension, state_probe_dose)
        for generator in MODELS:
            changed = runtime.decode(decoders[generator], target)[:, :2000]
            delta = changed - decoded[generator][:, :2000]
            for anchor in range(len(theta)):
                probes.append({
                    "anchor": anchor,
                    "family": f"state_{trait}",
                    "generator": generator,
                    "shared_trait": trait,
                    "dx": delta[anchor],
                })
    return probes


def summarize_frame(frame: pd.DataFrame, groups, values):
    return frame.groupby(groups, sort=False)[values].agg(["mean", "median", "std"]).reset_index()


def make_figure(geometry, fixed, closed, output: Path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    role_order = list(ROLES)
    rank_data = [geometry.loc[geometry.role == role, ["native_rank_pro", "native_rank_5b"]].to_numpy() for role in role_order]
    x = np.arange(len(role_order))
    axes[0, 0].bar(x - 0.18, [np.mean(v[:, 0]) for v in rank_data], 0.36, label="PRO")
    axes[0, 0].bar(x + 0.18, [np.mean(v[:, 1]) for v in rank_data], 0.36, label="5B")
    axes[0, 0].set_xticks(x, role_order); axes[0, 0].set_ylabel("effective rank"); axes[0, 0].legend()
    axes[0, 0].set_title("A. Native decoder rank")

    axes[0, 1].boxplot(
        [geometry["native_rm_angle_max_deg"], geometry["shared_angle_max_deg"]],
        tick_labels=["native rank-matched", "shared 6-D"], showfliers=False,
    )
    axes[0, 1].set_ylabel("maximum principal angle (degree)")
    axes[0, 1].set_title("B. PRO/5B tangent mismatch")

    acquisition = fixed[fixed.family.str.startswith("acq_")]
    means = acquisition.groupby(["family", "audit_model"], sort=False).native_tangent_fraction.mean().unstack()
    means.plot(kind="bar", ax=axes[1, 0], rot=0)
    axes[1, 0].set_ylim(0, 1.02); axes[1, 0].set_ylabel("native fixed-J tangent fraction")
    axes[1, 0].set_xlabel(""); axes[1, 0].set_title("C. Same acquisition probe, different audit space")

    shift = closed[closed.family == "acq_shift_1nm"]
    per_seed = shift.groupby(["seed", "model_family"])[["response_gain", "residual_change_normal_fraction"]].mean()
    summary = per_seed.groupby("model_family").agg(["mean", "std"])
    model_order = ["PengPRO", "Peng5B"]
    xx = np.arange(2)
    for offset, metric, label in ((-0.18, "response_gain", "response gain"), (0.18, "residual_change_normal_fraction", "residual normal fraction")):
        axes[1, 1].bar(
            xx + offset, [summary.loc[m, (metric, "mean")] for m in model_order], 0.36,
            yerr=[summary.loc[m, (metric, "std")] for m in model_order], capsize=4, label=label,
        )
    axes[1, 1].set_xticks(xx, ["PRO", "5B"]); axes[1, 1].set_ylim(0, 1.02)
    axes[1, 1].set_ylabel("ratio"); axes[1, 1].set_title("D. 1 nm shift closed loop (5 seeds)"); axes[1, 1].legend()
    fig.tight_layout()
    fig.savefig(output / "exp36b_cross_decoder_geometry_control.png", dpi=220)
    plt.close(fig)


def main(output: Path, config: Config):
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runtime_config = exp35.Config(
        seeds=config.seeds if hasattr(config, "seeds") else SEEDS,
        anchors_per_domain=6,
        encoder_batch_size=config.encoder_batch_size,
        decoder_batch_size=config.decoder_batch_size,
        jacobian_step=config.jacobian_step,
        svd_relative_cutoff=config.rank_cutoff,
        use_amp=config.use_amp,
        amp_dtype=config.amp_dtype,
    )
    runtime = exp35.FrozenRuntime(device, runtime_config)
    observed, theta, registry = load_common_anchors(config)
    registry.to_csv(output / "common_anchor_registry.csv", index=False)
    np.savez_compressed(output / "common_anchor_payload.npz", observed=observed, normalized_state=theta)

    decoders = instantiate_decoders(device)
    decoded = {name: runtime.decode(decoder, theta).astype(np.float64) for name, decoder in decoders.items()}
    native_j = {name: runtime.jacobian(decoder, theta)[:, :2000].astype(np.float64) for name, decoder in decoders.items()}
    shared_j = {name: shared_jacobian(runtime, decoder, theta, config.jacobian_step) for name, decoder in decoders.items()}

    geometry_rows, bases = [], {"native": {}, "native_rm": {}, "shared": {}}
    for index, item in registry.iterrows():
        native, q_pro, q_5b = subspace_metrics(native_j["PengPRO"][index], native_j["Peng5B"][index], config.rank_cutoff)
        native_rm, qr_pro, qr_5b = subspace_metrics(native_j["PengPRO"][index], native_j["Peng5B"][index], config.rank_cutoff, rank_match=True)
        shared, qs_pro, qs_5b = subspace_metrics(shared_j["PengPRO"][index], shared_j["Peng5B"][index], config.rank_cutoff)
        bases["native"][index] = {"PengPRO": q_pro, "Peng5B": q_5b}
        bases["native_rm"][index] = {"PengPRO": qr_pro, "Peng5B": qr_5b}
        bases["shared"][index] = {"PengPRO": qs_pro, "Peng5B": qs_5b}
        row = item.to_dict()
        row.update({f"native_{key}": value for key, value in native.items()})
        row.update({f"native_rm_{key}": value for key, value in native_rm.items()})
        row.update({f"shared_{key}": value for key, value in shared.items()})
        row["decoder_spectral_rms"] = float(np.sqrt(np.mean((decoded["PengPRO"][index, :2000] - decoded["Peng5B"][index, :2000]) ** 2)))
        geometry_rows.append(row)
    geometry = pd.DataFrame(geometry_rows)
    geometry.to_csv(output / "geometry_by_anchor.csv", index=False)

    probes = build_probes(runtime, decoders, theta, decoded, config.state_probe_dose)
    fixed_rows = []
    for probe_id, probe in enumerate(probes):
        index, dx = probe["anchor"], probe["dx"]
        for audit in MODELS:
            row = {
                "probe_id": probe_id, **registry.iloc[index].to_dict(),
                "family": probe["family"], "generator": probe["generator"],
                "shared_trait": probe["shared_trait"], "audit_model": audit,
                "input_rms": float(np.sqrt(np.mean(dx**2))),
                "native_tangent_fraction": project_fraction(bases["native"][index][audit], dx),
                "rank_matched_tangent_fraction": project_fraction(bases["native_rm"][index][audit], dx),
                "shared_tangent_fraction": project_fraction(bases["shared"][index][audit], dx),
            }
            row["input_tangent_fraction"] = row["native_tangent_fraction"]
            fixed_rows.append(row)
    fixed = pd.DataFrame(fixed_rows)
    fixed.to_csv(output / "fixed_j_probe_allocation.csv.gz", index=False, compression="gzip")

    # Closed-loop response of separately trained encoders on the exact same observed+dx inputs.
    closed_rows = []
    probe_by_anchor = {index: [] for index in range(len(registry))}
    for probe_id, probe in enumerate(probes):
        probe_by_anchor[probe["anchor"]].append((probe_id, probe))
    ordered = [(probe_id, probe) for index in range(len(registry)) for probe_id, probe in probe_by_anchor[index]]
    candidate = np.stack([np.clip(observed[p["anchor"], :2000] + p["dx"], 0.0, 1.0) for _, p in ordered])
    candidate_2001 = np.concatenate([candidate, np.stack([observed[p["anchor"], 2000:] for _, p in ordered])], axis=1).astype(np.float32)
    anchor_index = np.asarray([p["anchor"] for _, p in ordered], dtype=int)

    for model_family in MODELS:
        for seed in SEEDS:
            encoder, decoder, checkpoint = exp35.load_model(model_family, int(seed), device)
            baseline = runtime.base(encoder, decoder, peng_training.spectrum_tensor(observed))
            changed_state = np.clip(runtime.encode(encoder, peng_training.spectrum_tensor(candidate_2001)), 0.0, 1.0)
            changed_reconstruction = runtime.decode(decoder, changed_state)[:, :2000].astype(np.float64)
            baseline_reconstruction = baseline["reconstructed"][anchor_index, :2000].astype(np.float64)
            actual_dx = candidate.astype(np.float64) - observed[anchor_index, :2000].astype(np.float64)
            delta_f = changed_reconstruction - baseline_reconstruction
            baseline_j = runtime.jacobian(decoder, baseline["state"])[:, :2000].astype(np.float64)
            baseline_q = [svd_basis(matrix, config.rank_cutoff)[0] for matrix in baseline_j]
            state_delta = changed_state - baseline["state"][anchor_index]
            for row_index, (probe_id, probe) in enumerate(ordered):
                index = probe["anchor"]
                metrics = row_metrics(actual_dx[row_index], delta_f[row_index], baseline_q[index])
                row = {
                    "probe_id": probe_id, **registry.iloc[index].to_dict(),
                    "family": probe["family"], "generator": probe["generator"],
                    "shared_trait": probe["shared_trait"], "model_family": model_family,
                    "seed": int(seed), "checkpoint_iteration": checkpoint["best_iteration"],
                    **metrics,
                    "state_delta_norm": float(np.linalg.norm(state_delta[row_index])),
                }
                if probe["shared_trait"] != "none":
                    dimension = SHARED_NAMES.index(probe["shared_trait"])
                    target = shared_target(theta[index:index + 1], dimension, config.state_probe_dose)[0]
                    expected = target - theta[index]
                    row["state_target_relative_error"] = float(np.linalg.norm(state_delta[row_index] - expected) / max(np.linalg.norm(expected), EPS))
                else:
                    row["state_target_relative_error"] = np.nan
                closed_rows.append(row)
            del encoder, decoder, baseline_j, baseline_q
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    closed = pd.DataFrame(closed_rows)
    closed.to_csv(output / "closed_loop_common_probe_rows.csv.gz", index=False, compression="gzip")

    geometry_summary = geometry.groupby("role", sort=False).agg(
        n=("anchor_id", "size"),
        native_rank_pro=("native_rank_pro", "mean"),
        native_rank_5b=("native_rank_5b", "mean"),
        native_rankmatched_angle_max=("native_rm_angle_max_deg", "median"),
        shared_angle_max=("shared_angle_max_deg", "median"),
        shared_chordal=("shared_chordal_mean_sin", "median"),
        decoder_spectral_rms=("decoder_spectral_rms", "median"),
    ).reset_index()
    geometry_summary.to_csv(output / "geometry_summary.csv", index=False)
    fixed_summary = fixed.groupby(["family", "generator", "audit_model"], sort=False).agg(
        n=("probe_id", "size"),
        native_tangent_fraction=("native_tangent_fraction", "mean"),
        rank_matched_tangent_fraction=("rank_matched_tangent_fraction", "mean"),
        shared_tangent_fraction=("shared_tangent_fraction", "mean"),
    ).reset_index()
    fixed_summary.to_csv(output / "fixed_j_summary.csv", index=False)
    closed_summary = closed.groupby(["family", "generator", "model_family"], sort=False).agg(
        n=("probe_id", "size"),
        response_gain=("response_gain", "mean"),
        response_alignment=("response_alignment", "mean"),
        response_error_ratio=("response_error_ratio", "mean"),
        residual_change_normal_fraction=("residual_change_normal_fraction", "mean"),
        state_delta_norm=("state_delta_norm", "mean"),
        state_target_relative_error=("state_target_relative_error", "mean"),
    ).reset_index()
    closed_summary.to_csv(output / "closed_loop_summary.csv", index=False)

    # How much of the closed-loop family-level contrast follows fixed-J geometry?
    fixed_key = fixed.groupby(["probe_id", "audit_model"], sort=False).native_tangent_fraction.mean().unstack()
    closed_key = closed.groupby(["probe_id", "model_family"], sort=False).response_gain.mean().unstack()
    aligned = fixed_key.join(closed_key, lsuffix="_fixed", rsuffix="_closed", how="inner")
    correlations = {}
    for model in MODELS:
        correlations[model] = float(scipy.stats.spearmanr(aligned[f"{model}_fixed"], aligned[f"{model}_closed"]).statistic)

    make_figure(geometry, fixed, closed, output)
    payload = {
        "schema": SCHEMA,
        "config": asdict(config),
        "device": str(device),
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        "counts": {"anchors": len(registry), "fixed_j_rows": len(fixed), "closed_loop_rows": len(closed)},
        "closed_loop_geometry_response_spearman": correlations,
        "elapsed_seconds": time.time() - started,
        "files": {},
    }
    for path in output.iterdir():
        if path.is_file() and path.name not in {"manifest.json", "report_CN.md"}:
            payload["files"][path.name] = sha256(path)
    write_json(output / "manifest.json", payload)
    report = f"""# Exp36B：共同物理坐标下的跨 Decoder 几何控制

## 目的

在同一组 CABO train/validation 完整标签状态、同一原始反射率单位和同一输入扰动下，拆开 Decoder 切空间差异与分别重训 Encoder 的闭环响应差异。共同状态为 `[N, Cab, Car, Brown, Cw, Cm]`；`Anth=0`，`Cm=Prot+CBC`，Cm 扰动保持每个锚点的 Prot/CBC 比例。

## 主要结果

- 原生八头 Jacobian 的平均有效秩：PRO **{geometry.native_rank_pro.mean():.2f}**，5B **{geometry.native_rank_5b.mean():.2f}**。
- 将两者截到相同秩后，最大主夹角中位数为 **{geometry.native_rm_angle_max_deg.median():.2f}°**；改用严格共享六参数坐标后为 **{geometry.shared_angle_max_deg.median():.2f}°**，平均正弦弦距中位数为 **{geometry.shared_chordal_mean_sin.median():.3f}**。
- 同一物理状态下，两 Decoder 输出光谱 RMS 差异中位数为 **{geometry.decoder_spectral_rms.median():.5f}**。
- fixed-J 输入切向比例与实际 Encoder 响应增益的逐 probe Spearman：PRO **{correlations['PengPRO']:.3f}**，5B **{correlations['Peng5B']:.3f}**。

完整分机制结果见 `fixed_j_summary.csv` 和 `closed_loop_summary.csv`。该相关只回答 Decoder 几何是否约束 Encoder 对扰动的响应幅度，不是误差预测或扰动来源归因。

## 解释边界

若共享坐标和 rank matching 后差异仍存在，它属于 RTM 光谱灵敏度方向本身；若闭环差异明显大于 fixed-J 差异，则额外部分来自分别重训 Encoder 及其训练域。该实验不使用真实 acquisition/state 标签，因此不声称能够唯一解释真实残差来源。
"""
    (output / "report_CN.md").write_text(report, encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    main(args.output, Config())
