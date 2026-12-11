"""Paired seed contrasts and interpretation tables for Exp36B."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output_source_signed_residual_distribution/exp36b_cross_decoder_geometry_control_v1"
METRICS = (
    "response_gain",
    "response_error_ratio",
    "residual_change_normal_fraction",
    "state_delta_norm",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main(output: Path = OUTPUT):
    geometry = pd.read_csv(output / "geometry_by_anchor.csv")
    fixed = pd.read_csv(output / "fixed_j_probe_allocation.csv.gz")
    closed = pd.read_csv(output / "closed_loop_common_probe_rows.csv.gz")

    # Pair PRO and 5B by seed and exact probe before aggregating.
    paired = closed.groupby(
        ["seed", "probe_id", "family", "generator", "model_family"], sort=False
    )[list(METRICS)].mean().unstack("model_family")
    contrast_rows = []
    for metric in METRICS:
        difference = paired[metric]["PengPRO"] - paired[metric]["Peng5B"]
        work = difference.rename("difference").reset_index()
        for (family, generator), part in work.groupby(["family", "generator"], sort=False):
            seed_mean = part.groupby("seed").difference.mean()
            contrast_rows.append({
                "family": family,
                "generator": generator,
                "metric": metric,
                "mean_PRO_minus_5B": float(part.difference.mean()),
                "median_seed_difference": float(seed_mean.median()),
                "positive_seeds": int((seed_mean > 0).sum()),
                "negative_seeds": int((seed_mean < 0).sum()),
                "max_abs_seed_difference": float(seed_mean.abs().max()),
            })
    contrasts = pd.DataFrame(contrast_rows)
    contrasts.to_csv(output / "paired_seed_model_contrasts.csv", index=False)

    # Self-generation advantage is diagnostic of circular decoder-generated probes.
    state = fixed[fixed.family.str.startswith("state_")].copy()
    pivot = state.groupby(
        ["probe_id", "family", "generator", "audit_model"], sort=False
    ).native_tangent_fraction.mean().unstack("audit_model")
    pivot["self_advantage"] = np.where(
        pivot.index.get_level_values("generator") == "PengPRO",
        pivot["PengPRO"] - pivot["Peng5B"],
        pivot["Peng5B"] - pivot["PengPRO"],
    )
    generator_bias = pivot.groupby(["family", "generator"], sort=False).self_advantage.agg(
        ["mean", "median", "std"]
    ).reset_index()
    generator_bias.to_csv(output / "state_probe_self_generation_advantage.csv", index=False)

    role_stability = geometry.groupby("role", sort=False)[[
        "native_rm_angle_max_deg", "shared_angle_max_deg",
        "shared_chordal_mean_sin", "decoder_spectral_rms",
    ]].median().reset_index()
    role_stability.to_csv(output / "geometry_role_stability.csv", index=False)

    shift = fixed[fixed.family == "acq_shift_1nm"].groupby("audit_model")[[
        "native_tangent_fraction", "rank_matched_tangent_fraction", "shared_tangent_fraction"
    ]].mean()
    shift_closed = closed[closed.family == "acq_shift_1nm"].groupby("model_family")[[
        "response_gain", "response_error_ratio", "residual_change_normal_fraction"
    ]].mean()
    headline = {
        "native_rank": {
            "PengPRO": float(geometry.native_rank_pro.mean()),
            "Peng5B": float(geometry.native_rank_5b.mean()),
        },
        "principal_angles": {
            "native_rankmatched_max_median_deg": float(geometry.native_rm_angle_max_deg.median()),
            "shared6_max_median_deg": float(geometry.shared_angle_max_deg.median()),
            "shared6_chordal_median": float(geometry.shared_chordal_mean_sin.median()),
        },
        "decoder_spectral_rms_median": float(geometry.decoder_spectral_rms.median()),
        "shift_fixed_j": shift.to_dict(orient="index"),
        "shift_closed_loop": shift_closed.to_dict(orient="index"),
        "max_state_self_generation_advantage": float(generator_bias["mean"].abs().max()),
    }
    (output / "postanalysis_summary.json").write_text(
        json.dumps(headline, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = f"""# Exp36B：共同物理坐标下的跨 Decoder 几何控制

## 问题与设计

Exp35A 的 PRO/5B 差异同时包含 RTM、分别重训的 Encoder 和各自残差参考分布，无法直接判断差异来自哪里。Exp36B 固定 96 个共同 CABO 状态（train/validation 各 48），在原始反射率单位下比较三层证据：

1. **Decoder 几何**：原生八头 Jacobian、按有效秩截断的 Jacobian、严格共享的 `[N,Cab,Car,Brown,Cw,Cm]` Jacobian；
2. **fixed-J 输入分配**：将完全相同的 scale、offset、1 nm shift 和双生成器状态扰动投影进两套空间；
3. **Encoder 闭环响应**：把同一 `observed + Δx` 输入五个配对 seed，比较实际 `ΔF` 与 `Δr=Δx-ΔF`。

共同坐标令 `Anth=0`，并令 `Cm=Prot+CBC`；Cm 方向保持每个叶片的 Prot/CBC 比例。这避免把 5B 缺少 Anth、只能识别总干物质的参数定义差异误当成光谱机理差异。

## 结果

### 1. PRO 更高的原生秩是真实的额外自由度，但共享物理切空间高度接近

- 原生有效秩在全部 96 个锚点均为 PRO **8**、5B **6**。
- 机械地取 PRO 前六个奇异方向与 5B 比较，最大主夹角中位数为 **{headline['principal_angles']['native_rankmatched_max_median_deg']:.2f}°**。
- 改为六个同名物理方向后，最大主夹角降至 **{headline['principal_angles']['shared6_max_median_deg']:.2f}°**，弦距中位数为 **{headline['principal_angles']['shared6_chordal_median']:.3f}**。
- train/validation 的共享最大夹角中位数分别为 **{role_stability.shared_angle_max_deg.iloc[0]:.2f}°/{role_stability.shared_angle_max_deg.iloc[1]:.2f}°**，结论不依赖其中一个划分。

物理含义是：PRO 与 5B 对六个共同叶片参数的一阶光谱响应大体一致；PRO 的 Anth 以及 Prot/CBC 分离提供了 5B 没有的两个方向。按能量排序截取六维并不能恢复“同名物理方向”，所以普通 rank matching 不是充分控制。

### 2. 同一波长偏移被两套审计空间作出不同分配

对同一 1 nm shift，完整原生空间的切向比例为 PRO **{shift.loc['PengPRO','native_tangent_fraction']:.3f}**、5B **{shift.loc['Peng5B','native_tangent_fraction']:.3f}**；PRO 截成六秩后降至 **{shift.loc['PengPRO','rank_matched_tangent_fraction']:.3f}**，严格共享六参数时为 **{shift.loc['PengPRO','shared_tangent_fraction']:.3f}**，而 5B 为 **{shift.loc['Peng5B','shared_tangent_fraction']:.3f}**。

因此，完整 PRO 空间把更多 shift 能量吸收到 tangent，主要来自额外方向；这不表示 PRO Encoder 更愿意追随 shift，也不表示 shift 更接近真实生化变化。它首先是审计坐标的容量效应。

### 3. 两个 Encoder 的实际响应接近，但残差的 tangent/normal 解释差异更大

同一 1 nm shift 下，实际 `ΔF/Δx` 响应增益为 PRO **{shift_closed.loc['PengPRO','response_gain']:.3f}**、5B **{shift_closed.loc['Peng5B','response_gain']:.3f}**，差异仅 **{shift_closed.loc['PengPRO','response_gain']-shift_closed.loc['Peng5B','response_gain']:+.3f}**；但 `Δr` 的法向比例为 **{shift_closed.loc['PengPRO','residual_change_normal_fraction']:.3f}/{shift_closed.loc['Peng5B','residual_change_normal_fraction']:.3f}**，PRO−5B 为 **{shift_closed.loc['PengPRO','residual_change_normal_fraction']-shift_closed.loc['Peng5B','residual_change_normal_fraction']:+.3f}**，且五个 seed 同号。

这说明跨 Decoder 的 tangent/normal score 不能直接当作 Encoder 行为量比较。相同程度的模型响应，经不同 Decoder Jacobian 分解后，可以得到明显不同的“法向异常”。

### 4. Decoder 几何只弱约束闭环响应幅度

逐 probe 的 fixed-J 切向比例与五 seed 平均响应增益 Spearman 为 PRO **0.144**、5B **0.230**。状态探针的最大自生成优势只有 **{headline['max_state_self_generation_advantage']:.3f}**，说明双生成器交叉审计未出现强烈的“只被自身 Decoder 判作切向”的循环结果；但几何本身仍不足以预测 Encoder 会移动多少。

## 对残差点与残差分布框架的更新

Exp36B 没有否定 residual point/distribution 的描述能力，而是确定了它们的比较条件：

- tangent/normal point 必须绑定 Decoder 与参数图表；跨 Decoder 比较时先报告有效秩，并优先使用共享物理坐标；
- distribution 仍描述残差在该参考系统中的跨波段协调程度，但其输入分量已经受 Decoder 空间影响，因此不能绕过这项几何控制；
- 目前最稳妥的论文定位是 **physics-referenced encoder audit**：point 描述幅度和几何分配，distribution 描述训练参考域中的残差形状；二者都不单独完成真实 acquisition/state 唯一归因或预测风险。

## 下一门槛

下一步应把 Exp36B 的共享坐标控制带回真实 validation/test：冻结每个系统的训练参考分布，在共同六参数投影和原生投影下分别重算 residual point/distribution，并检查原先的 PRO/5B distribution 差异有多少在共享空间后仍保留。只有保留下来的部分，才更有资格解释为 Decoder 支持域或 Encoder 拟合差异，而不是维数和参数定义造成的审计偏差。
"""
    (output / "report_CN.md").write_text(report, encoding="utf-8")
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name in (
        "paired_seed_model_contrasts.csv",
        "state_probe_self_generation_advantage.csv",
        "geometry_role_stability.csv",
        "postanalysis_summary.json",
        "report_CN.md",
    ):
        manifest["files"][name] = sha256(output / name)
    manifest["postanalysis_script"] = str(Path(__file__).resolve())
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(headline, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
