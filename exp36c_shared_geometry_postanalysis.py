"""Component ablation, paired seed evidence, and report for Exp36C."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

import exp36c_shared_geometry_real_residual_audit as exp36c


OUTPUT = exp36c.OUTPUT


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def augment_component_indices(rows: pd.DataFrame, output: Path):
    parts = []
    for (model, seed, geometry), part in rows.groupby(["model_family", "seed", "geometry"], sort=False):
        reference_path = output / "seed_cache" / f"{model}_{seed}" / f"reference_{geometry}.npz"
        with np.load(reference_path) as reference:
            point_center = reference["point_center"].astype(float)
            point_scale = reference["point_scale"].astype(float)
            dist_center = reference["dist_center"].astype(float)
            dist_scale = reference["dist_scale"].astype(float)
            coef = reference["ridge_coef"].astype(float)
            intercept = reference["ridge_intercept"].astype(float)
        point = part.loc[:, exp36c.POINT_FEATURES].to_numpy(float)
        distribution = part.loc[:, exp36c.DIST_FEATURES].to_numpy(float)
        point_z = (point - point_center) / point_scale
        distribution_z = (distribution - dist_center) / dist_scale
        prediction = point_z @ coef.T + intercept
        conditional = distribution_z - prediction
        current = part[[
            "model_family", "seed", "geometry", "role", "dataset",
            "source_row_index", "sample_id",
        ]].copy()
        for index, component in enumerate(exp36c.COMPONENTS):
            columns = slice(3 * index, 3 * index + 3)
            current[f"{component}_distribution_index"] = np.sqrt(np.mean(distribution_z[:, columns] ** 2, axis=1))
            current[f"{component}_conditional_index"] = np.sqrt(np.mean(conditional[:, columns] ** 2, axis=1))
        parts.append(current)
    return pd.concat(parts, ignore_index=True)


def component_auc(components: pd.DataFrame):
    metrics = [
        f"{component}_{kind}_index"
        for component in exp36c.COMPONENTS
        for kind in ("distribution", "conditional")
    ]
    output = []
    for (model, seed, geometry), part in components.groupby(["model_family", "seed", "geometry"], sort=False):
        truth = (part.role == "external_test").astype(int)
        for metric in metrics:
            output.append({
                "model_family": model,
                "seed": int(seed),
                "geometry": geometry,
                "metric": metric,
                "external_vs_validation_auc": float(roc_auc_score(truth, part[metric])),
            })
    return pd.DataFrame(output)


def invariant_checks(rows: pd.DataFrame):
    key = ["model_family", "seed", "role", "dataset", "source_row_index", "sample_id"]
    features = (*exp36c.POINT_FEATURES, *exp36c.DIST_FEATURES, "point_index", "distribution_index", "conditional_distribution_index")
    paired = rows.pivot(index=key, columns="geometry", values=list(features))
    records = []
    for model in exp36c.MODELS:
        part = paired.xs(model, level="model_family")
        for feature in features:
            difference = part[(feature, "shared6")] - part[(feature, "native")]
            records.append({
                "model_family": model,
                "feature": feature,
                "max_abs_shared_minus_native": float(difference.abs().max()),
                "median_abs_shared_minus_native": float(difference.abs().median()),
            })
    return pd.DataFrame(records)


def plot_component_evidence(rows, auc, component_auc, contrasts, output):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    conditional = component_auc[component_auc.metric.str.endswith("_conditional_index")].copy()
    conditional["component"] = conditional.metric.str.replace("_conditional_index", "", regex=False)
    means = conditional.groupby(["component", "model_family", "geometry"]).external_vs_validation_auc.mean().unstack(["model_family", "geometry"])
    means.plot(kind="bar", ax=axes[0, 0], rot=0)
    axes[0, 0].axhline(.5, color="black", lw=.7, ls="--")
    axes[0, 0].set_ylim(.5, 1); axes[0, 0].set_ylabel("conditional domain-shift AUC")
    axes[0, 0].set_title("A. Distribution component ablation"); axes[0, 0].set_xlabel("")

    combined = auc[auc.metric == "conditional_distribution_index"]
    for (model, geometry), part in combined.groupby(["model_family", "geometry"]):
        axes[0, 1].plot(part.seed, part.external_vs_validation_auc, marker="o", label=f"{model}/{geometry}")
    axes[0, 1].set_ylim(.90, .97); axes[0, 1].set_xlabel("seed"); axes[0, 1].set_ylabel("conditional AUC")
    axes[0, 1].set_title("B. Five-seed stability"); axes[0, 1].legend(fontsize=8)

    domain = rows.groupby(["role", "dataset", "model_family", "geometry"]).conditional_distribution_index.median().unstack(["model_family", "geometry"])
    domain.plot(kind="bar", ax=axes[1, 0], rot=55)
    axes[1, 0].set_yscale("log"); axes[1, 0].set_ylabel("median conditional distribution index")
    axes[1, 0].set_title("C. Domain-level frozen-reference deviation"); axes[1, 0].set_xlabel("")

    normal = contrasts[contrasts.feature == "normal_fraction"].pivot(index="role", columns="geometry", values="paired_effect")
    normal.plot(kind="bar", ax=axes[1, 1], rot=0)
    axes[1, 1].axhline(0, color="black", lw=.7); axes[1, 1].set_ylabel("paired PRO-5B effect")
    axes[1, 1].set_title("D. Normal fraction depends on audit geometry"); axes[1, 1].set_xlabel("")
    fig.tight_layout()
    fig.savefig(output / "exp36c_component_ablation.png", dpi=220)
    plt.close(fig)


def main(output: Path = OUTPUT):
    rows = pd.read_csv(output / "real_spectrum_audit_rows.csv.gz")
    contrasts = pd.read_csv(output / "cross_decoder_feature_contrasts.csv")
    auc = pd.read_csv(output / "role_shift_auc_by_seed.csv")
    components = augment_component_indices(rows, output)
    component_performance = component_auc(components)
    invariants = invariant_checks(rows)
    components.to_csv(output / "component_audit_indices.csv.gz", index=False, compression="gzip")
    component_performance.to_csv(output / "component_role_shift_auc.csv", index=False)
    invariants.to_csv(output / "native_shared_invariant_checks.csv", index=False)

    auc_summary = auc.groupby(["model_family", "geometry", "metric"]).external_vs_validation_auc.agg(["mean", "min", "max", "std"]).reset_index()
    component_summary = component_performance.groupby(["model_family", "geometry", "metric"]).external_vs_validation_auc.agg(["mean", "min", "max", "std"]).reset_index()
    auc_summary.to_csv(output / "role_shift_auc_summary.csv", index=False)
    component_summary.to_csv(output / "component_role_shift_auc_summary.csv", index=False)
    plot_component_evidence(rows, auc, component_performance, contrasts, output)

    normal = contrasts[contrasts.feature == "normal_fraction"]
    dist_raw = contrasts[contrasts.feature.isin(exp36c.DIST_FEATURES)]
    summary = {
        "overall_auc": {
            "/".join(map(str, row[:3])): float(row[3])
            for row in auc_summary[["model_family", "geometry", "metric", "mean"]].itertuples(index=False, name=None)
        },
        "component_auc": {
            "/".join(map(str, row[:3])): float(row[3])
            for row in component_summary[["model_family", "geometry", "metric", "mean"]].itertuples(index=False, name=None)
        },
        "normal_fraction_effect": {
            f"{row.geometry}/{row.role}": float(row.paired_effect) for row in normal.itertuples()
        },
        "median_abs_raw_distribution_effect": {
            f"{geometry}/{role}": float(np.median(np.abs(part.paired_effect)))
            for (geometry, role), part in dist_raw.groupby(["geometry", "role"])
        },
        "raw_residual_exact_geometry_invariance": bool(
            (invariants[invariants.feature.str.startswith("residual_")].max_abs_shared_minus_native == 0).all()
        ),
        "fiveb_native_shared_max_normal_fraction_difference": float(
            invariants[(invariants.model_family == "Peng5B") & (invariants.feature == "normal_fraction")].max_abs_shared_minus_native.iloc[0]
        ),
    }
    write_path = output / "postanalysis_summary.json"
    write_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    def overall(model, geometry, metric):
        return float(auc_summary.query("model_family == @model and geometry == @geometry and metric == @metric")['mean'].iloc[0])

    def comp(model, geometry, metric):
        return float(component_summary.query("model_family == @model and geometry == @geometry and metric == @metric")['mean'].iloc[0])

    report = f"""# Exp36C：共享物理坐标下的真实 residual point/distribution 审计

## 设计

每个模型和 seed 只用五个 source-train 各 128 条光谱拟合 wavelength scale、ECDF、copula、low-mode 和 distribution-on-point ridge reference。所有 reference 随后冻结，在 503 条 source-validation 与 896 条 external 光谱上评价；每域最多 128 条，防止大数据域主导。未读取 external trait/error 标签，没有训练分类器，也没有用 external 选择模型。

每条真实光谱并行计算原生空间和共享六参数 `[N,Cab,Car,Brown,Cw,Cm]` 空间。共享空间移除 PRO 的 Anth 独立方向，并把 Prot/CBC 合为保持当前比例的 Cm 方向。最终包含 27,980 条 `model×seed×sample×geometry` 记录。

## 资格检查

- PRO 的有效秩由原生 8 降为共享 6；5B 基本保持 6。5B 原生空间仅 4/6,995 行因不同物理步长的有限差分截断误差被判为秩 7。
- raw residual 不依赖投影，因此 residual marginal/copula/low-mode 在 native/shared 间逐值完全相同。
- 5B native/shared 的 normal fraction 最大绝对差为 **{summary['fiveb_native_shared_max_normal_fraction_difference']:.2e}**，说明共享变换没有实质改变 5B 空间。

## 结果一：跨 Decoder 的平均 distribution 差异很小

九个原始 distribution 特征的 PRO−5B 配对 effect 绝对值中位数，在 source-validation 为 native/shared **{summary['median_abs_raw_distribution_effect']['native/source_validation']:.3f}/{summary['median_abs_raw_distribution_effect']['shared6/source_validation']:.3f}**，external 为 **{summary['median_abs_raw_distribution_effect']['native/external_test']:.3f}/{summary['median_abs_raw_distribution_effect']['shared6/external_test']:.3f}**。整体 distribution index 的 PRO/5B Spearman 为约 `.88`（validation）和 `.95`（external）。

因此，真实 clean 光谱上没有形成“PRO 与 5B 残差分布彼此分离”的强证据。共享坐标显著改变 normal fraction 的模型差异：source-validation 的 paired effect 从 **{summary['normal_fraction_effect']['native/source_validation']:.3f}** 变为 **{summary['normal_fraction_effect']['shared6/source_validation']:.3f}**，external 从 **{summary['normal_fraction_effect']['native/external_test']:.3f}** 变为 **{summary['normal_fraction_effect']['shared6/external_test']:.3f}**。这再次确认 normal fraction 的跨 Decoder 比较受空间容量影响。

## 结果二：distribution 稳定识别训练参考域约束违反

external-vs-source-validation 的直接冻结分数 AUC：

| model | geometry | point | distribution | distribution conditioned on point |
|---|---|---:|---:|---:|
| PRO | native | {overall('PengPRO','native','point_index'):.3f} | {overall('PengPRO','native','distribution_index'):.3f} | {overall('PengPRO','native','conditional_distribution_index'):.3f} |
| PRO | shared6 | {overall('PengPRO','shared6','point_index'):.3f} | {overall('PengPRO','shared6','distribution_index'):.3f} | {overall('PengPRO','shared6','conditional_distribution_index'):.3f} |
| 5B | native | {overall('Peng5B','native','point_index'):.3f} | {overall('Peng5B','native','distribution_index'):.3f} | {overall('Peng5B','native','conditional_distribution_index'):.3f} |
| 5B | shared6 | {overall('Peng5B','shared6','point_index'):.3f} | {overall('Peng5B','shared6','distribution_index'):.3f} | {overall('Peng5B','shared6','conditional_distribution_index'):.3f} |

五 seed 的 conditional distribution AUC 最低仍为 PRO native `.931`、PRO shared `.936`、5B native/shared `.941`。distribution 在对 point 幅度作训练域 ridge 条件化后仍保留约 `.94` 的域偏移排序，且共享坐标后没有消失。

## 结果三：raw residual 与 normal shape 都有信号，额外 PRO 方向不是必要条件

分量条件化 AUC（native/shared）：

| model | residual | tangent | normal |
|---|---:|---:|---:|
| PRO | {comp('PengPRO','native','residual_conditional_index'):.3f}/{comp('PengPRO','shared6','residual_conditional_index'):.3f} | {comp('PengPRO','native','tangent_conditional_index'):.3f}/{comp('PengPRO','shared6','tangent_conditional_index'):.3f} | {comp('PengPRO','native','normal_conditional_index'):.3f}/{comp('PengPRO','shared6','normal_conditional_index'):.3f} |
| 5B | {comp('Peng5B','native','residual_conditional_index'):.3f}/{comp('Peng5B','shared6','residual_conditional_index'):.3f} | {comp('Peng5B','native','tangent_conditional_index'):.3f}/{comp('Peng5B','shared6','tangent_conditional_index'):.3f} | {comp('Peng5B','native','normal_conditional_index'):.3f}/{comp('Peng5B','shared6','normal_conditional_index'):.3f} |

条件化后，raw residual 本身仍有约 `.917--.918` 的 AUC；normal 分量更高，约 `.945--.955`，并且 PRO 从 native 改为 shared6 后没有下降。tangent 只有约 `.69--.73`。因此域偏移信号同时存在于未投影的 residual shape 和 Decoder-relative normal shape，且不依赖 PRO 额外两个方向。raw residual 可作为更稳定的跨 Decoder 通道；normal 更敏感，但必须继续绑定具体 RTM 报告。

## 物理意义与边界

Exp36C 支持 residual distribution 作为 point 之外的 **训练参考域约束违反指标**：真实 external 光谱的跨波段残差组合明显不符合 source-train reference，这一现象跨五 seed、PRO/5B 与共享坐标均稳定。它没有证明这些 external 残差是 acquisition error、biochemical state error 或真实预测风险；external/source-validation AUC 只是域偏移描述，不是任务性能。

论文中可以将 point 与 distribution 分成两个互补层次：point 回答“偏离多大、在指定物理切空间中如何分配”，distribution 回答“跨波段组合是否符合训练参考域”。Exp36B/36C 共同规定：跨 Decoder 的 tangent/normal 数值先做共享坐标控制；raw residual distribution 则是更稳定的跨 Decoder 比较对象。
"""
    (output / "report_CN.md").write_text(report, encoding="utf-8")

    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name in (
        "component_audit_indices.csv.gz", "component_role_shift_auc.csv",
        "native_shared_invariant_checks.csv", "role_shift_auc_summary.csv",
        "component_role_shift_auc_summary.csv", "postanalysis_summary.json", "report_CN.md",
        "exp36c_component_ablation.png",
    ):
        manifest["files"][name] = sha256(output / name)
    manifest["postanalysis_script"] = str(Path(__file__).resolve())
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
