"""Post-analysis and Chinese report for Exp36A response-allocation controls."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output_source_signed_residual_distribution/exp36a_response_allocation_construct_validity_v2"
SEED = 20260912


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def domain_performance(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, part in predictions.groupby(
        ["model_family", "representation", "controller", "dataset"], sort=False
    ):
        rows.append({
            **dict(zip(
                ["model_family", "representation", "controller", "dataset"], keys
            )),
            "rows": len(part),
            "balanced_accuracy": float(
                balanced_accuracy_score(part.truth, part.prediction)
            ),
        })
    return pd.DataFrame(rows)


def bootstrap_domains(domain: pd.DataFrame, draws: int = 20000) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for keys, part in domain.groupby(
        ["model_family", "representation", "controller"], sort=False
    ):
        values = part.balanced_accuracy.to_numpy(float)
        sampled = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
        rows.append({
            **dict(zip(["model_family", "representation", "controller"], keys)),
            "domains": len(values),
            "domain_macro_bacc": float(values.mean()),
            "domain_bootstrap_ci_low": float(np.quantile(sampled, 0.025)),
            "domain_bootstrap_ci_high": float(np.quantile(sampled, 0.975)),
        })
    return pd.DataFrame(rows)


def family_summary(scores: pd.DataFrame) -> pd.DataFrame:
    external = scores[scores.role == "external_test"]
    metrics = [
        "encoded_state_shift_z",
        "target_state_relative_error",
        "decoder_response_cosine",
        "decoder_response_gain",
        "input_normal_ratio_fixed",
        "residual_tangent_ratio_fixed",
        "residual_normal_ratio_fixed",
        "decoder_normal_ratio_fixed",
        "finite_response_curvature_ratio",
    ]
    rows = []
    for keys, part in external.groupby(
        ["model_family", "family", "controller"], sort=False
    ):
        row = dict(zip(["model_family", "family", "controller"], keys))
        row["rows"] = len(part)
        for metric in metrics:
            value = part[metric].to_numpy(float)
            value = value[np.isfinite(value)]
            row[f"median_{metric}"] = float(np.median(value)) if len(value) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def seed_stability(performance: pd.DataFrame) -> pd.DataFrame:
    current = performance[
        (performance.representation == "point")
        & (performance.seed.astype(str) != "pooled")
    ].copy()
    return (
        current.groupby(["model_family", "controller"], as_index=False)
        .balanced_accuracy.agg(["min", "median", "max"])
        .reset_index()
    )


def fmt_map(values, digits=3):
    return ", ".join(f"{name}={value:.{digits}f}" for name, value in values.items())


def report(scores, performance, ci, family, evidence):
    pooled = performance[
        (performance.seed.astype(str) == "pooled")
    ].pivot_table(
        index=["model_family", "controller"],
        columns="representation",
        values="balanced_accuracy",
    )
    lines = [
        "# Exp36A 响应分配构念有效性实验", "",
        "## 实验问题", "",
        "在保持 anchor、输入扰动、Decoder 和残差参考分布不变时，用已知响应控制器替换 Encoder 的状态响应，检验旧 residual-point/distribution 指标测到的是输入—RTM 几何、实际响应行为，还是响应正确性。实验覆盖 PengPRO/Peng5B 各五个 seeds，共 19,440 条控制器响应；没有训练网络，也没有读取真实性状误差或 T error。", "",
        "## 资格检查", "",
        f"- actual arm 对 Exp35A 核心指标的最大复现差为 `{evidence['actual_replay_core_max_abs_difference']:.2e}`。",
        f"- distribution 最大复现差为 `{evidence['actual_replay_distribution_max_abs_difference']:.3f}`；原因是 Exp35A 持久化 ECDF/correlation 为 float32，而原始运行在内存中使用 float64。实际 distribution BAcc 仍复现为 PRO/5B `.807/.796`。",
        f"- 向量恒等式与固定空间 normal balance 的最大相对误差分别为 `{evidence['allocation_identity_max_relative_error']:.2e}` 和 `{evidence['normal_balance_max_relative_error']:.2e}`。", "",
        "## 主要结果", "",
    ]
    for model in ("PengPRO", "Peng5B"):
        point = pooled.loc[model]["point"].to_dict()
        distribution = pooled.loc[model]["distribution"].to_dict()
        lines.extend([
            f"### {model}", "",
            f"- point BAcc：{fmt_map(point)}。",
            f"- distribution BAcc：{fmt_map(distribution)}。",
            "",
        ])

    for model in ("PengPRO", "Peng5B"):
        model_evidence = evidence["models"][model]
        lines.extend([
            f"- {model} matched-state target relative error：{fmt_map(model_evidence['state_target_relative_error'])}。",
            f"- {model} acquisition state shift：{fmt_map(model_evidence['acquisition_state_shift_z'])}。",
            f"- {model} acquisition fixed-normal ratio：{fmt_map(model_evidence['acquisition_residual_normal_ratio_fixed'])}。",
        ])
    lines.extend(["", "## 物理解释", ""])
    lines.extend([
        "1. **point 不是纯输入几何。** reverse response 将 external point BAcc 从 PRO/5B `.909/.906` 降至 `.632/.629`，说明 point 特征确实包含部分闭环响应信息。",
        "2. **point BAcc 不是响应忠实度。** 对 matched-state，local-LSQ 的 target relative error 约 `.104/.103`，actual 为 `.580/.567`，half-LSQ 为 `.529/.527`，但三者 point BAcc 都约 `.88–.92`。冻结响应的 target error 固定为 `1`，point BAcc 仍有 `.837/.765`。机制可分性不能给这些响应排出正确顺序。",
        "3. **法向残差与 acquisition 状态补偿可以共存。** acquisition fixed-normal ratio 在控制器之间仅小幅变化：PRO 约 `.840–.852`，5B 约 `.873–.885`；相同输入下 normalized state shift 却从 frozen 的 `0` 变化到 local-LSQ 的 `1.190/.678`。因此 normal 大不能证明 acquisition 没有被参数吸收。",
        "4. **更小 normal 也不代表状态响应更正确。** matched-state 的 reverse-LSQ target error 约 `1.95`，比 actual 的 `.57–.58` 更差，但其 fixed-normal ratio 约 `.0007`，反而低于 actual 的约 `.005`。它主要沿错误的切向方向移动。",
        "5. **distribution 同样不是正确性分数。** actual distribution BAcc 为 `.807/.796`，local-LSQ 为 `.793/.777`，即使 local-LSQ 对 acquisition 产生更强状态补偿，分布仍保持较高机制可分性；reverse 后才明显下降至 `.602/.550`。", "",
        "## 冻结结论", "",
        "本实验没有证伪 residual point：完整 point 含有 Encoder/闭环响应信息。它证伪的是把高 point mechanism BAcc、较大 normal 或较低 normal 直接解释成“正确吸收/正确拒绝”。当前有效框架应改为 response-allocation audit，同时报告 `delta F`、`delta theta`、切向未解释变化和法向未解释变化。", "",
        "残差分布保留为训练参考下的跨波段依赖描述和机制表型；现有证据不支持把它升级为独立的响应忠实度、真实原因归因或风险分数。", "",
        "## 下一门槛", "",
        "下一步只需做共同输入、共同原始单位下的 PRO/5B Decoder 几何控制：匹配共有物理状态，比较有效秩、主夹角、rank-matched 投影以及同一 `delta x` 的 fixed-J 分配；再与分别重训系统的实际 `delta F` 对照。该实验用于拆开 Decoder 子空间、参数维数与 Encoder 重训总效应。",
    ])
    return "\n".join(lines) + "\n"


def main():
    scores = pd.read_csv(OUTPUT / "controller_sample_scores.csv.gz")
    predictions = pd.read_csv(OUTPUT / "mechanism_predictions.csv.gz")
    performance = pd.read_csv(OUTPUT / "mechanism_performance.csv")
    evidence = json.loads((OUTPUT / "evidence.json").read_text(encoding="utf-8"))

    domain = domain_performance(predictions)
    ci = bootstrap_domains(domain)
    family = family_summary(scores)
    stability = seed_stability(performance)
    domain.to_csv(OUTPUT / "domain_mechanism_performance.csv", index=False)
    ci.to_csv(OUTPUT / "domain_bootstrap_ci.csv", index=False)
    family.to_csv(OUTPUT / "controller_family_summary.csv", index=False)
    stability.to_csv(OUTPUT / "point_seed_stability.csv", index=False)
    (OUTPUT / "report_CN.md").write_text(
        report(scores, performance, ci, family, evidence), encoding="utf-8"
    )
    artifacts = [
        "domain_mechanism_performance.csv",
        "domain_bootstrap_ci.csv",
        "controller_family_summary.csv",
        "point_seed_stability.csv",
        "report_CN.md",
    ]
    status = {
        "schema": "exp36a_response_allocation_postanalysis_v1",
        "status": "complete",
        "domain_bootstrap_draws": 20000,
        "artifacts": {name: sha256(OUTPUT / name) for name in artifacts},
    }
    (OUTPUT / "postanalysis_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print((OUTPUT / "report_CN.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
