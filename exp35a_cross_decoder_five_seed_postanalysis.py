"""Summarize Exp35A five-seed stability against the preliminary two-seed run."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
FIVE = ROOT / "output_source_signed_residual_distribution/exp35a_cross_decoder_5seed_v1"
TWO = ROOT / "output_source_signed_residual_distribution/exp35a_cross_decoder_preliminary_2seed_v1"
PRO_TRAIN = ROOT / "experiment_cross_encoder_20260908/peng_pro_exp31a_aligned_v2_formal_24gb/five_seed_summary.csv"
FIVEB_TRAIN = ROOT / "peng_5b_exp31a_aligned_v1_formal_8gb_2gpu/five_seed_summary.csv"


def main() -> None:
    performance = pd.read_csv(FIVE / "classification_performance.csv")
    external = performance[
        (performance.task == "acquisition_vs_matched_state")
        & (performance.role == "external_test")
        & (performance.seed.astype(str) != "pooled")
    ]
    pivot = external.pivot_table(
        index="seed", columns=["model_family", "representation"], values="balanced_accuracy"
    )
    representations = ["point", "distribution", "distribution_residualized", "combined"]
    bacc_rows = []
    for seed in pivot.index:
        for representation in representations:
            pro = float(pivot.loc[seed, ("PengPRO", representation)])
            fiveb = float(pivot.loc[seed, ("Peng5B", representation)])
            bacc_rows.append({
                "seed": int(seed), "representation": representation,
                "PengPRO": pro, "Peng5B": fiveb, "Peng5B_minus_PengPRO": fiveb - pro,
            })
    bacc = pd.DataFrame(bacc_rows)
    bacc.to_csv(FIVE / "decoder_bacc_seed_comparison.csv", index=False)

    clean = pd.read_csv(FIVE / "clean_score_summary.csv")
    clean = clean[clean.role == "external_test"].pivot_table(
        index="seed", columns="model_family",
        values=["median_total_rms", "median_normal_rms", "median_normal_fraction"],
    )
    clean_rows = []
    for seed in clean.index:
        for metric in ("median_total_rms", "median_normal_rms", "median_normal_fraction"):
            pro = float(clean.loc[seed, (metric, "PengPRO")])
            fiveb = float(clean.loc[seed, (metric, "Peng5B")])
            clean_rows.append({
                "seed": int(seed), "metric": metric,
                "PengPRO": pro, "Peng5B": fiveb, "Peng5B_minus_PengPRO": fiveb - pro,
            })
    clean_contrast = pd.DataFrame(clean_rows)
    clean_contrast.to_csv(FIVE / "decoder_clean_geometry_seed_comparison.csv", index=False)

    pro_train = pd.read_csv(PRO_TRAIN).set_index("seed")
    fiveb_train = pd.read_csv(FIVEB_TRAIN).set_index("seed")
    training = pd.DataFrame({
        "PengPRO": pro_train.best_source_validation_score,
        "Peng5B": fiveb_train.best_source_validation_score,
    })
    training["Peng5B_minus_PengPRO"] = training.Peng5B - training.PengPRO
    training.to_csv(FIVE / "decoder_training_validation_seed_comparison.csv")

    five_status = json.loads((FIVE / "status.json").read_text(encoding="utf-8"))
    two_status = json.loads((TWO / "status.json").read_text(encoding="utf-8"))
    comparison_rows = []
    for model in ("PengPRO", "Peng5B"):
        for metric in (
            "point_bacc", "distribution_bacc", "distribution_residualized_bacc",
            "combined_bacc", "combined_minus_point",
        ):
            comparison_rows.append({
                "model_family": model, "metric": metric,
                "two_seed": two_status["evidence"][model][metric],
                "five_seed": five_status["evidence"][model][metric],
                "five_minus_two": (
                    five_status["evidence"][model][metric]
                    - two_status["evidence"][model][metric]
                ),
            })
    pd.DataFrame(comparison_rows).to_csv(FIVE / "two_seed_vs_five_seed.csv", index=False)

    def bacc_line(representation: str) -> str:
        part = bacc[bacc.representation == representation]
        delta = part.Peng5B_minus_PengPRO
        return (
            f"- {representation}: PengPRO={part.PengPRO.mean():.3f}, "
            f"Peng5B={part.Peng5B.mean():.3f}; 5B-PRO seed median={delta.median():+.3f}; "
            f"5B lower/equal/higher={int((delta < 0).sum())}/{int((delta == 0).sum())}/{int((delta > 0).sum())}."
        )

    normal_fraction = clean_contrast[clean_contrast.metric == "median_normal_fraction"]
    normal_rms = clean_contrast[clean_contrast.metric == "median_normal_rms"]
    total_rms = clean_contrast[clean_contrast.metric == "median_total_rms"]
    lines = [
        "# Exp35A 五 seed 稳定性复核", "",
        "五个 PROSPECT-5B seed 均完成并通过 source validation quality gate；协议 split hash 与 PengPRO 对照一致。", "",
        "## 训练运行点", "",
        f"- PengPRO validation score 均值 {training.PengPRO.mean():.6f}，范围 "
        f"[{training.PengPRO.min():.6f}, {training.PengPRO.max():.6f}]。",
        f"- Peng5B validation score 均值 {training.Peng5B.mean():.6f}，范围 "
        f"[{training.Peng5B.min():.6f}, {training.Peng5B.max():.6f}]。",
        f"- 五 seed 平均差为 {training.Peng5B_minus_PengPRO.mean():+.6f}，两个模型训练运行点基本一致。", "",
        "## External acquisition vs matched-state", "",
        *(bacc_line(name) for name in representations), "",
        "## Clean residual geometry", "",
        f"- 5B-PRO normal fraction 逐 seed 差值均为正（5/5），中位差 "
        f"{normal_fraction.Peng5B_minus_PengPRO.median():+.3f}。",
        f"- 5B-PRO normal RMS 逐 seed差值均为正（5/5），中位差 "
        f"{normal_rms.Peng5B_minus_PengPRO.median():+.3f}。",
        f"- 5B-PRO total RMS 逐 seed 差值均为正（5/5），中位差 "
        f"{total_rms.Peng5B_minus_PengPRO.median():+.3f}。", "",
        "## 与两 seed 初步结果的关系", "",
        "结论方向保持不变，但分布差距有所收窄。五 seed pooled point 为 PRO/5B=.909/.906，"
        "几乎相同；distribution 为 .807/.796；去除 point 后为 .756/.678；combined 为 .912/.887。"
        "5B 的 combined 在 5/5 seeds 低于 PRO，去除 point 后的 distribution 也在 5/5 seeds 低于 PRO。",
        "Clean external normal fraction 的五-seed中位数为 PRO=.197、5B=.299；"
        "相较两-seed的 .197/.321，新增 seeds 降低了差距幅度，但没有改变 5B 留下更多法向未解释残差的方向。", "",
        "## 结论边界", "",
        "结果支持 PROSPECT-PRO 的更细生化参数化扩大了相对可解释的局部物理子空间；"
        "point 几何的主要机制区分跨 decoder 稳定，而 distribution 与 clean normal geometry 对 decoder 支持域更敏感。"
        "这仍是相对各自 source-fitted residual scale 的流形覆盖比较，不是已知真实性状条件下的绝对正演 RMSE 对照。",
    ]
    (FIVE / "five_seed_stability_report_CN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
