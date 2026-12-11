"""Produce the compact five-system tables and the comparison figure."""

from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "results"
FIVE, PRO = "PROSPECT-5B", "PROSPECT-PRO"
NAMES = [FIVE, PRO, "Sun_Tran", "Sun_Plate", "Sun_Both"]
LABELS = ["5B", "PRO", "Sun_Tran", "Sun_Plate", "Sun_Both"]
PHYSICAL = (FIVE, PRO)
COLORS = ["#515E70", "#805786", "#197468", "#94622F", "#3B6695"]


def cross_residuals():
    t = pd.read_csv(OUT / "fixed_by_seed.csv").query("chart=='shared6' and probe=='leaf_residual'")
    lookup = t.set_index(["role", "model", "generator", "seed"]).tangent_fraction
    seeds = sorted(set(t.seed).difference({0}))
    rows = []
    for role in ("all", "train", "validation"):
        def get(a, b, seed):
            index = 0 if a in PHYSICAL and b in PHYSICAL else seed
            return lookup.loc[role, a, b, index]
        for a, b in combinations(NAMES, 2):
            repeats = [0] if a in PHYSICAL and b in PHYSICAL else seeds
            for seed in repeats:
                aa, ba, ab, bb = get(a, a, seed), get(b, a, seed), get(a, b, seed), get(b, b, seed)
                geometry = 50*((aa-ba) + (ab-bb))
                vector = 50*((aa-ab) + (ba-bb))
                total = 100*(aa-bb)
                np.testing.assert_allclose(geometry+vector, total, atol=1e-12)
                rows.append(dict(role=role, first=a, second=b, seed=seed, geometry_pp=geometry,
                                 residual_vector_pp=vector, total_pp=total))
    pd.DataFrame(rows).to_csv(OUT / "residual_contrasts_by_seed.csv", index=False)


def build_summary():
    fixed = pd.read_csv(OUT / "fixed_summary.csv").query("chart=='shared6' and role=='all'")
    loops = pd.read_csv(OUT / "loop_summary.csv").query("role=='all'")
    feasible = pd.read_csv(OUT / "shared_boundary.csv").query("role=='all' and probe=='acq_shift_1nm'")
    state = fixed[fixed.probe.str.startswith("state_")]
    table = fixed[fixed.probe.isin(["acq_scale", "acq_offset", "acq_shift_1nm", "measured_shift_1nm", "reference_residual"])]
    result = (table.pivot(index="model", columns="probe", values="tangent_fraction")
              .add_suffix("_fraction").reindex(NAMES))
    result["feasible_shift_fraction"] = feasible.set_index("model").feasible_fraction
    result["state_probe_min_fraction"] = state.groupby("model").tangent_fraction.min()
    result["state_probe_mean_fraction"] = state.groupby("model").tangent_fraction.mean()
    own = fixed[(fixed.probe=="leaf_residual") & (fixed.generator==fixed.model)].set_index("model")
    result["own_residual_rms"] = own.total_rms
    result["own_residual_tangent_fraction"] = own.tangent_fraction
    selected = loops[loops.probe=="acq_shift_1nm"].set_index("model")
    for col in ("response_gain", "alignment", "normal_at_local6", "normal_at_local_native", "normal_at_matched6"):
        result["shift_"+col] = selected[col]
    result["mean_state6_target_error"] = loops[loops.probe.str.startswith("state_")].groupby("model").state6_relative_error.mean()
    # Exp36B pooled the original 15 probes only, after averaging training seeds per leaf/probe.
    fixed_leaf = pd.read_csv(OUT / "fixed_by_leaf.csv.gz").query("chart=='shared6'")
    loop_leaf = pd.read_csv(OUT / "loop_by_leaf.csv.gz")
    keys = ["model", "anchor_id", "probe", "generator"]
    fg = fixed_leaf[fixed_leaf.probe.str.startswith(("acq_", "state_"))].groupby(keys).tangent_fraction.mean()
    lg = loop_leaf[loop_leaf.probe.str.startswith(("acq_", "state_"))].groupby(keys).response_gain.mean()
    if not fg.index.equals(lg.index) or len(fg) != 5*96*15:
        raise ValueError("Unequal probe sets for fixed-versus-closed-loop comparison")
    points = pd.concat((fg, lg), axis=1)
    for name in NAMES:
        sample = points.loc[name]
        result.loc[name, "fixed6_vs_gain_spearman"] = sample.tangent_fraction.corr(sample.response_gain, method="spearman")
    result.to_csv(OUT / "five_model_summary.csv")
    return result


def clean(ax, grid="y"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#B9C3C1")
    ax.tick_params(length=0, pad=4)
    ax.grid(axis=grid, color="#E3E9E7", lw=0.8)
    ax.set_axisbelow(True)


def plot(table):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 10, "text.color": "#24393D",
                         "axes.labelcolor": "#324C50", "xtick.color": "#324C50", "ytick.color": "#324C50"})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    fig.subplots_adjust(left=.105, right=.965, bottom=.125, top=.84, wspace=.27, hspace=.62)
    fig.text(.065, .948, "五种叶片解码器对同一光谱扰动的响应", fontweight="bold", fontsize=21)
    fig.text(.066, .900, "96 个 CABO 状态（训练、验证各 48 个）   ·   400–2399 nm   ·   5 组配对编码器", fontsize=11, color="#526B6D")

    ax = axes[0,0]
    ax.set_title("A   共同六性状下的切向能量占比", loc="left", fontweight="bold", pad=11)
    cols = ["acq_shift_1nm_fraction", "acq_scale_fraction", "acq_offset_fraction", "reference_residual_fraction"]
    values = 100*table[cols].to_numpy()
    cmap = LinearSegmentedColormap.from_list("leaf", ["#ECF3F0", "#BCD9CF", "#6AA696", "#225F52"])
    ax.imshow(values, vmin=25, vmax=100, cmap=cmap, aspect="auto")
    for (i,j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:.1f}%", ha="center", va="center", fontsize=10,
                color="white" if value > 81 else "#132F28")
    ax.set(xticks=range(4), xticklabels=["平移 1 nm", "增益 +2%", "常数偏置", "共同参考残差"],
           yticks=range(5), yticklabels=LABELS)
    ax.tick_params(length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax = axes[0,1]
    ax.set_title("B   相对纯 5B 的最大主夹角", loc="left", fontweight="bold", pad=11)
    angles = pd.read_csv(OUT / "pair_summary.csv").query("role=='all'")
    for idx, name in enumerate(NAMES[1:]):
        row = angles[((angles["first"]==FIVE)&(angles["second"]==name)) | ((angles["second"]==FIVE)&(angles["first"]==name))].iloc[0]
        ax.hlines(idx, row.min_seed_angle, row.max_seed_angle, color="#8B9C9E", lw=2)
        ax.scatter(row.max_angle_deg, idx, color=COLORS[idx+1], marker="D", s=45, zorder=3)
        ax.text(row.max_seed_angle+.5, idx, f"{row.max_angle_deg:.1f}°", va="center", color=COLORS[idx+1])
    ax.set(yticks=range(4), yticklabels=LABELS[1:], xlim=(0,17.5), ylim=(3.6,-.6),
           xlabel="逐叶最大主夹角的中位数（°）", xticks=[0,4,8,12,16])
    clean(ax, "x")

    ax = axes[1,0]
    ax.set_title("C   PRO 的 1 nm 平移分解", loc="left", fontweight="bold", pad=11)
    bounds = pd.read_csv(OUT / "pro_boundary.csv").query("role=='all' and probe=='acq_shift_1nm'").set_index("chart")
    bounds = bounds.loc[["named6", "plus_composition", "plus_anth", "full8"]]
    x = np.arange(4)
    for offset, col, color, label in [(-.19, "linear_fraction", "#307B6E", "有符号切空间"),
                                       (.19, "feasible_fraction", "#C39764", "Anth、Brown 满足下界")]:
        heights = 100*bounds[col].to_numpy()
        ax.bar(x+offset, heights, width=.35, color=color, label=label, zorder=2)
        for pos, h in zip(x+offset, heights):
            ax.text(pos, h+.8, f"{h:.1f}", ha="center", fontsize=8)
    ax.set(xticks=x, xticklabels=["共同六性状", "加干物质配比", "加 Anth", "全部八维"],
           ylabel="投影能量占比（%）", ylim=(0,62), yticks=[0,15,30,45,60])
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=8, handlelength=1.2, columnspacing=1)
    clean(ax)

    ax = axes[1,1]
    ax.set_title("D   1 nm 平移的实际闭环响应增益", loc="left", fontweight="bold", pad=11)
    seeds = pd.read_csv(OUT / "loop_by_seed.csv").query("role=='all' and probe=='acq_shift_1nm'")
    for i, name in enumerate(NAMES):
        vals = seeds.loc[seeds.model.eq(name)].sort_values("seed").response_gain.to_numpy()
        ax.scatter(i+np.linspace(-.09, .09, len(vals)), vals, s=16, color="#9DAAAA", zorder=2)
        ax.scatter(i, vals.mean(), marker="D", s=57, color=COLORS[i], edgecolor="white", zorder=3)
        ax.annotate(f"{vals.mean():.3f}", (i, vals.max()), xytext=(0,6), textcoords="offset points",
                    ha="center", fontsize=9, color=COLORS[i])
    span = max(.08, seeds.response_gain.max()-seeds.response_gain.min())
    ax.set(xticks=range(5), xticklabels=LABELS, ylabel="重建变化范数 / 输入变化范数",
           ylim=(max(0,seeds.response_gain.min()-.15*span), seeds.response_gain.max()+.24*span), xlim=(-.45,4.45))
    clean(ax)
    fig.text(.065,.052,"共同参考残差为实测光谱减两种纯物理模型的平均预测。B 显示种子中位数和范围。D 的灰点为各训练种子，菱形为均值。",fontsize=9,color="#536A6E")
    fig.savefig(OUT/"five_decoders.png", dpi=185, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cross_residuals()
    plot(build_summary())
