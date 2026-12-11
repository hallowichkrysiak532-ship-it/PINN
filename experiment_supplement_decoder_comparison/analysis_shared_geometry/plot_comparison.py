"""Draw the matched-seed comparison from the saved tables."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd


MODELS = ["Sun_Tran", "Sun_Plate", "Sun_Both"]
LABELS = ["Tran", "Plate", "Both"]
COLORS = ["#20756E", "#98602F", "#455F95"]
DEFAULT = Path(__file__).resolve().parent / "results"


def seed_lines(ax, table, labels, colors, limits, tick, ylabel, median=False, reference=None):
    x = np.arange(len(labels))
    for (_, row), jitter in zip(table.iterrows(), np.linspace(-0.045, 0.045, len(table))):
        ax.plot(x + jitter, row.to_numpy(), color="#97A5AA", marker="o", markersize=3,
                linewidth=0.9, alpha=0.78, zorder=2)
    center = table.median() if median else table.mean()
    ax.scatter(x, center, s=70, marker="D", color=colors, edgecolor="white", linewidth=1, zorder=3)
    for i, value in enumerate(center):
        ax.annotate(f"{value:.1f}", (i, table.iloc[:, i].max()), xytext=(0, 6),
                    textcoords="offset points", ha="center", color=colors[i], fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    if reference is not None:
        ax.axhline(reference, linestyle=(0, (4, 3)), color="#606B6B", linewidth=0.9, zorder=1)
        ax.text(2.32, reference, f"纯 5B\n{reference:.1f}%", ha="right", va="center",
                fontsize=8, color="#515D5D", bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set(xlim=(-0.34, 2.34), ylim=limits, xticks=x, xticklabels=labels, ylabel=ylabel)
    ax.yaxis.set_major_locator(MultipleLocator(tick))
    ax.grid(axis="y", color="#E5E9E9", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#AAB3B5")


def main(folder):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
        "axes.unicode_minus": False, "font.size": 10, "text.color": "#25383D",
        "axes.labelcolor": "#34484D", "xtick.color": "#34484D", "ytick.color": "#34484D",
    })
    fig, axs = plt.subplots(2, 2, figsize=(11, 8.2))
    fig.subplots_adjust(top=0.835, bottom=0.12, left=0.082, right=0.96, wspace=0.23, hspace=0.55)
    fig.text(0.065, 0.952, "同一叶片状态下的解码器 Jacobian 与残差分解", fontsize=20, fontweight="bold")
    fig.text(0.065, 0.905, "CABO 的 96 个状态（训练、验证各 48 个）   ·   5 个配对种子   ·   400–2399 nm",
             fontsize=11, color="#56686C")

    all_rows = pd.read_csv(folder / "projection_by_seed.csv").query("role == 'all'")
    pairs = pd.read_csv(folder / "jacobian_pairs_by_seed.csv").query("role == 'all' and first != 'Pure5B'")
    wide = pairs.pivot(index="seed", columns=["first", "second"], values="max_angle_deg")
    ordered = [(MODELS[0], MODELS[1]), (MODELS[0], MODELS[2]), (MODELS[1], MODELS[2])]
    ax = axs[0, 0]
    ax.set_title("A   六维切空间的最大主夹角", loc="left", fontweight="bold", pad=12)
    seed_lines(ax, wide[ordered], ["Tran / Plate", "Tran / Both", "Plate / Both"],
               ["#465E69"] * 3, (0, 26), 5, "主夹角（°）", median=True)
    for ax, probe, title, limits in [
        (axs[0, 1], "acq_shift_1nm", "B   相同参考光谱平移 1 nm", (25, 41)),
        (axs[1, 0], "reference_residual", "C   相同参考残差（实测减纯 5B）", (76, 89)),
    ]:
        subset = all_rows.loc[all_rows.probe.eq(probe)]
        wide = subset[subset.model.isin(MODELS)].pivot(index="seed", columns="model", values="tangent_fraction")
        reference = 100 * subset.loc[subset.model.eq("Pure5B"), "tangent_fraction"].item()
        ax.set_title(title, loc="left", fontweight="bold", pad=12)
        seed_lines(ax, 100 * wide[MODELS], LABELS, COLORS, limits, 4 if probe == "acq_shift_1nm" else 3,
                   "切向能量占比（%）", reference=reference)

    ax = axs[1, 1]
    cross = (all_rows.query("probe == 'sun_residual'")
             .pivot_table(index="generator", columns="model", values="tangent_fraction").loc[MODELS, MODELS] * 100)
    cmap = LinearSegmentedColormap.from_list("leaf", ["#F2F6F5", "#C3DAD3", "#82B2A5", "#387568"])
    arr = cross.to_numpy()
    lo, hi = 5 * np.floor(arr.min() / 5), 5 * np.ceil(arr.max() / 5)
    ax.imshow(arr, cmap=cmap, vmin=lo, vmax=hi, aspect="auto", interpolation="nearest")
    for i, j in np.ndindex(arr.shape):
        color = "#10251F" if (arr[i, j] - lo) / (hi - lo) < 0.90 else "white"
        ax.text(j, i, f"{arr[i, j]:.1f}%", ha="center", va="center", color=color, fontsize=12)
        if i == j:
            ax.add_patch(Rectangle((j - 0.487, i - 0.478), .974, .956, fill=False, lw=1.5, edgecolor="#263F43"))
    ax.set(xticks=range(3), xticklabels=LABELS, yticks=range(3), yticklabels=LABELS,
           xlabel="投影所用 Jacobian", ylabel="残差来自")
    ax.tick_params(length=0)
    ax.set_title("D   各模型残差的切向能量占比", loc="left", fontweight="bold", pad=12)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(0.065, 0.043,
             "细线连接同一训练种子。菱形在 A 表示种子中位数，在 B、C 表示种子均值。D 的方框标出各模型自身残差的分解。",
             fontsize=9, color="#56686C")
    fig.savefig(folder / "comparison.png", dpi=190, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT)
    main(parser.parse_args().results)
