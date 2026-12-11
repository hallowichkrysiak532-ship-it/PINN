"""Plot the fixed-state, frozen residual and trait accuracy comparisons."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors, font_manager
from matplotlib.ticker import PercentFormatter

from sun_5b_real_residuals import DEST, FIVE, MODELS


def plot():
    family = [name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC")
              if name in {font.name for font in font_manager.fontManager.ttflist}]
    plt.rcParams.update({"font.family": family + ["DejaVu Sans"], "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 12})
    sun = list(MODELS[1:])
    x = np.arange(len(sun))
    names = ["5B", "Tran", "Plate", "Both"]
    labels = [model.replace("Sun_", "") for model in sun]
    ink, blue, orange = "#273747", "#286D82", "#B6582E"
    fig, grid = plt.subplots(2, 2, figsize=(11.8, 7.8), layout="constrained")
    rescue = pd.read_csv(DEST/"forward_correction_summary.csv").query("role=='all'").set_index("model").loc[sun]
    ax = grid[0,0]
    for offset, col, label, color in (
        (-0.24,"total_reduction_pct","总残差",ink), (0,"tangent_contribution_pp","切向贡献",blue),
        (0.24,"normal_contribution_pp","法向贡献",orange)):
        bar = ax.bar(x + offset, rescue[col], width=0.22, label=label, color=color)
        ax.bar_label(bar, fmt="%.1f", padding=2, fontsize=8)
    ax.axhline(0, color="#70808A", linewidth=0.8)
    ax.set(xticks=x, xticklabels=labels, ylim=(-10,25.0), ylabel="占 5B 总残差平方能量（%）")
    ax.set_title("A   固定同一叶片状态，光谱误差减少多少", pad=10)
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=9, columnspacing=1)

    ax = grid[0,1]
    response = pd.read_csv(DEST/"trait_response_summary.csv").query("role=='all'").pivot(
        index="model",columns="trait",values="amplitude_ratio_median")
    traits = ["N","Cab","Car","Brown","Cw","Cm"]
    values = response.loc[sun,traits].to_numpy()
    norm = colors.TwoSlopeNorm(vmin=0.74, vcenter=1.0, vmax=1.26)
    cmap = colors.LinearSegmentedColormap.from_list("response",["#4D91AE","#FAF9F5","#DC835B"])
    ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
    for i,j in np.ndindex(values.shape):
        ax.text(j,i,f"{values[i,j]:.2f}",ha="center",va="center",color="#182F38")
    ax.set(xticks=range(6), xticklabels=traits, yticks=x, yticklabels=labels,
           xlabel="分别增加同一性状，1.00 表示与 5B 响应幅度相同")
    ax.tick_params(length=0,pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("B   相同性状增量的光谱响应幅度比（Sun / 5B）", pad=10)

    ax = grid[1,0]
    auc = pd.read_csv(DEST/"auc_by_seed.csv")
    xx = np.arange(len(MODELS))
    for j,model in enumerate(MODELS):
        values = []
        for k,(metric,color,label,marker) in enumerate((
            ("point_index",orange,"点几何","o"),("conditional_distribution_index",blue,"条件化残差分布","D"))):
            group = auc.loc[auc.model.eq(model)&auc.metric.eq(metric)].sort_values("seed").auc.to_numpy()
            values.append(group.mean())
            ax.scatter(j+np.linspace(-0.11,0.11,len(group)),group,s=13,color=color,alpha=.44,zorder=3)
            ax.scatter(j,group.mean(),marker=marker,s=48,color=color,zorder=4,label=label if j==0 else None)
            ax.annotate(f"{group.mean():.3f}",(j,group.mean()),xytext=(0,8 if k else -16),
                        textcoords="offset points",ha="center",fontsize=9,color=ink)
        ax.plot([j,j],values,color="#BBC8C9",lw=1.2)
    ax.set(xticks=xx,xticklabels=names,xlim=(-.4,3.4),ylim=(.50,1.01),ylabel="外域 vs 源域验证集的 AUC")
    ax.set_title("C   冻结源域参考后，能否识别外域光谱", pad=10)
    ax.legend(loc="lower right",ncol=2,frameon=False,fontsize=9)

    ax = grid[1,1]
    task = pd.read_csv(DEST.parent/"trait_accuracy"/"scores_by_seed.csv").query("role=='CABO_48_val_anchors'")
    traits = task.pivot(index="model",columns="seed",values="macro_mse")
    trait_change = 100*(traits.loc[sun]/traits.loc[FIVE]-1).mean(axis=1)
    swaps = pd.read_csv(DEST/"encoder_swap_summary.csv").query("role=='validation'").set_index("model").loc[sun]
    for offset,delta,label,color in ((-.25,-swaps.registered_gain_pct,"登记状态光谱",ink),
                                      (0,-swaps.fitted_gain_pct,"反演状态光谱",orange),
                                      (.25,trait_change,"三项性状",blue)):
        bar = ax.bar(x+offset,delta,width=.23,color=color,label=label)
        ax.bar_label(bar,fmt="%+.1f",padding=2,fontsize=8)
    ax.axhline(0,color="#70808A",linewidth=.9)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
    ax.set(xticks=x,xticklabels=labels,ylim=(-35,90),ylabel="相对 5B 的 MSE 变化（负值为改善）")
    ax.set_title("D   同一批 48 个验证状态的光谱与性状误差", pad=10)
    ax.legend(loc="upper center",frameon=False,ncol=3,fontsize=9,columnspacing=1)
    for ax in (grid[0,0],grid[1,0],grid[1,1]):
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#DFE4E5",linewidth=.6)
        ax.spines["left"].set_color("#A5B1B4")
        ax.spines["bottom"].set_color("#A5B1B4")
    fig.savefig(DEST/"sun_vs_5b.png",dpi=170,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
