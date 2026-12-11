# Sun 解码器补充对比

三组均从 Sun 等人随文的 `SI_code_PINN.ipynb` 移植，使用项目纯 PROSPECT-5B 基线的光学系数。每组的 `decoder.py` 定义 CNN 接入的位置。

| 实现 | CNN 的输入和输出 | 物理分支与 CNN 分支在哪里混合 |
| --- | --- | --- |
| `Sun_Tran` | 光学厚度 → 单层内部透射率 | 在透射率上混合，再经过物理平板模型得到反射率 |
| `Sun_Plate` | 物理透射率、界面系数、结构参数 N → 整叶反射率 | 在反射率上混合 |
| `Sun_Both` | 光学厚度、界面系数、结构参数 N → 整叶反射率 | 在反射率上混合，CNN 直接从光学厚度预测整叶响应 |

## 在项目根目录调用

在 `period 1 prospect_pro and VAE` 中启动 Python 或 Jupyter。下面用两条 CABO 训练样本的完整性状检查初始模型的输出。

```python
from experiment_supplement_decoder_comparison import SunPlateDecoder
from experiment_supplement_decoder_comparison.utils import load_comparison_data

train, validation, unlabelled, registry = load_comparison_data()
_, traits = train["CABO"]
theta = traits[traits.isfinite().all(dim=1)][:2]
decoder = SunPlateDecoder()
mixed, replacement = decoder(theta)
```

- `utils/data.py` 复用 Exp31A 的五源划分，每次加载时校验样本登记表。三组都可从 `utils` 导入同一个八输出编码器 `Peng2025PROAdaptedEncoder`。
- `decoder(theta)` 接收项目的八个归一化性状。转换到 5B 时跳过 Anth，将 Prot 和 CBC 各自还原成物理单位后相加得到 Cm。已有六个物理性状时，可按 `[N, Cab, Car, Brown, Cw, Cm]` 的顺序直接调用 `decoder.forward_physical(traits)`。
- 两个返回值分别是混合反射率、被替换模块完全走 CNN 分支时的反射率。形状均为 `[batch, 1, 2001]`，波长为 400–2400 nm，间隔 1 nm。三个类默认都从新权重起步。

## 残差几何

`utils/optics.py` 保留原 notebook 训练时的梯度路径，包括 E1 项的梯度截断，以及 Plate 和 Both 对纯物理反射率分支的梯度截断。比较解码器对性状变化的实际响应时，沿用 Exp36B 的做法，在相同物理状态下用有限差分计算混合反射率的 Jacobian。

零吸收时单层内部透射率取 1。透射率与 1 的差达到浮点舍入精度时，共用平板函数采用无吸收叠层的解析极限。

15 个联合训练检查点在 96 个共同 CABO 状态上的有限差分、扰动投影和残差交叉投影结果见[三种解码器的 Jacobian 与残差分解](analysis_shared_geometry/report_CN.md)。

在相同状态与扰动下加入纯 PROSPECT-5B、PROSPECT-PRO，并检验浓度下界与配套编码器实际响应的结果见[五种解码器对照及其与原研究的关系](analysis_five_decoders/report_CN.md)。

三种 Sun 与纯 5B 在相同六性状下的前向误差、编码器互换、源域参考残差筛查和实测性状精度见[Sun 与纯 5B 的专项对照](analysis_five_decoders/sun_vs_5b_CN.md)。
