"""Generate the Chinese experiment index and six replacement paragraphs from verified tables."""
import sys,html
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
import mistune
D=['P0-2_same_leaf','P0-3_refit','P0-4_boundary','P1-2_source_AUC','P1-3_batch_risk','P1-1_missed_alarms']
T=['同叶正演与闭环误差分解','神经修正方向与有界重拟合','花青素边界与双向平移','普通光谱与随机投影基线','批次超阈与域内风险排序','单谱报警与受损漏报']
Q=[5,6,8,12,13,14]; P=['P0-2','P0-3','P0-4','P1-2','P1-3','P1-1']
short={'PROSPECT-5B':'5B','PROSPECT-PRO':'PRO','Sun_Tran':'Tran','Sun_Plate':'Plate','Sun_Both':'Both'}
def tab(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+
        ['| '+' | '.join(str(v) for v in row)+' |' for row in rows])
def read(i,file):return pd.read_csv(ROOT/D[i]/file)
def record(i,title,txt,detail,links):
    return dict(i=i,heading=f'问题 {Q[i]}　{title}',text=txt,detail=detail.strip(),links=links)
def link(title,f):return f'[{title}]({f})'
def one(df,**keys):
    for k,v in keys.items():df=df[df[k]==v]
    assert len(df)==1,(len(df),keys)
    return df.iloc[0]
def fmt(v,d=4):return f'{v:.{d}f}' if np.isfinite(v) else '—'
def pc(v,d=2):return f'{100*v:.{d}f}%' if np.isfinite(v) else '—'
def main():
    meta=json.loads((ROOT/'00_protocol/metadata_checks.json').read_text())
    auditj=lambda i: json.loads((ROOT/D[i]/'validation.json').read_text())
    a=read(0,'paired_summary_ci.csv').query("subset=='all832' and rule=='registered' and cluster=='site_group'")
    aa=a[a.model=='Sun_Plate'].set_index('metric')
    f,s,c,cl=aa.loc['forward_mse'],aa.loc['state_mse'],aa.loc['cross_mse'],aa.loc['closed_mse']
    fgain=100*f.delta_vs_5B/(f['mean']-f.delta_vs_5B);cgain=100*cl.delta_vs_5B/(cl['mean']-cl.delta_vs_5B)
    p0=f'在 832 个 CABO 完整验证样本上，Sun_Plate 相对纯 5B 的正演光谱 MSE 降低 {abs(fgain):.1f}%，闭环 MSE 增加 {cgain:.1f}%。逐叶分解显示，正演项、状态改变量平方项和交叉项的配对差分别为 {f.delta_vs_5B:.6f}、{s.delta_vs_5B:.6f} 和 {c.delta_vs_5B:+.6f}。交叉项的抵消减弱，三项相加得到闭环差 {cl.delta_vs_5B:+.6f}，按项目内样地重抽样的 95% 区间为 [{cl.low:.6f}, {cl.high:.6f}]。剔除与训练集共享植株的 56 个样本后方向保持一致；48 个验证锚点均来自训练中未出现的植株。'.replace('；','。')
    cn=['正演残差平方','状态改变量平方','交叉项','闭环残差平方','三性状 MSE']
    rr=[]
    for k,n in zip(['forward_mse','state_mse','cross_mse','closed_mse','primary_trait_mse'],cn):
        v=aa.loc[k];rr.append([n,fmt(v['mean']-v.delta_vs_5B,7),fmt(v['mean'],7),f'{v.delta_vs_5B:+.7f}',f'[{v.low:.7f}, {v.high:.7f}]'])
    parts=[record(0,T[0],p0,'''
832 与 48 分别汇总。后者是前者的子集。五系统使用相同的 2,000 个波段（400–2399 nm）、同一组参考状态和同一叶片配对。设 f = x − F(θ参考)，d = F(θ预测) − F(θ参考)，闭环残差为 f − d。下表前三项都除以波段数，单位为反射率平方。逐叶存档同时保留未除以 2,000 的原始能量。三性状 MSE 是归一化 Cab、Car、Cw 的均方误差。

'''+tab(['指标','纯 5B','Sun_Plate','Plate 减 5B','95% 样地区间'],rr)+'''

参考状态敏感性采用四种设置。主设置保留登记的 N 并把 Anth 设为零。另三种依次将 Anth 设为 1 μg/cm²，将 N 替换为 CABO 训练样本中位数 1.7130，以及同时替换两项。Brown 在四种设置中保持参考零值。改变参考状态不改变实测光谱或编码器输出，闭环 MSE 因而保持相同。Sun_Plate 在这四种设置的全量正演 MSE 均低于 5B。仅替换 N 时，纯 PRO 的正演 MSE 从 0.000576 增至 0.001183，可见不同系统对参考状态的敏感度不同。

同一样本先平均五个种子。832 个样本对应 778 个项目与样地内的植株标识、51 个项目与样地组合。以样本、植株或样地为单位做 4,000 次配对 bootstrap，均在重抽后按实际样本数加权。十组模型两两对照另表给出。闭环恒等式在全部逐叶记录上的最大绝对误差为 8.35×10⁻¹⁸。''',
        [('配对差与三种区间','paired_summary_ci.csv'),('原始平方范数和交叉内积','unscaled_leaf_energies.csv.gz'),('全部十组模型对照','all_model_pairs.csv'),('逐叶逐种子 MSE 项','leaf_seed_terms.csv.gz'),('剔除与训练集共享植株后的结果','../00_protocol/CABO_train_plant_exclusion.csv')])]
    b=read(1,'summary.csv').query("role=='all'")
    get=lambda m,k:one(b,model=m,metric=k)
    rem=get('Sun_Plate','residual_energy_fraction')
    cosT=get('Sun_Plate','cos_T');cosN=get('Sun_Plate','cos_N')
    p1=f'以固定 5B 的共享六参数切空间为参照，Sun_Plate 切向与法向修正对原残差的方向余弦中位数分别为 {cosT["median"]:.3f} 和 {cosN["median"]:.3f}。在 96 个锚点上逐种子用纯 5B 有界重拟合 Sun_Plate 输出，480 次求解全部收敛。五种子先按锚点平均后，剩余修正能量占比的中位数为 {pc(rem["median"])}，均值为 {pc(rem["mean"])}，第 95 百分位为 {pc(rem.p95)}。这支持 5B 参数调整能在多数锚点上近似该输出，精度随叶片而变，不能据此断言两个系统全局等价。'
    parts.append(record(1,T[1],p1,'''
三种混合解码器都计算切向和法向余弦。参考切空间取原始 5B 在相同登记状态的 Jacobian，归一化差分步长 0.005，相对 SVD 截断 10⁻⁴。下表先在同叶内均值汇总五种子，再跨 96 个锚点取中位数。48 训练锚点与 48 验证锚点的分层结果均在汇总表中。

'''+tab(['混合解码器','切向余弦','法向余弦'],[[short[m],fmt(get(m,'cos_T')['median'],3),fmt(get(m,'cos_N')['median'],3)] for m in ('Sun_Tran','Sun_Plate','Sun_Both')])+'''

有界拟合按回应指定的 Sun_Plate 输出进行。使用 SciPy 最小二乘从登记状态起步，分别拟合 N、Cab、Car、Brown、Cw 和 Cm。归一化变量限制在 [0,1]，对应物理范围分别是 [1,5]、[0,200]、[0,50]、[0,2]、[0,0.06] 和 [0,0.055]。计算优化目标时使用双精度输入，最终能量比用原始 FP32 解码器重算。能量分母为拟合前 ‖F_Plate(θ参考)−F_5B(θ参考)‖²。所有位移只描述产生近似光谱的参数变化，不能解释为真实叶性状变化。

'''+tab(['拟合后减参考','单位','中位数','第 5 至 95 百分位'],[[k,unit,fmt(get('Sun_Plate','delta_'+k)['median'],dig),f'[{get("Sun_Plate","delta_"+k).p05:.{dig}f}, {get("Sun_Plate","delta_"+k).p95:.{dig}f}]'] for k,unit,dig in [('N','无量纲',3),('Cab','μg/cm²',2),('Car','μg/cm²',2),('Brown','模型单位',5),('Cw','g/cm²',5),('Cm','g/cm²',5)]]),
        [('分层分布与重拟合结果','summary.csv'),('480 次求解的参数位移和终止状态','bounded_fits.csv.gz'),('切向与法向逐叶余弦','directions_by_leaf.csv.gz'),('与原归档的数值一致性','validation.json')]))
    o=read(2,'open_summary.csv').query("role=='all' and baseline=='common'")
    value=lambda anth,prob,ch:one(o,anth_ug_cm2=anth,probe=prob,chart=ch).explained_fraction
    p2=f'在 96 个 CABO 参考状态将 Anth 设为零时，+1 nm 差谱的无约束投影能量占比为 {pc(value(0,"plus1","G1"))}。只限制 Anth 的严格 G2 为 {pc(value(0,"plus1","G2"))}，全边界 G4 为 {pc(value(0,"plus1","G4"))}。G4 对严格 −v 和真实 −1 nm 分别为 {pc(value(0,"negative_v","G4"))} 和 {pc(value(0,"minus1","G4"))}。将模拟 Anth 移至 4 μg/cm² 并重算参考谱与 Jacobian 后，G4 对严格反向两向的差距从 {abs(value(0,"plus1","G4")-value(0,"negative_v","G4"))*100:.2f} 降至 {abs(value(4,"plus1","G4")-value(4,"negative_v","G4"))*100:.2f} 个百分点。该效应适用于给定参考状态的局部几何，不能用来推断真实绿叶 Anth 为零。'
    parts.append(record(2,T[2],p2,'''
“共同参考谱”取同一状态下 5B 和 PRO 的均值。+1 nm 向长波移动一格并重复首端点，真实 −1 nm 向短波移动一格并重复末端点。严格 −v 直接将 +1 nm 差谱取负。实测谱也按这三种定义独立计算。G1 为全八参数无约束，G2 仅限制 Anth，G3 固定 Anth 而释放其他变量，G4 保留全部活跃边界，G5 用共享六参数。另算同一线性化下完整参数盒约束。G6 分别在 1、4、8 μg/cm² 重新生成基线、差谱和 Jacobian。进入内部以后 G2 在局部按定义允许双向变化，G4 和有限步长盒约束提供额外检验。

'''+tab(['Anth','对照','+1 nm','严格 −v','真实 −1 nm'],[[v,ch,pc(value(v,'plus1',ch)),pc(value(v,'negative_v',ch)),pc(value(v,'minus1',ch))] for v,ch in [(0,'G1'),(0,'G2'),(0,'G3'),(0,'G4'),(0,'G5'),(1,'G4'),(4,'G4'),(8,'G4')]])+'''

五个实训系统还在同一批 96 个实测输入上执行两种基线的双向平移。以纯 PRO 的实测谱移位为例，+1 与 −1 nm 的平均 ΔCab 分别为 +2.80 和 −2.72 μg/cm²，ΔAnth 分别为 −0.041 和 +0.044 μg/cm²。两次扰动后都没有 Anth 预测落入归一化下界 10⁻⁶ 以内。该结果将参考状态的可行方向与编码器的实际行为区分开。5B 系列的 Anth 输出头不进入解码器，其位移仅作记录。闭环表同时列出 Cab、Car、Cw 的实测绝对误差增量、重构变化 RMS、残差变化 RMS、触边与裁剪。
''',
        [('G1 至 G6 的开环对照','open_summary.csv'),('开环逐叶结果','open_by_leaf.csv.gz'),('五系统双向闭环汇总','closed_summary.csv'),('双向闭环逐叶结果','closed_by_leaf.csv.gz')]))
    au=read(3,'auc_summary.csv').query("domain=='all'");co=read(3,'paired_auc_contrasts.csv')
    pc20=one(au,model=fg.FIVE,metric='PCA20_residual_RMSE').AUC
    normal=au[au.metric=='normal'].AUC
    p3=f'在同一批 640 条源训练、503 条源验证和 896 条外部光谱上，五系统法向形状的条件化 AUC 为 {normal.min():.4f}–{normal.max():.4f}。普通 20 主成分光谱重构距离已达到 {pc20:.4f}。五系统的法向分数相对随机六维投影互补空间的配对 AUC 差均为正，按来源重抽样的 95% 区间均高于零。相对 PCA 重构距离的五个区间均包含零。结果支持物理几何对残差信号归属的解释，同时限制了对通用来源检测性能的主张。'
    order=[fg.FIVE,fg.PRO,'Sun_Tran','Sun_Plate','Sun_Both']
    parts.append(record(3,T[3],p3,'''
PCA 以 640 条源训练光谱拟合，固定 20 个主成分，记录投影坐标的马氏距离与投影外重构 RMSE 两种口径。独立的标准化距离使用训练波长均值与标准差。条件化残差分数沿用源训练上冻结的 ECDF、Gaussian copula、低方差模态和岭回归。随机对照在相同的波长标准化空间产生 20 个固定的六维正交基，每次剔除该投影后，在源训练上重新拟合互补空间的同口径形状分数。随机对照报告 20 次 AUC 的均值。

'''+tab(['系统','闭环 RMSE','原始残差','切向','法向','随机互补空间'],[[short[m]]+[fmt(one(au,model=m,metric=k).AUC) for k in ['RMSE','residual','tangent','normal','random_complement']] for m in order])+'''

PCA 坐标马氏距离为 0.8712，逐波长标准化光谱距离为 0.7490。汇总 AUC 先在种子内计算再等权平均，95% 区间使用 4,000 次源验证域与外部域的独立整域重抽，各系统共享抽样索引。逐域 AUC 的阴性对照均为相同的 503 条源验证光谱。PRO 的物理通道来自 Exp36C 的 shared6 冻结记录，单谱重构 RMSE 和预测由相同权重 CPU 重算。四个其他系统逐条与各自 CPU 归档对齐。''',
        [('汇总区间与七个外域逐域 AUC','auc_summary.csv'),('同域重采样配对差值','paired_auc_contrasts.csv'),('20 次随机投影逐种子逐域结果','random_draw_auc.csv.gz'),('逐样本冻结分数','clean_scores.csv.gz'),('随机投影快速实现的独立校验','random_reference_check.json')]))
    leave=read(4,'leave_one_domain_out.csv');ars=read(4,'aurc_summary.csv')
    full=leave.query("trait=='Cw' and feature=='over_q95' and omitted=='none'")
    p4=f'以 503 条源验证光谱冻结 90% 和 95% 分位阈值。跨七个外部批次均有标签的主评性状只有 Cw。各系统的 95% 超阈比例与批次 Cw 绝对误差增量之间，Spearman ρ 从 {full.spearman.min():+.3f} 至 {full.spearman.max():+.3f}，方向随系统改变。按域和性状分别计算风险–覆盖率后，给重构 RMSE 加入法向分数带来的平均相对 AURC 改变量约为 −0.0083 至 +0.0079。这些结果可用于提示批次偏离，尚不足以稳定预测批次性能下降或拒绝单叶反演结果。'
    r4=[]
    for m in order:
        rg=leave[(leave.model==m)&(leave.trait=='Cw')&(leave.feature=='over_q95')&(leave.omitted!='none')].spearman
        a1=one(ars,model=m,role='external_test',metric='RMSE_plus_normal')
        r4.append([short[m],fmt(one(full,model=m).spearman,3),f'[{rg.min():.3f}, {rg.max():.3f}]',f'{int(a1.lower_AURC)} / {int(a1.n_units)}',f'{a1.mean_delta_relative_AURC:+.4f}'])
    parts.append(record(4,T[4],p4,'''
外域各批次的超阈率和中位数取全部审计光谱，误差增量只取该批次具备相应标签的样本。增量是外域 MAE 减去同模型、同种子、同一性状的源验证域等权 MAE。另列源样本池加权的敏感性结果。Cw 的七批次间相关系数描述的是批次排序，只有七个点。Cab 和 Car 在外域各只有 QGRAD 一批有标签，两者的跨批次相关不定义。七个外部批次均为回顾性评价。

'''+tab(['系统','Cw 超 95% 阈值的 ρ','剔除一批后的 ρ 范围','组合 AURC 改善单元','平均相对 AURC 差'],r4)+'''

在每个域与性状单元内按风险分数从低到高保留样本，以保留样本的平均绝对误差为风险，AURC 为保留 1 至 n 条各点的均值。完全相同的分数用并列组平均风险。组合分数等权平均 RMSE 和法向分数在源验证的百分位。相对 AURC 除以所在单元的全覆盖 MAE，差值为组合减 RMSE，负数表示改善。各单元以物理单位表达的原始差值也已保存。''',
        [('批次误差与超阈比例','batch_summary.csv'),('逐域剔除敏感性','leave_one_domain_out.csv'),('分域分性状 AURC 差值','aurc_by_domain_trait.csv'),('全部风险–覆盖率曲线','figures/'),('逐点风险与覆盖率','risk_coverage_points.csv.gz')]))
    quad=read(5,'quadrants.csv');ener=read(5,'equal_energy_summary.csv')
    x=quad.query("cohort=='5B_all896' and dataset=='all' and trait=='Cw' and harm_multiplier==1")
    xx=one(x,probe='shift_plus_1nm',detector='normal')
    rm=one(x,probe='shift_plus_1nm',detector='RMSE')
    if xx.n_harmed:
        missed=f'实际误差增加超过阈值的 {int(xx.n_harmed)} 条中，法向分数漏报 {int(xx.FN)} 条（{pc(xx.missed_fraction,1)}），重构 RMSE 漏报 {int(rm.FN)} 条（{pc(rm.missed_fraction,1)}）'
    else:missed='没有样本越过预设损害阈值，因此该组合的条件漏报率未定义'
    cab=quad.query("cohort=='5B_all896' and dataset=='all' and trait=='Cab' and harm_multiplier==1 and probe=='shift_plus_1nm'")
    cnorm=one(cab,detector='normal');crm=one(cab,detector='RMSE')
    p5=f'我们在源训练标签上逐性状规定误差增量阈值，在源验证单谱上冻结报警阈值。受损判定使用绝对误差增量，报警只使用扰动后单条光谱。纯 5B 的全外域 +1 nm 平移中，有 Cab 标签的 {int(cnorm.n)} 条光谱均来自 QGRAD，其中 {int(cnorm.n_harmed)} 条超过受损阈值。重构 RMSE 漏报 {int(crm.FN)} 条，法向分数漏报 {int(cnorm.FN)} 条，但法向分数也对 {int(cnorm.FP+cnorm.TN)} 条未达受损阈值的光谱中的 {int(cnorm.FP)} 条报警。相同扰动下，{int(xx.n)} 条有 Cw 标签的光谱中，{missed}。历史等能量实验中，三个递增剂量下平移相对增益的额外 MSE 比值为 38.27、30.07、20.33，相对偏移为 39.31、30.48、19.85。该历史比值不能当作此次单谱漏报率或真实仪器失误频率。'
    names={'scale_plus_2pct':'增益 +2%','offset_plus_0p005':'偏移 +0.005','shift_plus_1nm':'平移 +1 nm','Gaussian_sd_0p005':'高斯噪声 SD 0.005'}
    lines=[]
    for k,lab in names.items():
        n=one(x,probe=k,detector='normal')
        lines.append([lab,int(n.n),int(n.TP),int(n.FN),int(n.FP),int(n.TN),pc(n.missed_fraction,1),f'[{pc(n.wilson_low,1)}, {pc(n.wilson_high,1)}]' if n.n_harmed else '—'])
    parts.append(record(5,T[5],p5,'''
五系统的配对比较预先按七个外部批次各等距取 32 条，共 224 条光谱。纯 5B 另做全 896 条的扩展，不用两个不同样本量作系统间比较。四种扰动在相同样本上配对。增益、偏移和平移取正向，噪声由样本 ID 确定，所有模型共享同一实现。编码器保留原有 2,001 维输入，扰动改变前 2,000 个波段、裁剪至 [0,1] 并保留末波段。阈值是各性状 640 条源训练参考记录中有效标签四分位距的 10%。在 Cab、Car、Cw 上分别为 2.8000 μg/cm²、0.3649 μg/cm²、0.0005719 g/cm²。它们是操作性阈值，未按独立化验重复性或农艺决策标准验证。另报阈值减半和加倍的结果。

每种模型的五个种子分别用 503 条干净源验证谱冻结单谱报警分数的 95% 分位数。对同一样本取五种子误差增量的中位数，并独立取各自分数与阈值之比的中位数。两者分别判定受损与报警，每条有标签光谱只计一次。误差增量 Δe = |预测扰动后 − 标签| − |预测扰动前 − 标签|。预测漂移只用于分析和展示。一条光谱在评分时只需自身重构和局部几何。

**纯 5B 扩展组的 Cw 四象限使用法向分数报警**

'''+tab(['扰动','有标签','受损且报','受损未报','未损却报','两者均无','漏报率','95% Wilson 区间'],lines)+'''

Wilson 区间描述有损样本中的条件比例。表中另有整域 bootstrap 敏感性，以及逐域、逐种子计数。受损数为零的格子保留空值。按预定规则，从每个漏报组取误差增量最接近组中位数的样本作为案例。

**历史等能量实验单列**

'''+tab(['剂量','分母','平移额外 MSE','分母额外 MSE','绝对差值','比值与配对 95% 区间'],[[fmt(v.dose,2),'增益' if v.comparison=='scale' else '偏移',f'{v.shift_excess_MSE:.6g}',f'{v.denominator_excess_MSE:.6g}',f'{v.absolute_difference:.6g}',f'{v.ratio:.2f} [{v.ratio_low:.2f}, {v.ratio_high:.2f}]'] for v in ener.itertuples()])+'''

历史数据来自另一个五种子 Exp31A 模型实验。源验证登记 753 个样本，其中 750 个在有效单元至少有一个标签。每个剂量与种子共有 2,370 个有效样本与性状配对，涵盖 17 个域与性状组合，性状为 N、Cab、Car、Cw，其中部分 N 为推导值。每个叶片的正负扰动先等权平均，额外 MSE 带符号。各有效样本与性状配对等权，在五个固定来源内按样本配对重抽 4,000 次。''',
        [('全系统四象限与漏报率区间','quadrants.csv'),('逐样本预测漂移与误差增量','paired_drift_and_damage.csv.gz'),('按规则选出的漏报案例','representative_misses.csv'),('逐种子四象限','quadrants_by_seed.csv'),('具备原始样地信息的域内区间敏感性','within_batch_cluster_intervals.csv'),('历史等能量比值与区间','equal_energy_summary.csv'),('历史逐种子差值与区间','equal_energy_by_seed.csv')]))
    render(parts,meta)
def render(parts,meta):
    nav=[];overview=[];body=[]
    for e in parts:
        i=e['i'];folder=D[i]
        filelinks=' · '.join(link(t,f) for t,f in e['links'])
        text='# '+e['heading']+'\n\n'+e['text']+'\n\n## 实验口径与核查结果\n\n'+e['detail']+'\n\n## 复核入口\n\n'+filelinks+'\n\n'+link('运行脚本','run.py')+' · '+link('完成校验','validation.json')+'\n'
        (ROOT/folder/'README.md').write_text(text,encoding='utf-8')
        nav.append([f'问题 {Q[i]}',P[i],T[i],link('记录',folder+'/README.md')])
        overview.append('## '+e['heading']+'\n\n'+e['text']+'\n\n'+link('实验记录与结果表',folder+'/README.md'))
        body.append((e,folder))
    caution=('原始元数据显示，832 个完整 CABO 验证样本中有 56 个与训练集共享植株，48 个验证锚点中为 0 个。'
        '外部归档代码 japan 的 128 条审计光谱包含比利时 114 条和日本 14 条。七域宜称作七个回顾性外部数据批次。'
        '640 条源训练、503 条源验证和 896 条外部光谱之间未见按 6 位小数建立的重复光谱指纹。这项检查无法排除同站点或同研究来源。')
    head='# 答辩回应中的六项补充实验\n\n对应 2026 年 12 月 10 日逐条回应。六处明确标记的待补实验均已完成，原始 Word、模型权重和上游结果保持不变。\n\n'
    readme=head+tab(['回应位置','优先级编号','实验','明细'],nav)+'\n\n## 阅读顺序\n\n'+link('浏览全部证据和回填文字','补算总览.html')+' · '+link('六段可复制回应','六处待补实验_回填文字.md')+' · '+link('运行环境与输入校验','00_protocol/复现说明.md')+'\n\n## 数据边界\n\n'+caution+'\n\n文档的问题 3（P0-1）已有数字溯源。本次没有重训模型，没有新增独立外域或真实跨仪器同叶采样，未改写 V6 全稿。\n'
    (ROOT/'README.md').write_text(readme,encoding='utf-8')
    (ROOT/'六处待补实验_回填文字.md').write_text(head+'\n\n'.join(overview)+'\n\n## 问题 2 与问题 15 的元数据补记\n\n'+caution+'\n',encoding='utf-8')
    md=mistune.create_markdown(plugins=['table'])
    style='''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f6f7f8;color:#202d36;font:16px/1.8 "Microsoft YaHei",system-ui,sans-serif}main{max-width:1020px;margin:38px auto 70px;padding:46px 58px;background:#fff;border:1px solid #dce3e6;border-radius:8px}h1,h2,h3{line-height:1.4}h1{font-size:32px;letter-spacing:.02em;margin:8px 0 16px}h2{font-size:23px;margin:34px 0 12px}section{border-top:1px solid #dce3e6;margin:30px 0;padding-top:5px}.k{font-size:13px;letter-spacing:.09em;color:#436568}.nav{display:flex;gap:9px;flex-wrap:wrap;margin:18px 0}.nav a{padding:3px 12px;border:1px solid #cddcde;border-radius:3px;text-decoration:none}a{color:#006561;text-underline-offset:3px}details{padding:10px 0}summary{cursor:pointer;color:#006561;font-weight:bold}p{margin:10px 0}table{border-collapse:collapse;width:100%;margin:15px 0;font-size:14px}th,td{border:1px solid #dce3e6;padding:7px 10px;text-align:left}th{background:#eaf1f2}tr:nth-child(even) td{background:#f8fafb}.links{font-size:14px}footer{font-size:14px;color:#456}@media(max-width:720px){main{padding:22px 16px;margin:0}h1{font-size:25px}table{display:block;overflow:auto}}@media print{main{margin:0;padding:0;border:0}.nav{display:none}details>summary{display:none}details>*{display:block}section{break-inside:auto}table{font-size:10pt}}'''
    ss=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>答辩回应的六项补充实验</title><style>'+style+'</style><main><div class="k">研究记录　/　2026 年 12 月 10 日答辩材料</div><h1>答辩回应中的六项补充实验</h1><p>以下六段可直接用于对应问题的回填。展开每项可以查看实验设计、数值表和证据文件。原始 Word 保持不变。</p><div class="nav">'+''.join(f'<a href="#q{q}">问题 {q}</a>' for q in Q)+'</div><p><strong>先修正数据边界</strong>　'+caution+'</p>']
    for e,folder in body:
        i=e['i'];ss.append(f'<section id="q{Q[i]}"><div class="k">{P[i]}</div><h2>{e["heading"]}</h2><p>{html.escape(e["text"])}</p><details><summary>展开实验口径与结果表</summary>'+md(e['detail'])+'</details><div class="links">'+'　·　'.join(f'<a href="{folder}/{f}">{t}</a>' for t,f in e['links'])+'</div></section>')
    ss.append('<footer>项目归档　·　<a href="六处待补实验_回填文字.md">六段可复制回应</a>　·　<a href="00_protocol/复现说明.md">复现说明</a>　·　<a href="00_protocol/japan_country_auc.csv">按原始国家复核</a></footer></main></html>')
    (ROOT/'补算总览.html').write_text(''.join(ss),encoding='utf-8')
if __name__=='__main__':main()

