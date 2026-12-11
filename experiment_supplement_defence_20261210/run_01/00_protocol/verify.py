"""Verify final dimensions and links, and write the reproducibility records."""
import sys,platform,re,datetime
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import importlib.metadata as im
from html.parser import HTMLParser
from PIL import Image
DEST=Path(__file__).resolve().parent
FOLDERS=['P0-2_same_leaf','P0-3_refit','P0-4_boundary','P1-1_missed_alarms','P1-2_source_AUC','P1-3_batch_risk']
def main():
    doc=PROJECT/'writing/论文框架梳理/2026_12_10defence/针对20261209评估建议的逐条核查与回应_20261210.docx'
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    with ZipFile(doc) as z:root=ET.fromstring(z.read('word/document.xml'))
    gaps=[];n=None
    for p in root.findall('w:body/w:p',ns):
        line=''.join(t.text or '' for t in p.findall('.//w:t',ns))
        m=re.match(r'^问题\s+(\d+)',line)
        if m:n=int(m.group(1))
        if '[待补实验占位]' in line:gaps.append(dict(question=n,original_placeholder=line))
    assert [s['question'] for s in gaps]==[5,6,8,12,13,14]
    csv(pd.DataFrame(gaps),DEST/'original_placeholders.csv')
    checkpoints=[]
    for (m,s),digest in LOCK.items():
        if m in fg.PHYSICAL:
            path=(fg.control.exp35.PENG_ROOT if m==fg.PRO else fg.control.exp35.FIVEB_ROOT)/f'seed_{s}'/'best.pt'
        else:path=fg.sun.RUNS/m/f'seed_{s}'/'best.pt'
        assert audit.sha256(path)==digest
        checkpoints.append(dict(model=m,seed=s,relative_path=path.relative_to(PROJECT).as_posix(),sha256=digest))
    csv(pd.DataFrame(checkpoints),DEST/'checkpoint_hashes.csv')
    inputs=[doc,PROJECT/'writing/论文框架梳理/行文思路与manuscriptV5对照评估及修订建议_2026-12-09.md',
        MODELDIR/'loop_manifest.json',MODELDIR/'fixed_manifest.json',A/'manifest.json',A/'calibration_registry.csv',A/'evaluation_registry.csv',
        fg.control.OUTPUT/'common_anchor_registry.csv',fg.control.OUTPUT/'common_anchor_payload.npz',PROJECT/'pinn_data_submission/CABO2DATA/ref_spec.csv',
        PROJECT/'pinn_data_submission/CoefMat.csv',PROJECT/'output_source_signed_residual_distribution/residual_distribution_risk_stress_v1/source_paired_risk_features.csv.gz',
        PROJECT/'output_source_signed_residual_distribution/residual_distribution_risk_stress_v1/source_unit_evaluation.csv']
    inputs += list((PROJECT/'prospectpro_datasets/paper_corrected').glob('*_traits.csv'))+list((PROJECT/'prospectpro_datasets/paper_corrected').glob('*_spectra.csv'))
    inputs += [PREV/'forward_correction_by_leaf.csv.gz',PREV/'plate_cabo_train_validation.csv',PREV/'auc_comparison.csv',MODELDIR/'pro_boundary.csv',MODELDIR/'loop_summary.csv']
    inputs += [OLD/q for q in ('fixed_geometry.py','closed_loop.py','sun_5b_forward.py','sun_5b_real_residuals.py','pro_boundary.py','check_plate_cabo_splits.py')]
    inputs += [PROJECT/q for q in ('exp35a_cross_decoder_five_seed.py','exp36b_cross_decoder_geometry_control.py','exp36c_shared_geometry_real_residual_audit.py','retrain_peng_5b_aligned_encoder.py','retrain_peng_pro_adapted_encoder.py','source_residual_distribution_risk_stress.py','source_encoder_scorecard_error_linkage.py')]
    inputs += [seedref(m,s) for m,s in LOCK]
    for m,s in LOCK:
        inputs.append(A/'seed_cache'/f'PengPRO_{s}'/'audit_rows.csv.gz' if m==fg.PRO else PREV/'seeds'/m/f'seed_{s}'/'audit.csv.gz')
    raw=PROJECT.parents[1]/'datasets'/'数据集testing'
    inputs += [raw/'japan/coastal-grassland-belgium-and-japan-itv-spectra-and-traits.csv',raw/'UW/uwgreenhousesoyancillary-2.csv',raw/'QGRAD/leaf_traits.csv']
    csv(pd.DataFrame([dict(path=os.path.relpath(p,PROJECT),bytes=p.stat().st_size,sha256=audit.sha256(p)) for p in inputs]),DEST/'input_hashes.csv')
    info=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),torch=str(torch.__version__),
        architecture='CPU, FP32 original checkpoint inference; FP64 analysis; P0-3 bounded solver separately documented',
        packages={p:im.version(p) for p in ['numpy','pandas','scipy','scikit-learn','matplotlib','torch','torchrtm','mistune']},
        checked_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        source_split_registry_sha256=fg.sun.EXPECTED_SPLIT_SHA256)
    savej(info,DEST/'environment.json')
    z=lambda folder:json.loads((ROOT/folder/'validation.json').read_text())
    assert z(FOLDERS[0])['identity_max_abs']<1e-14 and z(FOLDERS[1])['success']==480
    assert z(FOLDERS[2])['open_rows']==18432 and z(FOLDERS[2])['closed_rows']==9600
    assert z(FOLDERS[3])['unlabelled_score_rows']==35840
    assert z(FOLDERS[4])['random_draws']==20 and z(FOLDERS[5])['domains_with_labels']=={'Cab':1,'Car':1,'Cw':7}
    count=lambda k,lenexp: (len(pd.read_csv(k))==lenexp)
    assert count(ROOT/FOLDERS[0]/'unscaled_leaf_energies.csv.gz',832*25*4)
    assert count(ROOT/FOLDERS[0]/'all_model_pairs.csv',2*4*10*4)
    assert count(ROOT/FOLDERS[4]/'random_draw_auc.csv.gz',25*20*8)
    assert count(ROOT/FOLDERS[5]/'aurc_by_domain_trait.csv',5*(14+9)*3)
    res=pd.read_csv(ROOT/FOLDERS[4]/'auc_summary.csv'); pro=res.query("metric=='normal' and model=='PROSPECT-PRO' and domain=='all'").iloc[0].AUC
    ref=pd.read_csv(A/'component_role_shift_auc_summary.csv').query("model_family=='PengPRO' and geometry=='shared6' and metric=='normal_conditional_index'").iloc[0]['mean']
    assert abs(pro-ref)<1e-5
    p1=pd.read_csv(ROOT/FOLDERS[3]/'quadrants.csv');assert np.array_equal(p1.n,p1.TP+p1.FP+p1.TN+p1.FN)
    assert np.array_equal(p1.n_harmed,p1.TP+p1.FN);assert p1[p1.n_harmed==0].missed_fraction.isna().all()
    assert not pd.read_csv(ROOT/FOLDERS[3]/'representative_misses.csv').empty
    cc=pd.read_csv(ROOT/FOLDERS[3]/'within_batch_cluster_intervals.csv');assert set(cc.dataset)=={'japan','QGRAD'}
    e=pd.read_csv(ROOT/FOLDERS[3]/'equal_energy_summary.csv');assert len(e)==6 and e.denominator_CI_excludes_0.all()
    for f in ROOT.rglob('*.py'):compile(f.read_text(encoding='utf-8'),str(f),'exec')
    figs=list((ROOT/FOLDERS[5]/'figures').glob('*.png'));assert len(figs)==10
    for f in figs:
        with Image.open(f) as im0:assert im0.width>1000 and im0.height>700;im0.verify()
    note='''# 六项补充实验的复现说明

本目录对应 2026 年 12 月 10 日答辩材料，核验完成时间按北京时间记在 environment.json。上游项目仍是运行所需的输入。本包保留可复核数据、代码和冻结输入的哈希，未复制模型权重或重训网络。

## 运行与检查

从本次 run_01 目录执行 PowerShell 脚本 `./run_all.ps1`。默认使用本机 remote_sensing 环境，也可用 `-Python` 指定兼容的解释器。每个实验目录的 run.py 可单独执行；P1-3 先读取 P1-2 冻结的逐样本分数，P1-1 的 postlabel.py 在全部 25 份单谱评分锁定后读取化验标签。单谱推理支持按模型分开运行，已完成的评分文件用 SHA-256 校验后复用。要重新生成所有评分，可使用同样目录结构的新副本并仅复制脚本，保留本次记录不变。

检查点使用原来的 11、22、33、44、55 五个种子。逐样本差值都匹配同一样本与训练种子。源训练拟合的参考和阈值未根据外域结果调整。所有外域均属回顾性数据。P0-2 的区间对叶片及上级采样单位做配对重抽，P1-2 的区间对整域重抽，P1-1 的单谱比例和旧 Exp31A 的等能量倍数使用各自独立的分母。

## 样本和参考状态

- P0-2 使用 832 个七项标签完整的 CABO 验证样本，48 个验证锚点嵌套于其中。CABO 的 N 为推导量，Anth、Brown 的参考零值不是实测证明。按植株、样地复核和去除训练共享植株的分析均单列。
- P0-3 和 P0-4 使用 48 个训练与 48 个验证的固定 CABO 锚点。5 种子共 480 次评估只对应 96 个样本。P0-3 的有界拟合目标是混合解码器模拟输出，P0-4 的 G6 是内部正值状态的模拟。
- P1-2 和 P1-3 使用 640 条源训练、503 条源验证、896 条外域审计谱。P1-1 的主对照是每批 32 条的固定 224 条外部光谱；纯 5B 另有全部 896 条的扩展。风险统计只纳入有效性状标签，报警分数本身不需要标签。
- CABO 原始 ref_spec 表可按 sample_id 回连 plant.id、project、site。UW 的源域数据可回连 TREAT、STAGE、REP、PLANT，PLANT 编号需结合试验条件解释。归档代码 japan 已回连原始国家与 plot code。QGRAD 字段字典说明叶样 code 与样地有关，按年份、月份和去掉末尾样本序号的 code 前缀聚类仅作敏感性检查。BNL 的 pot_size 是盆大小，不能替作植株编号。其余批次没有在本包中建立统一的植株级独立性证明。
- P1-1 的受损阈值为源训练标签四分位距的 10%。同时报告 5% 和 20% 两个替代水平。物理单位明确，但农艺损失阈值和同叶跨仪器重复性未经本次验证。模型的残差得分只是单谱异常信息。
- 未开展文档中暂缓的 P2 梯度干预重训、独立新来源和真实跨仪器同叶配对。

## 核验文件

[原 Word 六处占位原文](original_placeholders.csv) · [25 个检查点与哈希](checkpoint_hashes.csv) · [关键输入路径与哈希](input_hashes.csv) · [软件版本](environment.json) · [元数据核查](metadata_checks.json) · [按真实国家复算 AUC](japan_country_auc.csv) · [按真实国家复算批次误差](japan_country_batch.csv) · [输出文件哈希](files_manifest_sha256.csv) · [总体验证结果](verification.json)
'''
    (DEST/'复现说明.md').write_text(note.replace('；','。'),encoding='utf-8')
    checks=dict(status='passed',question_numbers=[g['question'] for g in gaps],checkpoint_hashes_verified=len(checkpoints),
        archived_PRO_normal_auc_difference=float(pro-ref),risk_coverage_figures=len(figs),original_docx_sha256=audit.sha256(doc),
        physical_geometry_random_check=json.loads((ROOT/FOLDERS[4]/'random_reference_check.json').read_text()),
        analysis_complete={k:z(k) for k in FOLDERS},study_metadata=json.loads((DEST/'metadata_checks.json').read_text()))
    savej(checks,DEST/'verification.json')
    class Links(HTMLParser):
        def __init__(self):super().__init__();self.items=[]
        def handle_starttag(self,t,attrs):
            if t=='a': self.items.extend(v for k,v in attrs if k=='href')
    parser=Links();parser.feed((ROOT/'补算总览.html').read_text(encoding='utf-8'))
    for item in parser.items:
        if not item.startswith('#'):assert (ROOT/item).exists(),item
    for f in [ROOT/'README.md',ROOT/'六处待补实验_回填文字.md',*[ROOT/k/'README.md' for k in FOLDERS]]:
        for v in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf-8')):assert (f.parent/v).exists(),(f,v)
    inventory=[]
    for f in sorted(ROOT.rglob('*')):
        if f.is_file() and f.suffix not in {'.log','.pyc'} and f.name!='files_manifest_sha256.csv':
            inventory.append(dict(file=f.relative_to(ROOT).as_posix(),bytes=f.stat().st_size,sha256=audit.sha256(f)))
    csv(pd.DataFrame(inventory),DEST/'files_manifest_sha256.csv')
    print('PASS',len(checkpoints),'frozen checkpoints,',len(figs),'risk-coverage figures,',len(inventory),'verified files',flush=True)
if __name__=='__main__':main()

