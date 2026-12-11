"""Shared access to locked study inputs. No upstream result writers are invoked."""
from pathlib import Path
import sys, os, json
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
OLD = PROJECT / 'experiment_supplement_decoder_comparison' / 'analysis_five_decoders'
sys.path.insert(0, str(OLD))
sys.path.insert(0, str(PROJECT))
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
os.environ.setdefault('MPLBACKEND','Agg')
import numpy as np, pandas as pd, torch
import fixed_geometry as fg
from closed_loop import load_system
from sun_5b_real_residuals import audit, datasets
from retrain_peng_5b_aligned_encoder import X_MIN, X_MAX
torch.set_num_threads(int(os.environ.get('DEFENCE_TORCH_THREADS','2')))
MODELS,SEEDS = fg.MODELS,fg.SEEDS
MODELDIR=OLD/'results'
PREV=MODELDIR/'sun_vs_5b'
A=audit.OUTPUT
LOCK={(r['model'],r['seed']):r['file_sha256'] for r in json.loads((MODELDIR/'loop_manifest.json').read_text(encoding='utf-8'))['checkpoints']}
PRIMARY={'Cab':1,'Car':2,'Cw':5}
SCALE=X_MAX-X_MIN

def runtime(step=.01):
    return fg.control.exp35.FrozenRuntime(torch.device('cpu'),fg.control.exp35.Config(
        use_amp=False,encoder_batch_size=64,decoder_batch_size=32,jacobian_step=step,svd_relative_cutoff=1e-4))

def system(rt,name,seed):
    enc,dec,info=load_system(rt,name,int(seed))
    if info['file_sha256']!=LOCK[name,int(seed)]: raise ValueError(f'Checkpoint hash mismatch {name} {seed}')
    return enc,dec

def csv(frame,path):
    frame.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.12g',
                 compression={'method':'gzip','mtime':0} if str(path).endswith('.gz') else None)

def savej(data,path):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str),encoding='utf-8')

def phys_base(rt,dec,states):
    return rt.decode(dec,states)[:,:2000].astype(np.float64)

def shift(x,direction):
    return np.concatenate((x[:,:1],x[:,:-1]),axis=1) if direction==1 else np.concatenate((x[:,1:],x[:,-1:]),axis=1)

def block_ci(values,groups,B=4000,seed=20261210):
    values=np.atleast_2d(values)
    group,ix=np.unique(groups,return_inverse=True)
    counts=np.bincount(ix)
    sums=np.stack([np.bincount(ix,weights=y) for y in values.T],axis=1)
    weights=np.random.default_rng(seed).multinomial(len(group),np.full(len(group),1/len(group)),size=B)
    draws=(weights@sums)/(weights@counts)[:,None]
    return np.quantile(draws,[.025,.975],axis=0)

def readlabels(reg):
    from source_encoder_scorecard_error_linkage import load_target_labels
    ext=load_target_labels()
    _,val,_,_=fg.sun.load_comparison_data()
    res=np.full((len(reg),8),np.nan)
    for (role,d),g in reg.groupby(['role','dataset']):
        if role=='source_validation':
            y=val[d][1].numpy()[g.source_row_index.to_numpy()]
        else:
            values,ids=ext[d]; key=pd.Index(np.asarray(ids).astype(str))
            loc=key.get_indexer(g.sample_id.astype(str))
            assert key.is_unique and (loc>=0).all()
            y=values.numpy()[loc]
        res[g.index]=y
    return res

def seedref(name,seed):
    if name==fg.PRO:
        path=A/'seed_cache'/f'PengPRO_{seed}'; meta=json.loads((path/'complete.json').read_text())
        ref=path/'reference_shared6.npz'; assert audit.sha256(ref)==meta['reference_hashes'][ref.name]
        assert meta['checkpoint']['checkpoint_sha256']==LOCK[name,seed]
    else:
        path=PREV/'seeds'/name/f'seed_{seed}'; meta=json.loads((path/'complete.json').read_text())
        ref=path/'reference.npz'; assert audit.sha256(ref)==meta['reference_sha256']
        assert meta['checkpoint_sha256']==LOCK[name,seed]
    return ref

def cabometa():
    p=PROJECT/'pinn_data_submission/CABO2DATA/ref_spec.csv'
    return pd.read_csv(p,usecols=['sample_id','plant.id','project','site'],dtype=str).rename(columns={'plant.id':'plant_id'})

