"""Locked single-spectrum alarms, four stressors, matched external cohorts. No external label access here."""
import sys,hashlib,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit_tools import *
DEST=Path(__file__).resolve().parent
def main(only):
    rt=runtime();cal,ev,reg=datasets();reg=reg.reset_index(drop=True)
    cr=pd.read_csv(A/'calibration_registry.csv')
    train,_,_,_=fg.sun.load_comparison_data()
    y=np.concatenate([train[d][1].numpy()[g.source_row_index.to_numpy()] for d,g in cr.groupby('dataset',sort=False)])
    cut={t:float(.1*np.diff(np.nanquantile(y[:,j]*SCALE[j],[.25,.75]))[0]) for t,j in PRIMARY.items()}
    assert all(v>0 for v in cut.values())
    cfg=dict(harm_cut_physical=cut,calibration_rows=len(y),harm_rule='0.10 times source-training IQR per trait; sensitivity x0.5 and x2',
        perturbations=['scale_plus_2pct','offset_plus_0p005','shift_plus_1nm','Gaussian_sd_0p005'],alarm_quantile=.95,
        alarm_rule='exceeds model/seed frozen clean source-validation threshold; test spectra and labels excluded',
        cohort='32 evenly spaced indices of the 128 per external domain; 5B also evaluates all 896',
        examples='nearest to quadrant median of delta absolute error, ties by dataset and sample ID',
        units={'Cab':'ug/cm2','Car':'ug/cm2','Cw':'g/cm2'},seed_aggregation='median of paired damage and separately of score / own threshold; unique samples counted')
    savej(cfg,DEST/'protocol.json')
    ext=reg[reg.role=='external_test'];shared=np.concatenate([g.index[np.linspace(0,len(g)-1,32,dtype=int)].to_numpy() for _,g in ext.groupby('dataset')])
    src=np.flatnonzero(reg.role=='source_validation'); assert len(set(shared))==224 and len(src)==503
    dest=DEST/'scores';dest.mkdir(exist_ok=True)
    for name in ([only] if only else list(MODELS)):
        for seed in SEEDS:
            tag=f'{name}_{seed}';p=dest/(tag+'.csv.gz');lock=dest/(tag+'.json')
            if lock.is_file() and p.is_file():
                old=json.loads(lock.read_text()); assert old['hash']==audit.sha256(p) and old['weights']==LOCK[name,seed]
                continue
            enc,dec=system(rt,name,seed); refpath=seedref(name,seed);ref=dict(np.load(refpath))
            z=locked_scores(name,seed,reg); val=rt.base(enc,dec,ev[src]);valrm=np.mean(val['residual'][:,:2000].astype(float)**2,axis=1)**.5
            arc=z.normal_conditional_index.to_numpy()[src]
            if name==fg.PRO:
                valnorm=normal_score(rt,dec,val,ref)
                drift=float(np.median(abs(valnorm-arc)))
            else:
                valnorm=arc
                check=np.linspace(0,len(src)-1,12,dtype=int)
                mini={k:v[check] for k,v in val.items()}
                trial=normal_score(rt,dec,mini,ref)
                drift=float(np.median(abs(trial-valnorm[check])))
                # Rounded archived ECDF float32 breaks a small number of exact ties.
                assert np.corrcoef(trial,valnorm[check])[0,1]>.995
            thresholds={k:float(np.quantile(v,.95)) for k,v in [('RMSE',valrm),('normal',valnorm)]}
            idx=ext.index.to_numpy() if name==fg.FIVE else np.sort(shared)
            x0=ev[idx];raw=x0[:,0,:2000].numpy().astype(float);g=reg.iloc[idx].copy()
            g['common224']=np.isin(idx,shared)
            clean=rt.base(enc,dec,x0)['state'].astype(float)
            noise=[]
            for row in g.itertuples():
                key=f'20261210|{row.dataset}|{row.sample_id}'.encode()
                rng=np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8],'little'))
                noise.append(rng.normal(0,.005,2000))
            noise=np.array(noise)
            rows=[]
            for mech,proposed in zip(cfg['perturbations'],[1.02*raw,raw+.005,shift(raw,1),raw+noise]):
                v=x0.clone();v[:,0,:2000]=torch.from_numpy(np.clip(proposed,0,1).astype('float32'))
                b=rt.base(enc,dec,v)
                rm=np.mean(b['residual'][:,:2000].astype(float)**2,axis=1)**.5
                normal=normal_score(rt,dec,b,ref)
                rows.append(g.assign(model=name,seed=seed,probe=mech,RMSE=rm,normal=normal,RMSE_q95=thresholds['RMSE'],
                    normal_q95=thresholds['normal'],clipped_bands=((proposed<0)|(proposed>1)).sum(axis=1),
                    **{'clean_'+t:clean[:,j] for t,j in PRIMARY.items()},**{'pred_'+t:b['state'][:,j] for t,j in PRIMARY.items()}))
            result=pd.concat(rows);assert np.isfinite(result.select_dtypes(include=np.number)).all().all()
            csv(result,p)
            savej(dict(weights=LOCK[name,seed],reference_hash=audit.sha256(refpath),hash=audit.sha256(p),rows=len(result),
                thresholds=thresholds,source_val_rows=len(src),median_archived_abs_score_delta=drift),lock)
            print('locked four single-spectrum probes',tag,len(g),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS);main(p.parse_args().model)

