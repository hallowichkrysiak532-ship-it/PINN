"""After all scores lock, join measured labels and count distinct spectra in each quadrant."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit_tools import *
DEST=Path(__file__).resolve().parent
def wilson(k,n):
    if not n:return (np.nan,np.nan)
    z=1.95996398454;p=k/n;d=1+z*z/n
    mid=(p+z*z/(2*n))/d;rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return mid-rad,mid+rad
def main():
    rows=[];locks=[];checks=[]
    for name in MODELS:
        for seed in SEEDS:
            tag=f'{name}_{seed}';f=DEST/'scores'/(tag+'.csv.gz')
            r=json.loads((DEST/'scores'/(tag+'.json')).read_text());assert audit.sha256(f)==r['hash'] and r['weights']==LOCK[name,seed]
            rows.append(pd.read_csv(f,dtype={'sample_id':str}));locks.append(r);checks.append(dict(model=name,seed=seed,sha256=r['hash']))
    savej(checks,DEST/'prelabel_score_hashes.json')
    raw=pd.concat(rows);assert not raw.duplicated(KEY+['model','seed','probe']).any()
    reg=pd.read_csv(A/'evaluation_registry.csv',dtype={'sample_id':str}).reset_index(drop=True)
    yy=readlabels(reg)
    reg=reg.assign(**{'truth_'+t:yy[:,i] for t,i in PRIMARY.items()})
    z=raw.merge(reg,on=KEY,validate='many_to_one')
    cut=json.loads((DEST/'protocol.json').read_text())['harm_cut_physical']
    parts=[]
    for t,i in PRIMARY.items():
        q=z[z['truth_'+t].notna()].copy();truth=q['truth_'+t]
        a=(q['clean_'+t]-truth).abs()*SCALE[i];b=(q['pred_'+t]-truth).abs()*SCALE[i]
        q=q.assign(trait=t,truth_physical=truth*SCALE[i],clean_abs_error=a,perturbed_abs_error=b,delta_e=b-a,
            drift=(q['pred_'+t]-q['clean_'+t]).abs()*SCALE[i],RMSE_margin=q.RMSE/q.RMSE_q95,normal_margin=q.normal/q.normal_q95)
        parts.append(q)
    d=pd.concat(parts); cols=['model','seed','dataset','source_row_index','sample_id','common224','probe','trait','truth_physical',
        'clean_abs_error','perturbed_abs_error','delta_e','drift','RMSE_margin','normal_margin']
    d=d[cols];assert (abs(d.delta_e)<=d.drift+1e-8).all()
    csv(d,DEST/'drift_damage_by_seed.csv.gz')
    keys=['model','dataset','source_row_index','sample_id','common224','probe','trait']
    num=['truth_physical','clean_abs_error','perturbed_abs_error','delta_e','drift','RMSE_margin','normal_margin']
    leaf=d.groupby(keys,as_index=False)[num].median()
    csv(leaf,DEST/'paired_drift_and_damage.csv.gz')
    counts=[];examples=[];distributions=[]
    def count(tab,th,score):
        harm=(tab.delta_e.to_numpy()>th);a=(tab[score+'_margin'].to_numpy()>1)
        return int(np.sum(harm&a)),int(np.sum(harm&~a)),int(np.sum(~harm&a)),int(np.sum(~harm&~a))
    for cohort,dat in [('matched224',leaf[leaf.common224]),('5B_all896',leaf[leaf.model==fg.FIVE])]:
        for (name,t,probe),gp in dat.groupby(['model','trait','probe']):
            for dom,g in [('all',gp),*list(gp.groupby('dataset'))]:
                distributions.append(dict(cohort=cohort,model=name,trait=t,probe=probe,dataset=dom,n=len(g),
                    median_drift=g.drift.median(),p95_drift=g.drift.quantile(.95),median_delta_e=g.delta_e.median(),
                    p05_delta_e=g.delta_e.quantile(.05),p95_delta_e=g.delta_e.quantile(.95)))
                for scale in [.5,1.,2.]:
                    threshold=cut[t]*scale
                    for det in ['RMSE','normal']:
                        tp,fn,fp,tn=count(g,threshold,det);den=tp+fn;lo,hi=wilson(fn,den)
                        dlo=dhi=np.nan; valid_boot=0
                        if dom=='all' and g.dataset.nunique()>=3 and den:
                            units=[count(gg,threshold,det)[:2] for _,gg in g.groupby('dataset')]
                            m=len(units);w=np.random.default_rng(20261210).multinomial(m,np.full(m,1/m),size=4000)
                            vals=w@np.array(units);ok=vals.sum(axis=1)>0;valid_boot=int(ok.sum())
                            if valid_boot:dlo,dhi=np.quantile(vals[ok,1]/vals[ok].sum(axis=1),[.025,.975])
                        counts.append(dict(cohort=cohort,model=name,trait=t,probe=probe,dataset=dom,harm_multiplier=scale,
                            threshold=threshold,detector=det,n=len(g),TP=tp,FN=fn,FP=fp,TN=tn,n_harmed=den,
                            missed_fraction=fn/den if den else np.nan,wilson_low=lo,wilson_high=hi,
                            domain_boot_low=dlo,domain_boot_high=dhi,valid_domain_boot=valid_boot))
                        if dom=='all' and scale==1 and fn:
                            cases=g[(g.delta_e>threshold)&(g[det+'_margin']<=1)].copy()
                            cases['dist_to_median']=(cases.delta_e-cases.delta_e.median()).abs()
                            row=cases.sort_values(['dist_to_median','dataset','sample_id']).iloc[0]
                            examples.append(dict(cohort=cohort,model=name,trait=t,probe=probe,detector=det,threshold=threshold,
                                n_false_negatives=fn,dataset=row.dataset,sample_id=row.sample_id,source_row_index=row.source_row_index,
                                delta_e=row.delta_e,drift=row.drift,median_score_over_threshold=row[det+'_margin']))
    cc=pd.DataFrame(counts);assert ((cc.TP+cc.FN+cc.FP+cc.TN)==cc.n).all()
    csv(cc,DEST/'quadrants.csv');csv(pd.DataFrame(examples),DEST/'representative_misses.csv')
    csv(pd.DataFrame(distributions),DEST/'drift_damage_quantiles.csv')
    seedrows=[]
    for cohort,dat in [('matched224',d[d.common224]),('5B_all896',d[d.model==fg.FIVE])]:
        for (model,seed,t,probe),g in dat.groupby(['model','seed','trait','probe']):
            for det in ['RMSE','normal']:
                tp,fn,fp,tn=count(g,cut[t],det);seedrows.append(dict(cohort=cohort,model=model,seed=seed,trait=t,probe=probe,
                    detector=det,n=len(g),TP=tp,FN=fn,FP=fp,TN=tn,missing_rate=fn/(fn+tp) if fn+tp else np.nan))
    csv(pd.DataFrame(seedrows),DEST/'quadrants_by_seed.csv')
    savej(dict(models=5,seeds=5,locked_files=len(locks),unlabelled_score_rows=len(raw),
        labelled_seed_trait_rows=len(d),leaf_trait_probe_rows=len(leaf),
        unique_per_model=raw.groupby('model').apply(lambda g:len(g[['dataset','sample_id']].drop_duplicates())).to_dict(),
        counts_sum_to_n=True,zero_harm_rate='undefined when n_harmed=0'),DEST/'validation.json')
if __name__=='__main__':main()

