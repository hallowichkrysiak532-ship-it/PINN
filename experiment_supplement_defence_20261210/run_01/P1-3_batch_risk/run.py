"""Frozen batch alerts versus measured error and within-domain selective risk."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
DEST=Path(__file__).resolve().parent
def rho(a,b):
    return spearmanr(a,b).statistic if len(a)>2 and np.unique(a).size>1 and np.unique(b).size>1 else np.nan
def ecdf(a,x):
    s=np.sort(a);return (np.searchsorted(s,x,'left')+np.searchsorted(s,x,'right')+1)/(2*(len(s)+1))
def risk_curve(score,err):
    # Equal scores are exchangeable. Inside an exact tie, use its mean error.
    order=np.argsort(score,kind='stable');s=score[order];e=err[order].copy()
    _,starts,counts=np.unique(s,return_index=True,return_counts=True)
    if counts.max()>1:e=np.repeat(np.add.reduceat(e,starts)/counts,counts)
    k=np.arange(1,len(err)+1);return k/len(err),np.cumsum(e)/k
def main():
    p=ROOT/'P1-2_source_AUC'/'clean_scores.csv.gz'; scores=pd.read_csv(p,dtype={'sample_id':str})
    assert len(scores)==25*1399
    key=['role','dataset','source_row_index','sample_id']
    reg=pd.read_csv(A/'evaluation_registry.csv',dtype={'sample_id':str}).reset_index(drop=True)
    yy=readlabels(reg);reg=reg.assign(**{'truth_'+t:yy[:,i] for t,i in PRIMARY.items()})
    z=scores.merge(reg,on=key,validate='many_to_one')
    batch=[];curves=[];unit=[];thr=[];errors=[]
    for (model,seed),p in z.groupby(['model','seed'],sort=False):
        src=p[p.role=='source_validation'];ext=p[p.role=='external_test']
        q90,q95=np.quantile(src.normal,[.90,.95])
        thr.append(dict(model=model,seed=seed,n_source=len(src),q90=q90,q95=q95))
        p=p.copy();p['RMSE_plus_normal']=.5*(ecdf(src.RMSE,p.RMSE)+ecdf(src.normal,p.normal))
        for t,j in PRIMARY.items():
            keyerr='err_'+t
            p[keyerr]=(p['pred_'+t]-p['truth_'+t]).abs()*SCALE[j]
            colon=p[p.role.eq('source_validation')].groupby('dataset')[keyerr].mean()
            source_mean=colon.mean();pooled=p[p.role.eq('source_validation')][keyerr].mean()
            for dom,g in p[p.role.eq('external_test')].groupby('dataset'):
                mae=g[keyerr].mean()
                batch.append(dict(model=model,seed=seed,dataset=dom,trait=t,n_spectra=len(g),n_labelled=int(g[keyerr].count()),
                    score_median=g.normal.median(),over_q90=(g.normal>q90).mean(),over_q95=(g.normal>q95).mean(),
                    source_domain_equal_MAE=source_mean,source_pooled_MAE=pooled,external_MAE=mae,
                    delta_MAE=mae-source_mean,delta_vs_pooled=mae-pooled))
            for (role,d),g in p.groupby(['role','dataset']):
                gg=g.loc[g[keyerr].notna()];n=len(gg)
                if n<10:continue
                err=gg[keyerr].to_numpy();avg=err.mean()
                for metric in ('RMSE','normal','RMSE_plus_normal'):
                    score=gg[metric].to_numpy();cover,risk=risk_curve(score,err)
                    np.testing.assert_allclose(risk[-1],avg,atol=1e-10)
                    unit.append(dict(model=model,seed=seed,role=role,dataset=d,trait=t,n=n,metric=metric,
                        rho=rho(score,err),AURC=risk.mean(),relative_AURC=risk.mean()/avg,full_MAE=avg))
                    curves.append(pd.DataFrame(dict(model=model,seed=seed,role=role,dataset=d,trait=t,
                        metric=metric,kept=np.arange(1,n+1),n=n,coverage=cover,risk=risk,relative_risk=risk/avg)))
        errors.append(p[key+['model','seed','normal','RMSE','RMSE_plus_normal']+['err_'+t for t in PRIMARY]])
    csv(pd.DataFrame(thr),DEST/'frozen_thresholds.csv');csv(pd.concat(errors),DEST/'within_leaf_errors.csv.gz')
    b=pd.DataFrame(batch);csv(b,DEST/'batch_by_seed.csv')
    bg=b.groupby(['model','dataset','trait'],as_index=False).mean(numeric_only=True).drop(columns='seed')
    csv(bg,DEST/'batch_summary.csv')
    checks=[]
    for (name,t),g in bg.groupby(['model','trait']):
        g=g.dropna(subset=['delta_MAE'])
        for score in ('score_median','over_q90','over_q95'):
            for omit in ['none',*g.dataset.tolist()]:
                k=g if omit=='none' else g[g.dataset!=omit]
                checks.append(dict(model=name,trait=t,feature=score,omitted=omit,n_domains=len(k),
                    spearman=rho(k[score],k.delta_MAE),reason='fewer_than_3_labelled_domains' if len(k)<3 else ''))
    csv(pd.DataFrame(checks),DEST/'leave_one_domain_out.csv')
    cv=pd.concat(curves);csv(cv,DEST/'risk_coverage_points.csv.gz')
    un=pd.DataFrame(unit)
    bas=un[un.metric=='RMSE'].rename(columns={'AURC':'base_AURC','relative_AURC':'base_relative_AURC'})
    key=['model','seed','role','dataset','trait']
    un=un.merge(bas[key+['base_AURC','base_relative_AURC']],on=key,validate='many_to_one')
    un['delta_AURC_vs_RMSE']=un.AURC-un.base_AURC;un['delta_relative_AURC']=un.relative_AURC-un.base_relative_AURC
    csv(un,DEST/'aurc_by_seed.csv')
    u=un.groupby(['model','role','dataset','trait','metric'],as_index=False)[['n','rho','full_MAE','AURC','delta_AURC_vs_RMSE','relative_AURC','delta_relative_AURC']].mean()
    csv(u,DEST/'aurc_by_domain_trait.csv')
    counts=u.groupby(['model','role','metric']).agg(n_units=('trait','size'),lower_AURC=('delta_AURC_vs_RMSE',lambda y:int((y<0).sum())),
        mean_relative_AURC_gain=('delta_relative_AURC','mean')).reset_index()
    csv(counts.rename(columns={'mean_relative_AURC_gain':'mean_delta_relative_AURC'}),DEST/'aurc_summary.csv')
    colors={'RMSE':'#526478','normal':'#007c80','RMSE_plus_normal':'#b45d13'}
    mean=cv.groupby(['model','role','dataset','trait','metric','coverage'],as_index=False).relative_risk.mean()
    plots=DEST/'figures';plots.mkdir(exist_ok=True)
    for (name,role),g in mean.groupby(['model','role']):
        panels=list(g.groupby(['dataset','trait']));nr=int(np.ceil(len(panels)/3))
        fig,axes=plt.subplots(nr,3,figsize=(10.8,2.1*nr+1.45),sharex=True,squeeze=False)
        for ax,((dom,t),part) in zip(axes.flat,panels):
            for met,s in part.groupby('metric'):
                ax.plot(s.coverage,s.relative_risk,color=colors[met],lw=1.5,label=met.replace('_',' '))
            ax.axhline(1,ls=':',lw=.8,c='#7a7a7a');ax.set_title(dom.replace('NGEE_','NGEE ')+' / '+t,fontsize=10)
            ax.set_xlim(0,1);ax.grid(axis='y',alpha=.18)
        for ax in list(axes.flat)[len(panels):]:ax.set_visible(False)
        fig.suptitle(name+'  |  '+role.replace('_',' ')+'  |  lower retained error is better',fontsize=13,y=.99)
        fig.supxlabel('Fraction retained (ascending score)');fig.supylabel('Mean absolute error / full-coverage error')
        fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.5,.96),frameon=False)
        fig.tight_layout(rect=(.035,.035,1,.90));fig.savefig(plots/(name+'_'+role+'.png'),dpi=155);plt.close(fig)
    savej(dict(score_sha256=audit.sha256(ROOT/'P1-2_source_AUC'/'clean_scores.csv.gz'),thresholds=len(thr),batch_rows=len(b),
        domains_with_labels={t:int(bg[bg.trait.eq(t)&bg.delta_MAE.notna()].dataset.nunique()) for t in PRIMARY},
        aurc_rule='mean of prefix MAE at k=1..n; score ties averaged; negative delta favors candidate',
        combined_rule='equal average of RMSE and normal percentile ranks against clean source validation',
        reference='same-trait source validation MAE averaged equally over available domains; pooled sensitivity also recorded'),DEST/'validation.json')
if __name__=='__main__':main()

