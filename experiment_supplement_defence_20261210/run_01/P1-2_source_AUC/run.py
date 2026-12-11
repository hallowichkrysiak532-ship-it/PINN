"""Source-trained geometric and ordinary baselines evaluated on the same 503/896 registry."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit_tools import *
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
DEST=Path(__file__).resolve().parent
def main():
    rt=runtime();cal,ev,reg=datasets()
    reg=reg.reset_index(drop=True); names=sorted(reg.loc[reg.role.eq('external_test'),'dataset'].unique())
    vals=sorted(reg.loc[reg.role.eq('source_validation'),'dataset'].unique())
    xcal=cal[:,0,:2000].numpy().astype(float); xe=ev[:,0,:2000].numpy().astype(float)
    # Prespecified rank and distance. Keep orthogonal PCA reconstruction distance separately.
    pca=PCA(n_components=20,svd_solver='full').fit(xcal)
    pc=pca.transform(xe); standard=(xe-xcal.mean(axis=0))/np.maximum(xcal.std(axis=0),1e-6)
    common={'PCA20_Mahalanobis':np.sqrt(np.sum(pc*pc/pca.explained_variance_,axis=1)),
        'PCA20_residual_RMSE':np.mean((xe-pca.inverse_transform(pc))**2,axis=1)**.5,
        'standardized_spectrum_RMS':np.mean(standard**2,axis=1)**.5}
    np.savez_compressed(DEST/'spectral_reference.npz',mean=pca.mean_,std=xcal.std(axis=0),components=pca.components_,variance=pca.explained_variance_)
    bases=np.stack([np.linalg.qr(np.random.default_rng(20261210+i).standard_normal((2000,6)),mode='reduced')[0] for i in range(20)])
    np.savez_compressed(DEST/'random_orthobases.npz',Q=bases)
    z0=-np.ones((len(reg),),int);src=reg.role.eq('source_validation').to_numpy()
    sample_good=reg.sample_id.astype(str)
    boot=np.random.default_rng(20260912); draws=[]
    for i in range(4000):
        e=np.bincount(boot.integers(7,size=7),minlength=7);v=np.bincount(boot.integers(5,size=5),minlength=5);draws.append(np.outer(e,v).ravel())
    draws=np.array(draws);sizes=np.outer([sum(reg.dataset==v) for v in names],[sum(reg.dataset==v) for v in vals])
    def pairs(scores):
        scores=np.asarray(scores);counts=np.empty((len(names),len(vals)))
        for j,v in enumerate(vals):
            neg=np.sort(scores[reg.dataset==v])
            for i,e in enumerate(names):
                pos=scores[reg.dataset==e]
                counts[i,j]=.5*(np.searchsorted(neg,pos,'left').sum()+np.searchsorted(neg,pos,'right').sum())
        return counts
    seedrows=[];randomrows=[];matrices={};clean=[]
    for seed in SEEDS:
        for name in MODELS:
            enc,dec=system(rt,name,seed); ref=seedref(name,seed)
            with np.load(ref) as r:scale=r['wavelength_scale'].astype(float)
            bc=rt.base(enc,dec,cal); be=rt.base(enc,dec,ev)
            z=locked_scores(name,seed,reg)
            rm=np.mean(be['residual'][:,:2000].astype(float)**2,axis=1)**.5
            vals0=dict(common,RMSE=rm)
            if name!=fg.PRO:np.testing.assert_allclose(rm,z.reflectance_rms,atol=2e-6,rtol=2e-4)
            for c in audit.COMPONENTS:vals0[c]=z[c+'_conditional_index'].to_numpy()
            vals0['full_conditioned']=z.conditional_distribution_index.to_numpy()
            for t,i in PRIMARY.items():
                if 'pred_'+t in z:np.testing.assert_allclose(be['state'][:,i],z['pred_'+t],atol=2e-5)
            clean.append(reg.assign(model=name,seed=seed,**vals0,**{'pred_'+t:be['state'][:,i] for t,i in PRIMARY.items()}))
            rc=random_controls(bc['residual'],be['residual'],scale,bases)
            cs=[]
            for d in range(20):
                m=pairs(rc[:,d]);cs.append(m)
                per=m.sum(axis=1)/sizes.sum(axis=1)
                for dom,auc in [('all',m.sum()/sizes.sum()),*zip(names,per)]:
                    randomrows.append(dict(model=name,seed=seed,draw=d,domain=dom,AUC=auc))
            for metric in [*vals0,'random_complement']:
                if metric=='random_complement':m=np.mean(cs,axis=0)
                else:
                    m=pairs(vals0[metric])
                    np.testing.assert_allclose(m.sum()/sizes.sum(),roc_auc_score(~src,vals0[metric]),atol=1e-12)
                matrices.setdefault((name,metric),[]).append(m)
                for dom,auc in [('all',m.sum()/sizes.sum()),*zip(names,m.sum(axis=1)/sizes.sum(axis=1))]:
                    seedrows.append(dict(model=name,seed=seed,metric=metric,domain=dom,AUC=auc))
        print('locked spectra, 20 draws and five systems',seed,flush=True)
    csv(pd.concat(clean),DEST/'clean_scores.csv.gz');csv(pd.DataFrame(randomrows),DEST/'random_draw_auc.csv.gz')
    csv(pd.DataFrame(seedrows),DEST/'auc_by_seed_domain.csv')
    out=[]; comp=[]
    for (name,metric),mats in matrices.items():
        m=np.mean(mats,axis=0); x=(draws@m.ravel())/(draws@sizes.ravel())
        normal=np.mean(matrices[name,'normal'],axis=0)
        di=(draws@(normal-m).ravel())/(draws@sizes.ravel())
        vals2=m.sum(axis=1)/sizes.sum(axis=1)
        for dom,v in [('all',m.sum()/sizes.sum()),*zip(names,vals2)]:
            out.append(dict(model=name,metric=metric,domain=dom,AUC=v,
                ci_low=np.quantile(x,.025) if dom=='all' else np.nan,ci_high=np.quantile(x,.975) if dom=='all' else np.nan))
        comp.append(dict(model=name,comparator=metric,normal_minus_comparator=(normal-m).sum()/sizes.sum(),
            ci_low=np.quantile(di,.025),ci_high=np.quantile(di,.975)))
    res=pd.DataFrame(out);csv(res,DEST/'auc_summary.csv');csv(pd.DataFrame(comp),DEST/'paired_auc_contrasts.csv')
    prior=pd.read_csv(PREV/'auc_comparison.csv').query("metric=='normal_conditional_index'").set_index('model')
    actual=res.query("metric=='normal' and domain=='all'").set_index('model')
    np.testing.assert_allclose(actual.reindex(prior.index).AUC,prior.auc,atol=1e-10)
    savej(dict(source_training=len(cal),source_validation=sum(src).item(),external=sum(~src).item(),random_draws=20,
        physical_systems=5,seeds=5,archived_normal_AUC_max_delta=float(abs(actual.reindex(prior.index).AUC-prior.auc).max()),
        random_estimand='mean AUC across 20 draws, not AUC of averaged scores',
        PCA20_fraction_explained=float(pca.explained_variance_ratio_.sum())),DEST/'validation.json')
if __name__=='__main__':main()

