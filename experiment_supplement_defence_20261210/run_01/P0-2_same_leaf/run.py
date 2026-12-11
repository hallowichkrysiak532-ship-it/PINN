"""Paired forward/closed errors and reference-state sensitivity on complete CABO validation samples."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
DEST=Path(__file__).resolve().parent
MET=['forward_mse','state_mse','cross_mse','closed_mse','primary_trait_mse']
def main():
    rt=runtime()
    tr,va,_,allreg=fg.sun.load_comparison_data()
    x,y=va['CABO']; y=y.numpy().copy()
    ix=np.where(np.isfinite(y[:,[0,1,2,4,5,6,7]]).all(axis=1))[0]
    x=x[ix]; y=y[ix]; y[:,3]=0
    ids=allreg.query("domain=='CABO' and role=='validation'").sample_id.to_numpy()[ix]
    reg=pd.DataFrame(dict(source_row_index=ix,sample_id=ids.astype(str))).merge(cabometa(),on='sample_id',how='left',validate='one_to_one')
    assert reg.site.notna().all()
    reg['site_group']=reg.project+'|'+reg.site
    reg['plant_group']=reg.site_group+'|'+reg.plant_id.fillna('sample_'+reg.sample_id)
    rr=pd.read_csv(fg.control.OUTPUT/'common_anchor_registry.csv').query("role=='validation'")
    reg['is_anchor']=np.isin(ix,rr.source_row_index)
    assert len(reg)==832 and reg.is_anchor.sum()==48
    csv(reg,DEST/'cohort.csv')
    trainN=float(np.nanmedian(tr['CABO'][1][:,0].numpy()))
    xx=x[:,0,:2000].numpy().astype('float64')
    rows=[]
    for seed in SEEDS:
        for name in MODELS:
            enc,dec=system(rt,name,seed); base=rt.base(enc,dec,x)
            rho=base['reconstructed'][:,:2000].astype('float64')
            closed=np.mean((xx-rho)**2,axis=1)
            trait=np.mean((base['state'][:,[1,2,5]].astype(float)-y[:,[1,2,5]])**2,axis=1)
            for rule in ('registered','anth_1','N_train_median','anth_1_N_median'):
                z=y.copy()
                if 'anth_1' in rule:z[:,3]=1/SCALE[3]
                if 'median' in rule:z[:,0]=trainN
                ref=phys_base(rt,dec,z); f=xx-ref; d=rho-ref
                v=np.stack([np.mean(f*f,axis=1),np.mean(d*d,axis=1),-2*np.mean(f*d,axis=1)],axis=1)
                np.testing.assert_allclose(v.sum(axis=1),closed,atol=2e-15,rtol=0)
                rows.append(reg[['source_row_index','sample_id','is_anchor','site_group','plant_group']].assign(
                    model=name,seed=seed,rule=rule,forward_mse=v[:,0],state_mse=v[:,1],cross_mse=v[:,2],
                    closed_mse=closed,primary_trait_mse=trait))
        print('evaluated all five systems',seed,flush=True)
    rows=pd.concat(rows,ignore_index=True)
    csv(rows,DEST/'leaf_seed_terms.csv.gz')
    keys=['sample_id','seed','rule']
    baseline=rows.loc[rows.model.eq(fg.FIVE),keys+MET].rename(columns={c:'base_'+c for c in MET})
    paired=rows.merge(baseline,on=keys,validate='many_to_one')
    for c in MET: paired['delta_'+c]=paired[c]-paired['base_'+c]
    cols=['delta_'+c for c in MET]
    csv(paired[keys+['model','is_anchor']+cols],DEST/'paired_leaf_differences.csv.gz')
    results=[]
    for sub,g in [('all832',paired),('anchors48',paired[paired.is_anchor])]:
        means=g.groupby(['rule','model','seed'])[MET+cols].mean().reset_index()
        csv(means,DEST/('seed_'+sub+'.csv'))
        for (rule,name),p in g.groupby(['rule','model']):
            v=p.groupby(['sample_id','plant_group','site_group'])[MET+cols].mean().reset_index()
            for unit in ['sample_id','plant_group','site_group']:
                bounds=block_ci(v[cols].to_numpy(),v[unit].to_numpy())
                for j,c in enumerate(MET):
                    results.append(dict(subset=sub,model=name,rule=rule,metric=c,n_samples=len(v),cluster=unit,
                        n_clusters=v[unit].nunique(),mean=v[c].mean(),delta_vs_5B=v[cols[j]].mean(),
                        low=bounds[0,j],high=bounds[1,j]))
    table=pd.DataFrame(results);csv(table,DEST/'paired_summary_ci.csv')
    old=pd.read_csv(PREV/'plate_cabo_train_validation.csv').query("role=='validation'")
    for (sub,oldsub) in [('all832','all_complete'),('anchors48','anchors')]:
        z=pd.read_csv(DEST/('seed_'+sub+'.csv')).query("rule=='registered'").merge(old[old.subset==oldsub],on=['model','seed'],validate='one_to_one')
        assert len(z)==10
        for a,b in [('forward_mse','fixed_spectral_mse'),('closed_mse','reconstructed_mse'),('primary_trait_mse','trait_mse')]:
            np.testing.assert_allclose(z[a],z[b],rtol=2e-4,atol=2e-8)
    savej(dict(complete_rows=832,anchors=48,n_train_median_physical=trainN*4+1,anth_alt_ug_cm2=1,
        site_groups=int(reg.site_group.nunique()),plant_groups=int(reg.plant_group.nunique()),
        missing_plant_ids=int(reg.plant_id.isna().sum()),identity_max_abs=float(abs(rows.forward_mse+rows.state_mse+rows.cross_mse-rows.closed_mse).max()),
        archived_5b_plate_check='passed'),DEST/'validation.json')
if __name__=='__main__': main()

