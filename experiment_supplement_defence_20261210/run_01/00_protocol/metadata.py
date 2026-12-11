"""Cross-check geographical labels, sample and cluster identifiers against local raw tables."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from retrain_peng_5b_aligned_encoder import spectrum_keys
DEST=Path(__file__).resolve().parent
def main():
    cal,ev,r=datasets();r=r.reset_index(drop=True)
    seen=spectrum_keys(torch.cat([cal,ev])[:,0].numpy())
    z=pd.concat([pd.read_csv(A/'calibration_registry.csv').assign(role='source_training',sample_id=''),r],ignore_index=True)
    z['spectrum_sha256_rounded_6']=seen
    duplicates=z[z.duplicated('spectrum_sha256_rounded_6',keep=False)]
    csv(duplicates,DEST/'repeated_spectral_fingerprints.csv')
    rawroot=PROJECT.parents[1]/'datasets'/'数据集testing'
    md=PROJECT/'prospectpro_datasets/testing_cleaned_by_source'
    raw_jp=rawroot/'japan/coastal-grassland-belgium-and-japan-itv-spectra-and-traits.csv'
    j=pj=pd.read_csv(raw_jp,usecols=['ids','country','plot code'],dtype=str).rename(columns={'ids':'original_id','plot code':'plot_code'})
    g=r[r.dataset.eq('japan')].merge(pd.read_csv(md/'japan/sample_metadata.csv',dtype=str),on='sample_id',validate='one_to_one')
    g=g.merge(j,on='original_id',how='left',validate='one_to_one')
    assert len(g)==128 and g.country.isin(['Japan','Belgium']).all() and g.plot_code.notna().all()
    csv(g,DEST/'japan_raw_country_and_plot.csv')
    _,_,_,registry=fg.sun.load_comparison_data()
    cabo=registry.query("domain=='CABO'").assign(sample_id=lambda t:t.sample_id.astype(str)).merge(cabometa(),on='sample_id',how='left',validate='one_to_one')
    cabo['site_group']=cabo.project+'|'+cabo.site
    cabo['plant_group']=cabo.site_group+'|'+cabo.plant_id
    tr=cabo[cabo.role.eq('train')]
    test=pd.read_csv(ROOT/'P0-2_same_leaf/cohort.csv',dtype={'sample_id':str})
    test['plant_seen_in_train']=test.plant_group.isin(tr.plant_group.dropna());test['site_seen_in_train']=test.site_group.isin(tr.site_group.dropna())
    csv(test,DEST/'CABO_validation_sampling_units.csv')
    if test.plant_seen_in_train.any():
        d=pd.read_csv(ROOT/'P0-2_same_leaf/paired_leaf_differences.csv.gz',dtype={'sample_id':str}).query("rule=='registered'")
        clean=test.loc[~test.plant_seen_in_train,['sample_id','site_group']]
        d=d.merge(clean,on='sample_id',validate='many_to_one')
        summ=[];metrics=['delta_forward_mse','delta_closed_mse','delta_cross_mse','delta_primary_trait_mse']
        for (model,sub),p in (( (m,s),p) for m,g in d.groupby('model') for s,p in [('all_unseen_plants',g),('anchors_unseen_plants',g[g.is_anchor])]):
            v=p.groupby(['sample_id','site_group'],as_index=False)[metrics].mean()
            lo,hi=block_ci(v[metrics].to_numpy(),v.site_group)
            for i,k in enumerate(metrics):summ.append(dict(model=model,subset=sub,n=len(v),site_groups=v.site_group.nunique(),metric=k,delta=v[k].mean(),site_CI_low=lo[i],site_CI_high=hi[i]))
        csv(pd.DataFrame(summ),DEST/'CABO_train_plant_exclusion.csv')
    uw=pd.read_csv(rawroot/'UW/uwgreenhousesoyancillary-2.csv',usecols=['SAMP_ID','PLANT','TREAT','STAGE','REP'],dtype=str).rename(columns={'SAMP_ID':'original_id'})
    ug=r[r.dataset.eq('UW')].copy()
    va=registry.query("domain=='UW' and role=='validation'").reset_index(drop=True)
    ug['clean_sample_id']=va.sample_id.iloc[ug.source_row_index].astype(str).to_numpy()
    ug=ug.merge(pd.read_csv(md/'UW/sample_metadata.csv',dtype=str).rename(columns={'sample_id':'clean_sample_id'}),on='clean_sample_id',validate='one_to_one')
    ug=ug.merge(uw.drop_duplicates(),on='original_id',how='left',validate='many_to_one')
    csv(ug,DEST/'UW_source_plant_fields.csv')
    result=dict(cabo_complete=len(test),cabo_plant_groups=test.plant_group.nunique(),cabo_site_groups=test.site_group.nunique(),
        cabo_plant_seen_in_train=int(test.plant_seen_in_train.sum()),cabo_anchor_plant_seen_in_train=int((test.is_anchor&test.plant_seen_in_train).sum()),
        cabo_sites_seen_in_train=int(test.site_seen_in_train.sum()),japan_code_country_counts=g.country.value_counts().to_dict(),
        japan_code_plot_groups=g[['country','plot_code']].drop_duplicates().shape[0],UW_matched_plant_fields=int(ug.PLANT.notna().sum()),
        n_repeated_fingerprint_rows=len(duplicates),n_unique_repeated_fingerprints=duplicates.spectrum_sha256_rounded_6.nunique(),
        n_cross_role_repeated_fingerprints=int((z.groupby('spectrum_sha256_rounded_6').role.nunique()>1).sum()),
        n_cross_dataset_repeated_fingerprints=int((z.groupby('spectrum_sha256_rounded_6').dataset.nunique()>1).sum()))
    savej(result,DEST/'metadata_checks.json')
if __name__=='__main__':main()

