"""Reproduce three historical equal-energy doses with paired signs and separately identified denominators."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
DEST=Path(__file__).resolve().parent
ARCH=PROJECT/'output_source_signed_residual_distribution'/'residual_distribution_risk_stress_v1'
def main():
    p=ARCH/'source_paired_risk_features.csv.gz'
    lock=json.loads((ARCH/'target_label_free_lock.json').read_text())
    # The raw signed paired excess MSE is already averaged over +/- acquisition at each leaf/seed.
    x=pd.read_csv(p,usecols=lambda c:c in ['seed','domain','sample_id','mechanism','dose'] or c.startswith('excess_mse_'))
    units=pd.read_csv(ARCH/'source_unit_evaluation.csv')[['domain','trait']].drop_duplicates()
    assert set(units.trait)=={'N','Cab','Car','Cw'} and len(units)==17
    ids=['seed','domain','sample_id','mechanism','dose']
    d=x.melt(id_vars=ids,value_vars=['excess_mse_'+t for t in ['N','Cab','Car','Cw']],var_name='trait',value_name='excess')
    d['trait']=d.trait.str.removeprefix('excess_mse_')
    d=d.merge(units,on=['domain','trait'],validate='many_to_one').dropna(subset=['excess'])
    keys=['domain','sample_id','trait','seed','dose'];w=d.pivot(index=keys,columns='mechanism',values='excess').reset_index()
    assert np.isfinite(w[['scale','offset_energy_matched','wavelength_energy_matched']]).all().all()
    summary=[];seeds=[]
    for dose,g in w.groupby('dose'):
        for tag,df in [('five_seed_mean',g.groupby(['domain','sample_id','trait'],as_index=False)[['scale','offset_energy_matched','wavelength_energy_matched']].mean()),
                       *[(str(s),p) for s,p in g.groupby('seed')]]:
            h=df.groupby(['domain','sample_id']).agg(n=('trait','size'),wave=('wavelength_energy_matched','sum'),scale=('scale','sum'),offset=('offset_energy_matched','sum')).reset_index()
            rng=np.random.default_rng(20261210); draws=np.zeros((4000,4))
            for _,dom in h.groupby('domain'):
                a=dom[['n','wave','scale','offset']].to_numpy();n=len(a)
                weights=rng.multinomial(n,np.full(n,1/n),size=len(draws));draws+=weights@a
            means=draws[:,1:]/draws[:,0,None]
            est=h[['wave','scale','offset']].sum().to_numpy()/h.n.sum()
            for j,c in enumerate(['scale','offset'],1):
                den=means[:,j];delta=means[:,0]-den;ratio=means[:,0]/np.where(abs(den)>1e-15,den,np.nan)
                dl,dh=np.quantile(den,[.025,.975]); stable=dl*dh>0
                lo,hi=np.nanquantile(ratio,[.025,.975]) if stable else (np.nan,np.nan)
                r=dict(seed=tag,dose=dose,comparison=c,n_samples=len(h),n_valid_trait_values=int(h.n.sum()),
                    shift_excess_MSE=est[0],denominator_excess_MSE=est[j],absolute_difference=est[0]-est[j],
                    ratio=est[0]/est[j],shift_low=np.quantile(means[:,0],.025),shift_high=np.quantile(means[:,0],.975),
                    denominator_low=dl,denominator_high=dh,difference_low=np.quantile(delta,.025),difference_high=np.quantile(delta,.975),
                    ratio_low=lo,ratio_high=hi,denominator_CI_excludes_0=stable)
                (summary if tag=='five_seed_mean' else seeds).append(r)
    seed=pd.DataFrame(seeds);csv(seed,DEST/'equal_energy_by_seed.csv')
    s=pd.DataFrame(summary).merge(seed.groupby(['dose','comparison']).ratio.agg(['min','max']).rename(columns={'min':'seed_ratio_min','max':'seed_ratio_max'}).reset_index(),on=['dose','comparison'])
    csv(s,DEST/'equal_energy_summary.csv')
    w=s.query("comparison=='scale'").sort_values('dose')
    np.testing.assert_allclose(w.shift_excess_MSE,[.00158,.00774,.0203],rtol=.003)
    savej(dict(archive_file=str(p.relative_to(PROJECT)),sha256=audit.sha256(p),source_units=len(units),matched_traits=sorted(units.trait.unique()),
        unique_samples=int(x[['domain','sample_id']].drop_duplicates().shape[0]),seeds=5,
        aggregation='one weight per finite domain/sample/trait; signs are already paired; N is a derived trait in CABO',
        uncertainty='4000 within-source paired sample bootstrap, holding five domains fixed; no seed treated as independent leaf'),DEST/'equal_energy_validation.json')
if __name__=='__main__':main()

