"""Within-batch cluster sensitivity where original field records support a link."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
DEST=Path(__file__).resolve().parent
def main():
    d=pd.read_csv(DEST/'paired_drift_and_damage.csv.gz',dtype={'sample_id':str})
    cut=json.loads((DEST/'protocol.json').read_text())['harm_cut_physical']
    md=PROJECT/'prospectpro_datasets/testing_cleaned_by_source'
    raw=PROJECT.parents[1]/'datasets'/'数据集testing'
    jp=pd.read_csv(ROOT/'00_protocol/japan_raw_country_and_plot.csv',dtype={'sample_id':str})
    jp['cluster']=jp.country+'|'+jp.plot_code;jp['basis']='recorded_country_and_plot_code'
    qg=pd.read_csv(md/'QGRAD/sample_metadata.csv',dtype=str)
    traits=pd.read_csv(raw/'QGRAD/leaf_traits.csv',dtype=str,usecols=['ID','code','year','month']).rename(columns={'ID':'original_id'})
    qg=qg.merge(traits,on='original_id',validate='one_to_one')
    assert qg.code.str.match(r'^.+_[0-9]+$').all()
    # The data dictionary relates the leaf code to plots, but does not formally document
    # the suffix. Use the plausible prefix only as an explicitly labelled sensitivity.
    qg['cluster']=qg.year+'|'+qg.month+'|'+qg.code.str.replace(r'_[0-9]+$','',regex=True)
    qg['basis']='year_month_leafcode_prefix_sensitivity';qg['dataset']='QGRAD'
    cols=['dataset','sample_id','cluster','basis'];mapping=pd.concat([jp[cols],qg[cols]],ignore_index=True)
    z=d[d.dataset.isin(['QGRAD','japan'])].merge(mapping,on=['dataset','sample_id'],how='left',validate='many_to_one')
    assert z.cluster.notna().all()
    out=[]
    for cohort,x in [('matched224',z[z.common224]),('5B_all896',z[z.model==fg.FIVE])]:
        for (m,ds,t,p),g in x.groupby(['model','dataset','trait','probe']):
            for s in ['RMSE','normal']:
                y=g.assign(harm=g.delta_e>cut[t]);y['miss']=y.harm&(y[s+'_margin']<=1)
                v=y.groupby('cluster')[['harm','miss']].sum().to_numpy()
                rng=np.random.default_rng(20261210);ng=len(v)
                w=rng.multinomial(ng,np.full(ng,1/ng),size=4000);bs=w@v;ok=bs[:,0]>0
                l,h=np.quantile(bs[ok,1]/bs[ok,0],[.025,.975]) if ok.any() else (np.nan,np.nan)
                out.append(dict(cohort=cohort,model=m,dataset=ds,trait=t,probe=p,detector=s,n=len(g),basis=g.basis.iloc[0],
                    n_groups=ng,n_harmed=int(v[:,0].sum()),FN=int(v[:,1].sum()),low=l,high=h,valid_boot=int(ok.sum())))
    csv(pd.DataFrame(out),DEST/'within_batch_cluster_intervals.csv')
if __name__=='__main__':main()

