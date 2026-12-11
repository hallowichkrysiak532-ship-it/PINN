"""Unscaled energy identity per leaf and all ten paired model contrasts."""
import sys,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
DEST=Path(__file__).resolve().parent
def main():
    keys=['sample_id','source_row_index','is_anchor','model','seed','rule']
    cols=['forward_mse','state_mse','cross_mse','closed_mse']
    rows=pd.read_csv(DEST/'leaf_seed_terms.csv.gz',dtype={'sample_id':str})
    energy=rows[keys].copy()
    for j,c in enumerate(['squared_forward_norm','squared_state_norm','minus_2_inner_product','squared_closed_norm']):
        energy[c]=2000*rows[cols[j]]
    csv(energy,DEST/'unscaled_leaf_energies.csv.gz')
    assert np.max(abs(energy.squared_forward_norm+energy.squared_state_norm+energy.minus_2_inner_product-energy.squared_closed_norm))<1e-9
    out=[]
    for sub,z in [('all832',rows),('anchors48',rows[rows.is_anchor])]:
        for rule,p in z.groupby('rule'):
            g=p.groupby(['model','sample_id','site_group'])[cols].mean().sort_index()
            for l,r in itertools.combinations(MODELS,2):
                a=g.loc[l];b=g.loc[r];assert a.index.equals(b.index)
                delta=a.to_numpy()-b.to_numpy()
                lo,hi=block_ci(delta,a.index.get_level_values('site_group'))
                for i,c in enumerate(cols):out.append(dict(subset=sub,rule=rule,first=l,second=r,metric=c,
                    n_samples=len(a),difference_first_minus_second=delta[:,i].mean(),site_CI_low=lo[i],site_CI_high=hi[i]))
    csv(pd.DataFrame(out),DEST/'all_model_pairs.csv')
if __name__=='__main__':main()

