"""Independently verify one complete random control through the original non-optimized score functions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit_tools import *
from sun_5b_real_residuals import component_indices
from sklearn.metrics import roc_auc_score
DEST=Path(__file__).resolve().parent
def main():
    rt=runtime();cal,ev,reg=datasets(); name=fg.FIVE;seed=11
    enc,dec=system(rt,name,seed)
    with np.load(seedref(name,seed)) as f:scale=f['wavelength_scale'].astype(float)
    q=np.load(DEST/'random_orthobases.npz')['Q'][0]
    residuals=[rt.base(enc,dec,x)['residual'][:,:2000] for x in (cal,ev)]
    def explicit(r):
        r=r.astype(float)/scale;t=(r@q)@q.T
        return dict(residual=r,tangent=t,normal=r-t,rank=np.full(len(r),6))
    g=explicit(residuals[0]);dist=audit.exp35.fit_distribution(g);ref=audit.fit_conditional_reference(audit.flatten_scores(g,dist),10.)
    exact=component_indices(audit.flatten_scores(explicit(residuals[1]),dist),ref)['normal_conditional_index']
    fast=random_controls(*residuals,scale,[q])[:,0]
    np.testing.assert_allclose(fast,exact,atol=2e-7,rtol=2e-7)
    value=roc_auc_score(reg.role=='external_test',exact)
    if (DEST/'random_draw_auc.csv.gz').exists():
        w=pd.read_csv(DEST/'random_draw_auc.csv.gz').query("model==@name and seed==11 and draw==0 and domain=='all'")
        assert len(w)==1;np.testing.assert_allclose(w.AUC,value,atol=1e-10)
    savej(dict(model=name,seed=seed,draw=0,n_validation_plus_external=len(fast),max_abs_score_difference=float(max(abs(exact-fast))),
        explicit_AUC=float(value)),DEST/'random_reference_check.json')
if __name__=='__main__':main()

