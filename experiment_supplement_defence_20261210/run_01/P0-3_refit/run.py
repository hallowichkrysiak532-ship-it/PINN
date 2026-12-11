"""Fixed 5B direction cosines and bounded fits of Sun_Plate at all registered anchors."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from scipy.optimize import least_squares
from closed_loop import six_coordinates
from retrain_peng_5b_aligned_encoder import Decoder
DEST=Path(__file__).resolve().parent
NAMES=['N','Cab','Car','Brown','Cw','Cm']; UNIT=np.array([4.,200.,50.,2.,.06,.055])
def fit(rt,physics,theta,target):
    # The two normalized dry-mass heads may both equal normalized Cm. Hence physical
    # Prot+CBC spans [0,.055] and 5B ignores their separate values and Anth.
    def eight(x):
        x=np.atleast_2d(x); return np.column_stack([x[:,:3],np.zeros(len(x)),x[:,3:5],x[:,5],x[:,5]])
    dec64=physics[1]
    @torch.inference_mode()
    def rho(x):
        return dec64(torch.tensor(eight(x),dtype=torch.float64))[:,0,:2000].numpy()
    z0=six_coordinates(theta[None,:])[0]
    def fun(x): return rho(x)[0]-target
    def jac(x):
        h=2e-5; hi=np.minimum(x+np.eye(6)*h,1); lo=np.maximum(x-np.eye(6)*h,0)
        v=rho(np.concatenate([hi,lo])); return ((v[:6]-v[6:])/np.diag(hi-lo)[:,None]).T
    sol=least_squares(fun,z0,jac=jac,bounds=(0,1),method='trf',ftol=1e-8,xtol=1e-7,gtol=1e-6,max_nfev=100)
    # Re-evaluate endpoints with the actual archived FP32 decoder.
    v=phys_base(rt,physics[0],eight(np.stack([z0,sol.x])))
    e=np.mean((v-target)**2,axis=1)
    assert e[1]<=e[0]+1e-10 and np.isfinite(e).all()
    return dict(initial_mse=e[0],fitted_mse=e[1],residual_energy_fraction=e[1]/e[0],
        residual_norm_fraction=np.sqrt(e[1]/e[0]),status=sol.status,success=sol.success,nfev=sol.nfev,
        optimality=sol.optimality,n_at_bound=int(np.sum((sol.x<1e-5)|(sol.x>1-1e-5))),
        **{'delta_'+name:v for name,v in zip(NAMES,(sol.x-z0)*UNIT)},
        **{'fit_'+name:v for name,v in zip(NAMES,sol.x*UNIT+np.array([1,0,0,0,0,0]))})
def main():
    torch.set_num_threads(1)
    rt=runtime(.005); obs,theta,reg,_=fg.sun.load_anchors()
    p=Decoder().eval(); dp=Decoder().double().eval()
    rho5=phys_base(rt,p,theta); q=fg.sun.local_geometry(rt,p,theta,.005)[1]
    old=(obs[:,:2000]-rho5); rows=[]; fits=[]
    def proj(x):return np.einsum('nwc,nc->nw',q,np.einsum('nwc,nw->nc',q,x))
    def cos(a,b):
        den=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
        return np.divide(np.sum(a*b,axis=1),den,out=np.full(len(a),np.nan),where=den>1e-12)
    for seed in SEEDS:
        for name in fg.sun.VARIANTS:
            dec,rec=fg.sun.load_sun(name,seed);assert rec['file_sha256']==LOCK[name,seed]
            spec=phys_base(rt,dec,theta);cor=spec-rho5
            ot,ct=proj(old),proj(cor);on,cn=old-ot,cor-ct
            rows.append(reg.assign(model=name,seed=seed,cos_T=cos(ot,ct),cos_N=cos(on,cn),
                net_N=np.mean(on**2-(on-cn)**2,axis=1),net_T=np.mean(ot**2-(ot-ct)**2,axis=1)))
            if name=='Sun_Plate':
                for i,l in reg.iterrows():
                    fits.append(dict(**l.to_dict(),seed=seed,**fit(rt,(p,dp),theta[i],spec[i])))
        print('directions and 96 Plate fits completed',seed,flush=True)
        csv(pd.DataFrame(fits),DEST/'bounded_fits.csv.gz')
    z=pd.concat(rows); csv(z,DEST/'directions_by_leaf.csv.gz')
    oldtab=pd.read_csv(PREV/'forward_correction_by_leaf.csv.gz')
    check=z.merge(oldtab,on=['model','seed','anchor_id'],validate='one_to_one')
    np.testing.assert_allclose(check.net_N,check.normal_mse_reduction,rtol=1e-4,atol=1e-8)
    f=pd.DataFrame(fits); assert len(f)==480 and len(z)==1440
    summaries=[]
    for kind,data,metrics,keys in [('directions',z,['cos_T','cos_N','net_T','net_N'],['model']),('bounded',f,
        ['residual_energy_fraction','residual_norm_fraction','fitted_mse','initial_mse']+['delta_'+t for t in NAMES],[])]:
        for role,d in [('all',data),*list(data.groupby('role'))]:
            for name,part in (d.groupby(keys[0]) if keys else [('Sun_Plate',d)]):
                # Average seed repeats per anchor before summarizing the leaf distribution.
                per=part.groupby('anchor_id')[metrics].mean()
                for met in metrics:
                    v=per[met].dropna()
                    summaries.append(dict(analysis=kind,role=role,model=name,metric=met,n_leaves=len(v),
                        mean=v.mean(),p05=v.quantile(.05),q25=v.quantile(.25),median=v.median(),q75=v.quantile(.75),p95=v.quantile(.95)))
    csv(pd.DataFrame(summaries),DEST/'summary.csv')
    savej(dict(fits=len(f),success=int(f.success.sum()),max_nfev=int(f.nfev.max()),anchors=96,cosine_rows=len(z),
        max_abs_archived_net_N_difference=float(abs(check.net_N-check.normal_mse_reduction).max())),DEST/'validation.json')
if __name__=='__main__':main()

