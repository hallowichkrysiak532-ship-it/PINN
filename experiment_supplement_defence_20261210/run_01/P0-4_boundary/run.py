"""Separate strict vector reversal, true wavelength shifts and constrained PRO geometry."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from pro_boundary import fit_faces
from scipy.optimize import lsq_linear
DEST=Path(__file__).resolve().parent
def main():
    rt=runtime(.005); obs,theta,reg,refs,_,probes,_=fg.inputs(rt)
    x=obs[:,:2000].astype(float);rows=[];base_vectors={}
    five=phys_base(rt,refs[fg.FIVE],theta)
    for anth in [0.,1.,4.,8.]:
        t=theta.copy();t[:,3]=anth/40
        r=phys_base(rt,refs[fg.PRO],t); mid=(r+five)/2
        native=fg.native_jac(rt,refs[fg.PRO],t);six=fg.shared6_jacobian(native,t)
        c=native[:,:,6:7]-.1*native[:,:,7:8]
        full=np.concatenate([six,native[:,:,3:4],c],axis=2)
        high=fg.control.shared_jacobian(rt,refs[fg.FIVE],t,.005)
        for base,v in [('common',mid),('measured',x)]:
            vec=np.stack([shift(v,1)-v,v-shift(v,1),shift(v,-1)-v],axis=2)
            if anth==0:
                base_vectors[base]=vec
                if base=='common':np.testing.assert_allclose(vec[:,:,0],probes['acq_shift_1nm','common'],atol=1e-10)
            for i,l in reg.iterrows():
                vv=vec[i]; lin,g2,coef=fit_faces(full[i],vv,(6,) if anth==0 else ())
                _,g4,_=fit_faces(full[i],vv,(3,6) if anth==0 else (3,))
                g3=fit_faces(np.concatenate([six[i],c[i]],axis=1),vv,())[0]
                g5,g5b,_=fit_faces(six[i],vv,(3,))
                other=fit_faces(high[i],vv,())[0]
                out={'G1':lin,'G2':g2,'G3':g3,'G4':g4,'G5':g5,'G5_Brown_feasible':g5b,'G5_5B':other}
                # Finite one-step limits supplement the local tangent-cone account.
                finite=[lsq_linear(native[i],vv[:,k],bounds=(-t[i].astype(float),1-t[i].astype(float)),method='bvls',tol=1e-10) for k in range(3)]
                assert all(z.success for z in finite)
                out['G4_finite_box']=np.array([1-np.dot(z.fun,z.fun)/np.dot(vv[:,k],vv[:,k]) for k,z in enumerate(finite)])
                np.testing.assert_allclose(lin[0],lin[1],atol=1e-12)
                assert (g4<=g2+1e-9).all() and (g2<=lin+1e-9).all()
                for ch,val in out.items():
                    for k,pert in enumerate(['plus1','negative_v','minus1']):
                        rows.append(dict(anchor_id=l.anchor_id,role=l.role,anth_ug_cm2=anth,baseline=base,
                            probe=pert,chart=ch,explained_fraction=val[k],unconstrained_wants_negative_Anth=coef[6,k]<0,
                            unconstrained_wants_negative_Brown=coef[3,k]<0))
        print('geometry complete at Anth',anth,flush=True)
    leaf=pd.DataFrame(rows); csv(leaf,DEST/'open_by_leaf.csv.gz')
    op=fg.sun.by_split(leaf).groupby(['anth_ug_cm2','baseline','probe','chart','role']).agg(
        n=('anchor_id','size'),explained_fraction=('explained_fraction','mean'),negative_Anth=('unconstrained_wants_negative_Anth','mean'),
        negative_Brown=('unconstrained_wants_negative_Brown','mean')).reset_index()
    csv(op,DEST/'open_summary.csv')
    old=pd.read_csv(MODELDIR/'pro_boundary.csv').query("role=='all' and chart=='full8'").set_index('probe')
    for new,key in [('plus1','acq_shift_1nm'),('negative_v','negated_shift_vector')]:
        q=op.query("role=='all' and chart=='G4' and anth_ug_cm2==0 and baseline=='common' and probe==@new")
        np.testing.assert_allclose(q.explained_fraction,old.loc[key,'feasible_fraction'],atol=3e-5)
    rows=[]
    for seed in SEEDS:
        for name in MODELS:
            enc,dec=system(rt,name,seed); x0=torch.from_numpy(obs[:,None,:]); b0=rt.base(enc,dec,x0)
            z0=b0['state'].astype(float); f0=b0['reconstructed'][:,:2000].astype(float)
            j=fg.native_jac(rt,dec,z0); q=fg.basis(fg.shared6_jacobian(j,z0))[0]
            for base,vectors in base_vectors.items():
                for k,pert in [(0,'plus1'),(2,'minus1')]:
                    inp=obs.copy(); proposed=x+vectors[:,:,k];inp[:,:2000]=np.clip(proposed,0,1)
                    new=rt.base(enc,dec,torch.from_numpy(inp[:,None,:]));z=new['state'].astype(float)
                    f=new['reconstructed'][:,:2000].astype(float)
                    dx=inp[:,:2000].astype(float)-x;df=f-f0;dr=dx-df
                    rr0=x-f0;rr1=inp[:,:2000]-f
                    np.testing.assert_allclose(rr1-rr0,dr,atol=1e-12)
                    signed=z-z0
                    cols={}
                    for tr,idx in PRIMARY.items():
                        cols['delta_abs_error_'+tr]=(abs(z[:,idx]-theta[:,idx])-abs(z0[:,idx]-theta[:,idx]))*SCALE[idx]
                    rows.append(reg.assign(model=name,seed=seed,baseline=base,probe=pert,
                        delta_Cab=signed[:,1]*200,delta_Anth_head=signed[:,3]*40,
                        anth_physical_coordinate=name==fg.PRO,
                        anth_lower_before=z0[:,3]<=1e-6,anth_lower_after=z[:,3]<=1e-6,
                        anth_upper_before=z0[:,3]>=1-1e-6,anth_upper_after=z[:,3]>=1-1e-6,
                        cab_lower_after=z[:,1]<=1e-6,cab_upper_after=z[:,1]>=1-1e-6,
                        anth_within_1pct_after=z[:,3]<=.01,changed_reconstruction_rms=np.sqrt(np.mean(df**2,axis=1)),
                        residual_change_rms=np.sqrt(np.mean(dr**2,axis=1)),
                        delta_residual_mse=np.mean(rr1**2-rr0**2,axis=1),
                        response_gain=np.linalg.norm(df,axis=1)/np.linalg.norm(dx,axis=1),
                        normal_fraction=fg.sun.project(q,dr)['normal_fraction'],
                        clipped_bands=np.sum((proposed<0)|(proposed>1),axis=1),**cols))
        print('closed-loop complete',seed,flush=True)
    z=pd.concat(rows);csv(z,DEST/'closed_by_leaf.csv.gz')
    metrics=list(z.columns)[list(z.columns).index('delta_Cab'):]
    agg=fg.sun.by_split(z).groupby(['role','model','baseline','probe','seed'])[metrics].mean().reset_index()
    csv(agg,DEST/'closed_by_seed.csv');summ=agg.groupby(['role','model','baseline','probe'])[metrics].mean().reset_index()
    csv(summ,DEST/'closed_summary.csv')
    orig=pd.read_csv(MODELDIR/'loop_summary.csv').query("role=='all' and probe=='measured_shift_1nm'").set_index('model')
    v=summ.query("role=='all' and baseline=='measured' and probe=='plus1'").set_index('model').reindex(orig.index)
    np.testing.assert_allclose(v.response_gain,orig.response_gain,atol=.0002)
    savej(dict(open_rows=len(leaf),closed_rows=len(z),max_gain_check=float(abs(v.response_gain-orig.response_gain).max()),
        G2='Anth only, full8',G3='Anth fixed, all other directions free',G4='local active boundaries; finite-box check separately',
        eps_for_touch_normalized=1e-6),DEST/'validation.json')
if __name__=='__main__':main()

