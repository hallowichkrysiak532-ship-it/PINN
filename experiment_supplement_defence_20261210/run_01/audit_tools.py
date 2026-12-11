"""Frozen band-distribution scoring and archived shared-six chart checks."""
from common import *
from sklearn.linear_model import Ridge
from source_empirical_copula import apply_reference_ecdf,normal_scores,pseudo_observations,fit_reference_ecdf
from gaussian_copula_models import fit_shrunk_correlation
from source_signed_residual_distribution import blocks
KEY=['role','dataset','source_row_index','sample_id']
def rowfile(name,seed):
    if name==fg.PRO:
        p=A/'seed_cache'/f'PengPRO_{seed}';f=p/'audit_rows.csv.gz'
        meta=json.loads((p/'complete.json').read_text());assert audit.sha256(f)==meta['audit_rows_sha256']
    else:
        p=PREV/'seeds'/name/f'seed_{seed}';f=p/'audit.csv.gz'
        meta=json.loads((p/'complete.json').read_text());assert audit.sha256(f)==meta['rows_sha256']
    return pd.read_csv(f,dtype={'sample_id':str}).query("geometry=='shared6'").reset_index(drop=True)
def locked_scores(name,seed,reg):
    z=rowfile(name,seed)
    pd.testing.assert_frame_equal(z[KEY],reg[KEY].reset_index(drop=True),check_dtype=False)
    path=seedref(name,seed)
    with np.load(path) as r:
        p=(z[list(audit.POINT_FEATURES)].to_numpy()-r['point_center'])/r['point_scale']
        d=(z[list(audit.DIST_FEATURES)].to_numpy()-r['dist_center'])/r['dist_scale']
        residual=d-p@r['ridge_coef'].T-r['ridge_intercept']
        np.testing.assert_allclose(np.mean(residual**2,axis=1)**.5,z.conditional_distribution_index,atol=2e-4,rtol=2e-5)
        for i,c in enumerate(audit.COMPONENTS):
            k=c+'_conditional_index';val=np.mean(residual[:,3*i:3*i+3]**2,axis=1)**.5
            if k in z:np.testing.assert_allclose(z[k],val,rtol=2e-5,atol=2e-5)
            else:z[k]=val
    return z

def band_scores(bands,ecdf,corr):
    z=normal_scores(apply_reference_ecdf(bands,ecdf))
    eig,vec=np.linalg.eigh(corr)
    u=z@vec; mode=-.5*np.log(eig)-.5*(1/eig-1)*u**2
    return np.column_stack([.5*np.mean(z*z,axis=1),-mode.sum(axis=1)/z.shape[1],
                            np.maximum(-mode[:,eig<1-1e-12],0).sum(axis=1)/z.shape[1]])

def point(total,tan,norm):
    return np.column_stack([np.log(total**.5+1e-12),np.log(tan**.5+1e-12),
        np.log(norm**.5+1e-12),norm/np.maximum(tan+norm,1e-12)])
def normal_score(rt,dec,base,ref):
    scale=ref['wavelength_scale'].astype(float); rows=[]
    for start in range(0,len(base['state']),64):
        sl=slice(start,start+64);theta=base['state'][sl];rw=base['residual'][sl,:2000].astype(float)/scale
        j=audit.shared6_jacobian(rt.jacobian(dec,theta)[:,:2000],theta)/scale[None,:,None]
        tangent,normal,rank=audit.project_components(j,rw,cutoff=.0001)
        pt=point(np.mean(rw**2,axis=1),np.mean(tangent**2,axis=1),np.mean(normal**2,axis=1))
        sh=band_scores(blocks(normal),ref['normal_ecdf'].astype(float),ref['normal_correlation'].astype(float))
        pz=(pt-ref['point_center'])/ref['point_scale']
        sz=(sh-ref['dist_center'][6:9])/ref['dist_scale'][6:9]
        r=sz-pz@ref['ridge_coef'][6:9].T-ref['ridge_intercept'][6:9]
        rows.extend(np.mean(r*r,axis=1)**.5)
    return np.array(rows)

def random_controls(cal_res,ev_res,scale,bases):
    rw=np.vstack([cal_res[:,:2000],ev_res[:,:2000]]).astype(float)/scale
    n=len(cal_res); total=np.mean(rw**2,axis=1); b=blocks(rw)
    out=[]
    for q in bases:
        c=rw@q; tr=np.sum(c*c,axis=1)/2000; nr=np.maximum(total-tr,0)
        pt=point(total,tr,nr);bn=b-c@q.reshape(80,25,6).mean(axis=1).T
        ecdf=fit_reference_ecdf(bn[:n]);corr=fit_shrunk_correlation(normal_scores(pseudo_observations(bn[:n])))
        dist=band_scores(bn,ecdf,corr)
        pc,ps=audit.robust_center_scale(pt[:n]); dc,ds=audit.robust_center_scale(dist[:n])
        # The archived robust scale has a floor pooled over 9 distribution variables. Across the
        # random chart we fit all three channels below when any normal MAD could hit that floor.
        # For exact comparability calculate the full 9-column floor, even when it never binds.
        bt=b-bn
        def other(bx):
            e=fit_reference_ecdf(bx[:n]); co=fit_shrunk_correlation(normal_scores(pseudo_observations(bx[:n])))
            return band_scores(bx[:n],e,co)
        full=np.column_stack([other(b),other(bt),dist[:n]])
        dc_all,ds_all=audit.robust_center_scale(full)
        dz=(dist-dc_all[6:])/ds_all[6:];pz=(pt-pc)/ps
        model=Ridge(alpha=10.).fit(pz[:n],dz[:n])
        out.append(np.sqrt(np.mean((dz[n:]-model.predict(pz[n:]))**2,axis=1)))
    return np.stack(out,axis=1)

