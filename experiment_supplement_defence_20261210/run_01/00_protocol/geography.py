"""Geographical sensitivity within the historical dataset code 'japan'. Keep the locked 896 unchanged."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from sklearn.metrics import roc_auc_score
DEST=Path(__file__).resolve().parent
def main():
    jp=pd.read_csv(DEST/'japan_raw_country_and_plot.csv',dtype={'sample_id':str})
    reg=pd.read_csv(A/'evaluation_registry.csv',dtype={'sample_id':str})
    src_all=pd.read_csv(ROOT/'P1-2_source_AUC/clean_scores.csv.gz',dtype={'sample_id':str})
    assert len(src_all)==25*1399
    y=readlabels(reg)
    src_all=src_all.merge(reg[['role','dataset','sample_id']].assign(true_Cw=y[:,5]),on=['role','dataset','sample_id'],validate='many_to_one')
    z=src_all[src_all.dataset=='japan'].merge(jp[['sample_id','country','plot_code']],on='sample_id',validate='many_to_one')
    out=[];batch=[]
    for (name,seed),g in z.groupby(['model','seed']):
        src=src_all[(src_all.role=='source_validation')&(src_all.model==name)&(src_all.seed==seed)].copy()
        src['cw_error']=abs(src.pred_Cw-src.true_Cw)*.06;base=src.groupby('dataset').cw_error.mean().mean()
        for country,p in g.groupby('country'):
            for c in ['RMSE','residual','tangent','normal','PCA20_Mahalanobis','PCA20_residual_RMSE','standardized_spectrum_RMS']:
                auc=roc_auc_score([0]*len(src)+[1]*len(p),np.r_[src[c],p[c]])
                out.append(dict(model=name,seed=seed,country=country,metric=c,n=len(p),plots=p.plot_code.nunique(),AUC=auc))
            cw=abs(p.pred_Cw-p.true_Cw)*.06
            batch.append(dict(model=name,seed=seed,country=country,n=len(p),plots=p.plot_code.nunique(),n_Cw=cw.count(),
                score_median=p.normal.median(),q90_rate=(p.normal>src.normal.quantile(.90)).mean(),q95_rate=(p.normal>src.normal.quantile(.95)).mean(),
                Cw_MAE=cw.mean(),Cw_delta_MAE=cw.mean()-base))
    tab=pd.DataFrame(out); csv(tab,DEST/'japan_country_auc_by_seed.csv')
    csv(tab.groupby(['model','metric','country'],as_index=False)[['n','plots','AUC']].mean(),DEST/'japan_country_auc.csv')
    csv(pd.DataFrame(batch).groupby(['model','country'],as_index=False)[['n','plots','n_Cw','score_median','q90_rate','q95_rate','Cw_MAE','Cw_delta_MAE']].mean(),DEST/'japan_country_batch.csv')
if __name__=='__main__':main()

