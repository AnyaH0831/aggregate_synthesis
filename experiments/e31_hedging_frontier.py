"""E18 - hedged selection: split budget between outcome tables and feature tables.

k=6 (and k=3) rounded release. Allocation m outcome-by-feature tables (label-first
order) + (k-m) feature-by-feature tables (MI-tree order restricted to feature
pairs). Evaluate direct-score AUC loss for the known task Y and, averaged over
every feature as alternative target Z (binarised most-common vs rest), transfer
loss. 15 splits/dataset.
Output: results/e31_hedging_frontier.csv
"""
import sys, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from aggsyn import Selector, TableSpace, datasets, label_first, mi_tree
from aggsyn.cli import make_parser, setup

args = setup(make_parser(__doc__, default_reps=15).parse_args())
rows=[]
def direct_auc(space,q,dte,zi,zval):
    qa=np.moveaxis(q,zi,0); denom=qa.sum(axis=0)
    post=np.where(denom>0,qa[int(zval)]/np.where(denom==0,1,denom),0.5)
    idx=[dte[c].astype(int).values for j,c in enumerate(space.cols) if j!=zi]
    z=(dte[space.cols[zi]]==zval).astype(int).values
    return roc_auc_score(z,post[tuple(idx)]) if len(np.unique(z))>1 else np.nan

for name in args.datasets:
    if name=="census": continue
    d=datasets.load(name,args.data_dir); space=TableSpace(d); L=space.L
    zvals={j:d[space.cols[j]].value_counts().index[0] for j in range(L)}
    ntr=datasets.TRAIN_SIZES[name]
    for rep in range(args.reps):
        tr,te=next(StratifiedShuffleSplit(1,train_size=ntr,test_size=min(3000,len(d)-ntr),random_state=rep).split(d,d.y))
        dtr,dte=d.iloc[tr],d.iloc[te]; p=space.table(dtr)/len(dtr)
        S=Selector(space,tol=1e-8,maxit=400)
        y_order=label_first(space,p,L)  # all Yx in MI order (approx: label_first fills)
        y_order=[t for t in y_order if L in t]
        # feature-feature order by pairwise MI descending
        def mi_pair(t):
            m=space.marg(p,t); m=m/m.sum(); a,b=m.sum(1,keepdims=True),m.sum(0,keepdims=True); nz=m>0
            return float((m[nz]*np.log(m[nz]/(a@b)[nz])).sum())
        ff_order=sorted(itertools.combinations(range(L),2),key=mi_pair,reverse=True)
        # references: direct score from exact train joint
        ref_y=direct_auc(space,p,dte,L,1)
        ref_z={j:direct_auc(space,p,dte,j,zvals[j]) for j in range(L)}
        for k in [6,7,8,9]:
            for m in range(k+1):
                sel=y_order[:m]+ff_order[:k-m]
                tabs=S.ones+list(sel)
                pub=space.publish(space.table(dtr),tabs,b=5)
                q=space.ipf(tabs,space.naive_targets(pub),len(dtr),iters=250); q=q/q.sum()
                y_loss=ref_y-direct_auc(space,q,dte,L,1)
                z_losses=[ref_z[j]-direct_auc(space,q,dte,j,zvals[j]) for j in range(L)]
                cells=sum(int(np.prod([space.dims[a] for a in t])) for t in sel)
                rows.append(dict(data=name,rep=rep,k=k,m_y=m,cells=cells,y_loss=y_loss,z_loss_mean=np.nanmean(z_losses),z_loss_max=np.nanmax(z_losses)))
    print(name,"done",flush=True)
out=pd.DataFrame(rows); Path(args.out_dir).mkdir(parents=True,exist_ok=True)
out.to_csv(Path(args.out_dir)/"e31_hedging_frontier.csv",index=False)
print(out.groupby(["k","m_y"])[["y_loss","z_loss_mean","z_loss_max"]].mean().round(3).to_string())
print(out.groupby(["data","k","m_y"])[["y_loss","z_loss_mean"]].mean().round(3).to_string())
