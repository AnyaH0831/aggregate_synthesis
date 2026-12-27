"""E27 - composition control: random Y-by-feature tables and worst-ranked Y-by-feature
tables at k=3, rounded release, LR averaged over 5 synthetic draws + direct."""
import sys,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from aggsyn import Selector,TableSpace,datasets,label_first
from aggsyn.cli import make_parser,setup
args=setup(make_parser(__doc__,default_reps=15).parse_args()); rows=[]
for name in args.datasets:
    if name=="census": continue
    d=datasets.load(name,args.data_dir); s=TableSpace(d); ntr=datasets.TRAIN_SIZES[name]; L=s.L
    for rep in range(args.reps):
        rng=np.random.default_rng(30000+rep)
        tr,te=next(StratifiedShuffleSplit(1,train_size=ntr,test_size=min(3000,len(d)-ntr),random_state=rep).split(d,d.y))
        dtr,dte=d.iloc[tr].reset_index(drop=True),d.iloc[te].reset_index(drop=True)
        p=s.table(dtr)/len(dtr); S=Selector(s,tol=1e-8,maxit=400)
        ref=roc_auc_score(dte.y,LogisticRegression(max_iter=3000).fit(s.feats(dtr),dtr.y).predict_proba(s.feats(dte))[:,1])
        lf=label_first(s,p,L)
        sels={"label_first":lf[:3],"worst_yx":lf[-3:],
              "random_yx":[(int(i),L) for i in rng.choice(L,3,replace=False)],
              "all_yx":lf,"totals_only":[]}
        for nm,sel in sels.items():
            tabs=S.ones+list(sel); pub=s.publish(s.table(dtr),tabs,b=5)
            q=s.ipf(tabs,s.naive_targets(pub),len(dtr),iters=250); q=q/q.sum()
            pos=q[...,1]/np.maximum(q.sum(-1),1e-300)
            aucs=[]
            for draw in range(5):
                syn=s.trs(q,len(dtr),rng)
                aucs.append(roc_auc_score(dte.y,LogisticRegression(max_iter=3000).fit(s.feats(syn),syn.y).predict_proba(s.feats(dte))[:,1]) if len(set(syn.y))>1 else 0.5)
            rows.append(dict(data=name,rep=rep,strategy=nm,ref=ref,auc_lr=np.mean(aucs),auc_direct=roc_auc_score(dte.y,pos[tuple(dte[c].values for c in s.cols[:-1])])))
    print(name,"done",flush=True)
out=pd.DataFrame(rows);out["lr_loss"]=out.ref-out.auc_lr;out["direct_loss"]=out.ref-out.auc_direct
Path(args.out_dir).mkdir(parents=True,exist_ok=True);out.to_csv(Path(args.out_dir)/"e27_random_yx.csv",index=False)
print(out.groupby("strategy")[["lr_loss","direct_loss"]].mean().round(3).to_string())
