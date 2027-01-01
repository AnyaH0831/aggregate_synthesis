"""E20 - rounding/suppression base sensitivity: b in {3,5,10}, k=3, headline rules, direct+LR."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from aggsyn import Selector,TableSpace,datasets,label_first,mi_tree
from aggsyn.cli import make_parser,setup
args=setup(make_parser(__doc__,default_reps=15).parse_args()); rows=[]
for name in args.datasets:
    if name=="census": continue
    d=datasets.load(name,args.data_dir); s=TableSpace(d); ntr=datasets.TRAIN_SIZES[name]
    for rep in range(args.reps):
        tr,te=next(StratifiedShuffleSplit(1,train_size=ntr,test_size=min(3000,len(d)-ntr),random_state=rep).split(d,d.y))
        dtr,dte=d.iloc[tr],d.iloc[te]; p=s.table(dtr)/len(dtr); S=Selector(s,tol=1e-8,maxit=400)
        ref=LogisticRegression(max_iter=3000).fit(s.feats(dtr),dtr.y.values)
        ref_auc=roc_auc_score(dte.y.values,ref.predict_proba(s.feats(dte))[:,1])
        sels={"label_first":label_first(s,p,3),"cond_greedy":S.greedy(p,3,"cond"),"joint_kl":S.greedy(p,3,"joint"),"mi_tree":mi_tree(s,p,3)}
        for b in [3,5,10]:
            for nm,sel in sels.items():
                tabs=S.ones+list(sel); pub=s.publish(s.table(dtr),tabs,b=b)
                q=s.ipf(tabs,s.naive_targets(pub,suppressed_value=b/2-0.5),len(dtr),iters=250); q=q/q.sum()
                pos=q[...,1]/np.maximum(q.sum(-1),1e-300)
                idx=[dte[c].astype(int).values for c in s.cols[:-1]]
                auc_d=roc_auc_score(dte.y.values,pos[tuple(idx)])
                syn=s.trs(q,len(dtr),np.random.default_rng(rep))
                m=LogisticRegression(max_iter=3000).fit(s.feats(syn),syn.y.values)
                auc_lr=roc_auc_score(dte.y.values,m.predict_proba(s.feats(dte))[:,1])
                rows.append(dict(data=name,rep=rep,b=b,strategy=nm,ref=ref_auc,auc_lr=auc_lr,auc_direct=auc_d))
    print(name,"done",flush=True)
out=pd.DataFrame(rows); Path(args.out_dir).mkdir(parents=True,exist_ok=True)
out.to_csv(Path(args.out_dir)/"e20_rounding_sensitivity.csv",index=False)
out["lr_loss"]=out.ref-out.auc_lr; out["d_loss"]=out.ref-out.auc_direct
print(out.groupby(["b","strategy"])[["lr_loss","d_loss"]].mean().round(3).to_string())
