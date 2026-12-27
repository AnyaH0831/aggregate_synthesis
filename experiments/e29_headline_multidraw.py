"""E29 - headline k=3 rules with 5 synthetic draws averaged (draw-variance check)."""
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
        rng=np.random.default_rng(40000+rep)
        tr,te=next(StratifiedShuffleSplit(1,train_size=ntr,test_size=min(3000,len(d)-ntr),random_state=rep).split(d,d.y))
        dtr,dte=d.iloc[tr].reset_index(drop=True),d.iloc[te].reset_index(drop=True)
        p=s.table(dtr)/len(dtr); S=Selector(s,tol=1e-8,maxit=400)
        ref=roc_auc_score(dte.y,LogisticRegression(max_iter=3000).fit(s.feats(dtr),dtr.y).predict_proba(s.feats(dte))[:,1])
        for nm,sel in {"label_first":label_first(s,p,3),"cond_greedy":S.greedy(p,3,"cond"),"joint_kl":S.greedy(p,3,"joint"),"mi_tree":mi_tree(s,p,3)}.items():
            tabs=S.ones+list(sel); pub=s.publish(s.table(dtr),tabs,b=5)
            q=s.ipf(tabs,s.naive_targets(pub),len(dtr),iters=250); q=q/q.sum()
            aucs=[]
            for draw in range(5):
                syn=s.trs(q,len(dtr),rng)
                aucs.append(roc_auc_score(dte.y,LogisticRegression(max_iter=3000).fit(s.feats(syn),syn.y).predict_proba(s.feats(dte))[:,1]) if len(set(syn.y))>1 else 0.5)
            rows.append(dict(data=name,rep=rep,strategy=nm,ref=ref,auc_lr=np.mean(aucs),draw_sd=np.std(aucs)))
    print(name,"done",flush=True)
out=pd.DataFrame(rows);out["lr_loss"]=out.ref-out.auc_lr
Path(args.out_dir).mkdir(parents=True,exist_ok=True);out.to_csv(Path(args.out_dir)/"e29_headline_multidraw.csv",index=False)
print(out.groupby("strategy")[["lr_loss","draw_sd"]].mean().round(3).to_string())
