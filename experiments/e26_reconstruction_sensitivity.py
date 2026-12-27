"""E26 - reconstruction sensitivity: suppressed-cell imputation {0,2,4} x IPF iters {50,250,1000},
k=3 rounded, direct scoring, headline rules."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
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
        idx=[dte[c].astype(int).values for c in s.cols[:-1]]
        refp=p[...,1]/np.maximum(p.sum(-1),1e-300); ref=roc_auc_score(dte.y.values,refp[tuple(idx)])
        for nm,sel in {"label_first":label_first(s,p,3),"cond_greedy":S.greedy(p,3,"cond"),"joint_kl":S.greedy(p,3,"joint"),"mi_tree":mi_tree(s,p,3)}.items():
            tabs=S.ones+list(sel); pub=s.publish(s.table(dtr),tabs,b=5)
            for imp in [0.0,2.0,4.0]:
                for it in [50,250,1000]:
                    q=s.ipf(tabs,s.naive_targets(pub,suppressed_value=imp),len(dtr),iters=it)
                    q=q/q.sum(); pos=q[...,1]/np.maximum(q.sum(-1),1e-300)
                    rows.append(dict(data=name,rep=rep,strategy=nm,impute=imp,iters=it,ref=ref,auc=roc_auc_score(dte.y.values,pos[tuple(idx)])))
    print(name,"done",flush=True)
out=pd.DataFrame(rows);out["loss"]=out.ref-out.auc
Path(args.out_dir).mkdir(parents=True,exist_ok=True);out.to_csv(Path(args.out_dir)/"e26_reconstruction_sensitivity.csv",index=False)
print(out.groupby(["impute","iters","strategy"]).loss.mean().unstack().round(3).to_string())
