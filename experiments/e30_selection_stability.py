"""E30 - selection stability: how often does label-first top-3 set change when one
training record is removed / its outcome flipped? Also selection from rounded counts only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from aggsyn import TableSpace,datasets,label_first
from aggsyn.cli import make_parser,setup
args=setup(make_parser(__doc__,default_reps=15).parse_args()); rows=[]
for name in args.datasets:
    if name=="census": continue
    d=datasets.load(name,args.data_dir); s=TableSpace(d); ntr=datasets.TRAIN_SIZES[name]
    for rep in range(args.reps):
        rng=np.random.default_rng(rep)
        tr,te=next(StratifiedShuffleSplit(1,train_size=ntr,test_size=min(3000,len(d)-ntr),random_state=rep).split(d,d.y))
        dtr=d.iloc[tr].reset_index(drop=True); p=s.table(dtr)/len(dtr)
        base=set(label_first(s,p,3))
        for trial in range(20):
            i=rng.integers(len(dtr))
            d2=dtr.drop(index=i); p2=s.table(d2)/len(d2)
            rows.append(dict(data=name,rep=rep,kind="remove_one",changed=set(label_first(s,p2,3))!=base))
            d3=dtr.copy(); d3.loc[i,"y"]=1-d3.loc[i,"y"]; p3=s.table(d3)/len(d3)
            rows.append(dict(data=name,rep=rep,kind="flip_y",changed=set(label_first(s,p3,3))!=base))
        # selection from rounded YX counts only
        tabs=[(i,s.L) for i in range(s.L)]; pub=s.publish(s.table(dtr),tabs,b=5)
        from aggsyn.metrics import mutual_information
        # build proxy joint from rounded YX via IPF with totals
        from aggsyn import Selector
        S=Selector(s,tol=1e-8,maxit=400); all_tabs=S.ones+tabs
        pub_all=s.publish(s.table(dtr),all_tabs,b=5)
        q=s.ipf(all_tabs,s.naive_targets(pub_all),len(dtr),iters=250); q=q/q.sum()
        rows.append(dict(data=name,rep=rep,kind="rounded_only",changed=set(label_first(s,q,3))!=base))
    print(name,"done",flush=True)
out=pd.DataFrame(rows);Path(args.out_dir).mkdir(parents=True,exist_ok=True)
out.to_csv(Path(args.out_dir)/"e30_selection_stability.csv",index=False)
print(out.groupby("kind").changed.mean().round(3).to_string())
print(out.groupby(["data","kind"]).changed.mean().unstack().round(3).to_string())
