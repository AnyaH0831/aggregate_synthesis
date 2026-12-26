"""E22 - population transfer: select tables on one subgroup, evaluate on another.
Adult: select on Male, test Female (and vice versa pooled); GSS: select on female=0/1.
k=3 rounded, direct scoring, rules label-first vs cond-greedy vs joint-KL vs MI-tree,
plus selection on target population as ceiling. n_train=500 from source, test 3000 target."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from aggsyn import Selector,TableSpace,datasets,label_first,mi_tree
from aggsyn.cli import make_parser,setup
args=setup(make_parser(__doc__,default_reps=15).parse_args()); rows=[]
# subgroup column index per dataset: adult sex is feature? check cols
for name,subcol in [("adult","sex"),("gss","female")]:
    d=datasets.load(name,args.data_dir); s=TableSpace(d)
    print(name,s.cols,flush=True)
    if subcol not in s.cols: continue
    for src in sorted(d[subcol].unique()):
        tgt=1-src
        dsrc=d[d[subcol]==src]; dtgt=d[d[subcol]==tgt]
        for rep in range(args.reps):
            rng=np.random.default_rng(rep)
            dtr=dsrc.sample(500,random_state=rep); dte=dtgt.sample(min(3000,len(dtgt)),random_state=rep)
            dtr_t=dtgt.sample(500,random_state=100+rep)
            p=s.table(dtr)/len(dtr); pt=s.table(dtr_t)/len(dtr_t); S=Selector(s,tol=1e-8,maxit=400)
            sels={"label_first_src":label_first(s,p,3),"cond_greedy_src":S.greedy(p,3,"cond"),
                  "joint_kl_src":S.greedy(p,3,"joint"),"mi_tree_src":mi_tree(s,p,3),
                  "label_first_tgt":label_first(s,pt,3)}
            # reference: direct score exact target train joint
            def auc_q(q):
                pos=q[...,1]/np.maximum(q.sum(-1),1e-300)
                idx=[dte[c].astype(int).values for c in s.cols[:-1]]
                return roc_auc_score(dte.y.values,pos[tuple(idx)])
            ref=auc_q(pt)
            for nm,sel in sels.items():
                tabs=S.ones+list(sel); pub=s.publish(s.table(dtr),tabs,b=5)
                q=s.ipf(tabs,s.naive_targets(pub),len(dtr),iters=250); q=q/q.sum()
                rows.append(dict(data=name,src=int(src),rep=rep,strategy=nm,ref=ref,auc=auc_q(q)))
    print(name,"done",flush=True)
out=pd.DataFrame(rows);out["loss"]=out.ref-out.auc
Path(args.out_dir).mkdir(parents=True,exist_ok=True);out.to_csv(Path(args.out_dir)/"e22_population_transfer.csv",index=False)
print(out.groupby(["data","strategy"]).loss.mean().unstack().round(3).to_string())
print(out.groupby("strategy").loss.mean().round(3).to_string())
