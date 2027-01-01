"""E28 - differencing: are suppressed cells recoverable from the published release?
For k=3 label-first and hedged m=2 releases, LP bounds on each suppressed cell's
true count given all published cells as rounding intervals [r-2,r+2], suppressed
cells in [0,4], one-way totals likewise, joint cells >= 0."""
import sys,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from scipy.optimize import linprog
from scipy import sparse
from sklearn.model_selection import StratifiedShuffleSplit
from aggsyn import Selector,TableSpace,datasets,label_first
from aggsyn.cli import make_parser,setup
args=setup(make_parser(__doc__,default_reps=15).parse_args()); rows=[]
for name in args.datasets:
    if name=="census": continue
    d=datasets.load(name,args.data_dir); s=TableSpace(d); ntr=datasets.TRAIN_SIZES[name]; L=s.L
    dims=s.dims; nvar=int(np.prod(dims))
    grids=np.indices(dims).reshape(s.K,-1)
    def margin_rows(ax):
        # dict cell tuple -> var indices
        from collections import defaultdict
        m=defaultdict(list)
        keys=list(zip(*[grids[a] for a in ax]))
        for i,k in enumerate(keys): m[k].append(i)
        return m
    for rep in range(args.reps):
        tr,te=next(StratifiedShuffleSplit(1,train_size=ntr,test_size=min(3000,len(d)-ntr),random_state=rep).split(d,d.y))
        dtr=d.iloc[tr]; p=s.table(dtr)/len(dtr); S=Selector(s,tol=1e-8,maxit=400)
        lf=label_first(s,p,L)
        # hedged m=2: 2 YX + best XX by MI
        from aggsyn.metrics import mutual_information
        xx=[(i,j) for i,j in itertools.combinations(range(L),2)]
        best_xx=max(xx,key=lambda ax: mutual_information(s,p,ax[0],ax[1]))
        for nm,sel in {"label_first":lf[:3],"hedged_m2":lf[:2]+[best_xx]}.items():
            tabs=S.ones+list(sel); pub=s.publish(s.table(dtr),tabs,b=5)
            A=[];lo=[];hi=[];supp=[]
            for ax,(r,sup) in zip(tabs,pub):
                m=margin_rows(ax)
                for cell,idxs in m.items():
                    row=np.zeros(nvar);row[idxs]=1;A.append(row)
                    if sup[cell]: lo.append(0);hi.append(4);supp.append((ax,cell,row))
                    else: lo.append(max(r[cell]-2,0));hi.append(r[cell]+2)
            A=np.array(A);lo=np.array(lo,float);hi=np.array(hi,float)
            # constraints lo<=Ax<=hi as A_ub
            Aub=np.vstack([A,-A]);bub=np.concatenate([hi,-lo])
            for ax,cell,row in supp:
                r1=linprog(row,A_ub=Aub,b_ub=bub,bounds=(0,None),method="highs")
                r2=linprog(-row,A_ub=Aub,b_ub=bub,bounds=(0,None),method="highs")
                if r1.success and r2.success:
                    rows.append(dict(data=name,rep=rep,strategy=nm,table=str(ax),width=(-r2.fun)-r1.fun,lo=r1.fun,hi=-r2.fun))
    print(name,"done",flush=True)
out=pd.DataFrame(rows);Path(args.out_dir).mkdir(parents=True,exist_ok=True)
out.to_csv(Path(args.out_dir)/"e28_differencing.csv",index=False)
print(out.groupby("strategy").width.agg(["count","mean","median",lambda x:(x<0.5).mean(),lambda x:(x<=2).mean()]).round(3).to_string())
