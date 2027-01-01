"""E19 - higher-dimensional test: does search beat ranking at 20+ features?

Breast cancer (30 features) and digits (64 features), features binarised at the
training median, n_train=500, rounded-to-5 Y-by-feature tables, naive-Bayes
direct scoring from the released margins. Rules: label-first MI ranking,
conditional-MI greedy, univariate-AUC ranking, forward stepwise search
maximising training AUC (a strong search baseline). k in {3,6,10}, 15 splits.
Output: results/e19_highdim.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from aggsyn.cli import make_parser, setup
args=setup(make_parser(__doc__,default_reps=15).parse_args())

def nb_scores(Xtr,ytr,Xte,feats,round5=True):
    # P(xj=1|y) from rounded counts
    logp=np.zeros((len(Xte),2))
    for yv in [0,1]:
        n=(ytr==yv).sum()
        prior=n/len(ytr)
        logp[:,yv]+=np.log(prior)
        for j in feats:
            c=((ytr==yv)&(Xtr[:,j]==1)).sum(); c0=n-c
            if round5:
                c=int(np.round(c/5)*5) if c>=5 else 2
                c0=int(np.round(c0/5)*5) if c0>=5 else 2
            p1=(c+1)/(c+c0+2)
            logp[:,yv]+=np.where(Xte[:,j]==1,np.log(p1),np.log(1-p1))
    return logp[:,1]-logp[:,0]

def mi(X,y,j):
    m=np.zeros((2,2))
    for a in [0,1]:
        for b in [0,1]: m[a,b]=((X[:,j]==a)&(y==b)).mean()
    pa,pb=m.sum(1,keepdims=True),m.sum(0,keepdims=True); nz=m>0
    return float((m[nz]*np.log(m[nz]/(pa@pb)[nz])).sum())

rows=[]
for name,(X,y) in {"breast_cancer":(load_breast_cancer().data,load_breast_cancer().target),
                   "digits":(load_digits().data,(load_digits().target>4).astype(int))}.items():
    print(name,X.shape,y.mean().round(3),flush=True)
    for rep in range(args.reps):
        tr,te=next(StratifiedShuffleSplit(1,train_size=500,test_size=min(3000,len(y)-500),random_state=rep).split(X,y))
        med=np.median(X[tr],axis=0); Xb=(X>med).astype(int)
        Xtr,Xte,ytr,yte=Xb[tr],Xb[te],y[tr],y[te]
        D=X.shape[1]
        label_order=sorted(range(D),key=lambda j:-mi(Xtr,ytr,j))
        auc_order=sorted(range(D),key=lambda j:-abs(roc_auc_score(ytr,Xtr[:,j])-0.5))
        # conditional-MI greedy via entropy
        def H(cols):
            if not cols: return 0.0
            keys=np.zeros(len(ytr),dtype=np.int64)
            for c in cols: keys=keys*2+(Xtr[:,c] if c>=0 else ytr)
            _,cnt=np.unique(keys,return_counts=True); p=cnt/cnt.sum()
            return float(-(p*np.log(p)).sum())
        chosen=[]; rest=list(range(D))
        while rest and len(chosen)<10:
            j=max(rest,key=lambda j:H(chosen+[j])+H(chosen+[-1])-H(chosen)-H(chosen+[j,-1]))
            chosen.append(j); rest.remove(j)
        cmi_order=chosen
        # forward stepwise AUC search (training AUC, exact margins)
        chosen=[]; rest=list(range(D))
        while rest and len(chosen)<10:
            j=max(rest,key=lambda j:roc_auc_score(ytr,nb_scores(Xtr,ytr,Xtr,chosen+[j],round5=False)))
            chosen.append(j); rest.remove(j)
        fwd_order=chosen
        ref=roc_auc_score(yte,nb_scores(Xtr,ytr,Xte,list(range(D)),round5=False))
        rows.append(dict(data=name,rep=rep,k=0,strategy="ref_all_features_exact",auc=ref))
        for strat,order in [("label_first",label_order),("cond_mi",cmi_order),("univariate_auc",auc_order),("forward_search",fwd_order)]:
            for k in [3,6,10]:
                auc=roc_auc_score(yte,nb_scores(Xtr,ytr,Xte,order[:k]))
                rows.append(dict(data=name,rep=rep,k=k,strategy=strat,auc=auc))
out=pd.DataFrame(rows); Path(args.out_dir).mkdir(parents=True,exist_ok=True)
out.to_csv(Path(args.out_dir)/"e19_highdim.csv",index=False)
ref=out[out.strategy=="ref_all_features_exact"].groupby("data").auc.mean()
x=out[out.strategy!="ref_all_features_exact"].copy(); x["loss"]=x.data.map(ref)-x.auc
print("ref",ref.round(3).to_dict())
print(x.groupby(["data","k","strategy"]).loss.mean().unstack().round(3).to_string())
