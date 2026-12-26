"""E21 - Adult dimensionality crossover: ranking vs conditional-MI vs forward search
as candidate feature count grows (6/10/14 raw Adult variables, categorical as-is,
rounded Y-by-feature tables, naive-Bayes direct scoring, n_train=2000, k=3)."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from aggsyn.cli import make_parser,setup
args=setup(make_parser(__doc__,default_reps=15).parse_args())
cols=["age","workclass","fnlwgt","education","education_num","marital","occupation","relationship","race","sex","capital_gain","capital_loss","hours","native_country","income"]
d=pd.read_csv(Path(args.data_dir)/"adult-all.csv",header=None,names=cols)
d=d[(d.workclass!="?")&(d.occupation!="?")&(d.native_country!="?")]
y=(d.income.str.strip()==">50K").astype(int).values
# encode: numeric binarised at median later; categorical codes
feat_cols=cols[:-1]
X=np.zeros((len(d),len(feat_cols)),dtype=int); cards=[]
for j,c in enumerate(feat_cols):
    if d[c].dtype.kind in "if":
        X[:,j]=(d[c]>d[c].median()).astype(int); cards.append(2)
    else:
        codes,_=pd.factorize(d[c]); X[:,j]=codes; cards.append(codes.max()+1)
def nb(Xtr,ytr,Xte,feats):
    logp=np.zeros((len(Xte),2))
    for yv in [0,1]:
        n=(ytr==yv).sum(); logp[:,yv]+=np.log(n/len(ytr))
        for j in feats:
            for v in range(cards[j]):
                c=((ytr==yv)&(Xtr[:,j]==v)).sum()
                c=int(np.round(c/5)*5) if c>=5 else 2
                # denominator approx from rounded total
                logp[:,yv]+=np.where(Xte[:,j]==v,np.log((c+1)/(n+cards[j])),0)
    return logp[:,1]-logp[:,0]
def mi(X,y,j):
    m=np.zeros((cards[j],2))
    for v in range(cards[j]):
        for b in [0,1]: m[v,b]=((X[:,j]==v)&(y==b)).mean()
    pa,pb=m.sum(1,keepdims=True),m.sum(0,keepdims=True); nz=m>0
    return float((m[nz]*np.log(m[nz]/(pa@pb)[nz])).sum())
rows=[]
for D in [6,10,14]:
    # candidate pool: first D by full-data MI (fixed pool, selection on train)
    pool=sorted(range(len(feat_cols)),key=lambda j:-mi(X,y,j))[:D]
    for rep in range(args.reps):
        tr,te=next(StratifiedShuffleSplit(1,train_size=2000,test_size=3000,random_state=rep).split(X,y))
        Xtr,Xte,ytr,yte=X[tr],X[te],y[tr],y[te]
        label=sorted(pool,key=lambda j:-mi(Xtr,ytr,j))
        def H(cs):
            if not cs: return 0.0
            keys=np.zeros(len(ytr),dtype=np.int64)
            for c in cs: keys=keys*20+(Xtr[:,c] if c>=0 else ytr)
            _,cnt=np.unique(keys,return_counts=True); p=cnt/cnt.sum(); return float(-(p*np.log(p)).sum())
        chosen=[];rest=list(pool)
        while len(chosen)<3:
            j=max(rest,key=lambda j:H(chosen+[j])+H(chosen+[-1])-H(chosen)-H(chosen+[j,-1]));chosen.append(j);rest.remove(j)
        cmi=chosen; chosen=[];rest=list(pool)
        while len(chosen)<3:
            j=max(rest,key=lambda j:roc_auc_score(ytr,nb(Xtr,ytr,Xtr,chosen+[j])));chosen.append(j);rest.remove(j)
        ref=roc_auc_score(yte,nb(Xtr,ytr,Xte,pool))
        for nm,order in [("label_first",label),("cond_mi",cmi),("forward",chosen)]:
            rows.append(dict(D=D,rep=rep,strategy=nm,ref=ref,auc=roc_auc_score(yte,nb(Xtr,ytr,Xte,order[:3]))))
    print(D,"done",flush=True)
out=pd.DataFrame(rows);out["loss"]=out.ref-out.auc
Path(args.out_dir).mkdir(parents=True,exist_ok=True);out.to_csv(Path(args.out_dir)/"e21_adult_crossover.csv",index=False)
print(out.groupby(["D","strategy"]).loss.mean().unstack().round(3).to_string())
