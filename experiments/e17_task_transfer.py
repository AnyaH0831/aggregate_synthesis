"""E17 - task transfer: tables selected for outcome Y, analyst predicts Z.

Agency selects k=3 tables for the known task Y (rounded release as in E06/E11);
a later analyst wants to predict a different binary target Z (a feature,
binarised as its most common category vs the rest, chosen per dataset as the
feature whose split prevalence is closest to 0.4) from the same release.
Compares Y-selected outcome-first rules, task-agnostic rules, and label-first
selection for Z itself (task-matched ceiling). LR on synthetic rows + direct
scoring, 15 splits, seeds match E06.
Output: results/e17_task_transfer.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from aggsyn import Selector, TableSpace, datasets, label_first, mi_tree
from aggsyn.cli import make_parser, setup
from aggsyn.metrics import mutual_information

args = setup(make_parser(__doc__, default_reps=15).parse_args())
import os
K = int(os.environ.get("K", "3"))
rows = []
for name in args.datasets:
    d = datasets.load(name, args.data_dir)
    space = TableSpace(d); L = space.L
    # choose Z feature
    best = None
    for i, c in enumerate(space.cols[:-1]):
        vc = d[c].value_counts(normalize=True)
        prev = vc.iloc[0]
        if best is None or abs(prev - 0.4) < best[0]:
            best = (abs(prev - 0.4), i, vc.index[0], prev)
    _, zi, zval, zprev = best
    print(name, "Z =", space.cols[zi], "==", zval, "prev", round(zprev, 3), flush=True)
    z_all = (d[space.cols[zi]] == zval).astype(int).values
    ntr = datasets.TRAIN_SIZES[name]
    sss = StratifiedShuffleSplit(args.reps, train_size=ntr, test_size=min(3000, len(d) - ntr), random_state=0)
    # NOTE: E06 splits stratify on y with per-rep seed; here one SSS for simplicity of pairing
    for rep, (itr, ite) in enumerate(sss.split(d, d.y)):
        dtr, dte = d.iloc[itr], d.iloc[ite]
        ztr, zte = z_all[itr], z_all[ite]
        if len(np.unique(zte)) < 2: continue
        p = space.table(dtr) / len(dtr)
        S = Selector(space, tol=1e-10, maxit=1500)
        # label-first for Z: rank Z x other-var tables by MI
        others = [j for j in range(L + 1) if j != zi]
        def mi_z(j):
            m = space.marg(p, tuple(sorted((zi, j))))
            m = m / m.sum()
            a, b = m.sum(1, keepdims=True), m.sum(0, keepdims=True)
            nz = m > 0
            return float((m[nz] * np.log(m[nz] / (a @ b)[nz])).sum())
        z_order = [(min(zi, j), max(zi, j)) for j in sorted(others, key=mi_z, reverse=True)]
        sels = {
            "label_first_Y": label_first(space, p, K),
            "cond_greedy_Y": S.greedy(p, K, "cond"),
            "joint_kl": S.greedy(p, K, "joint"),
            "mi_tree": mi_tree(space, p, K),
            "label_first_Z": z_order[:K],
        }
        # real-train reference for Z
        def design(df):
            parts = []
            for j, c in enumerate(space.cols):
                if j == zi: continue
                parts.append(pd.get_dummies(df[c].astype(str), prefix=c))
            return pd.concat(parts, axis=1)
        Xtr, Xte = design(dtr), design(dte)
        Xte = Xte.reindex(columns=Xtr.columns, fill_value=0)
        ref = LogisticRegression(max_iter=3000).fit(Xtr, ztr)
        rows.append(dict(data=name, rep=rep, strategy="real_train_Z", auc_lr=roc_auc_score(zte, ref.predict_proba(Xte)[:, 1]), auc_direct=np.nan))
        for strat, sel in sels.items():
            tabs = S.ones + list(sel)
            pub = space.publish(space.table(dtr), tabs, b=5)
            q = space.ipf(tabs, space.naive_targets(pub), len(dtr), iters=250)
            q = q / q.sum()
            # direct score P(Z=zval | rest) from q
            qa = np.moveaxis(q, zi, 0)  # z axis first
            k = int(zval)
            denom = qa.sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                post = np.where(denom > 0, qa[k] / np.where(denom == 0, 1, denom), zprev)
            # index test rows into post (axes = remaining vars in order)
            idx = []
            for j, c in enumerate(space.cols):
                if j == zi: continue
                idx.append(dte[c].astype(int).values)
            score = post[tuple(idx)]
            auc_d = roc_auc_score(zte, score)
            # LR on synthetic rows
            rng = np.random.default_rng(1000 + rep)
            syn = space.trs(q, len(dtr), rng)
            zsyn = (syn[space.cols[zi]] == zval).astype(int).values
            Xsyn = design(syn).reindex(columns=Xtr.columns, fill_value=0)
            if len(np.unique(zsyn)) < 2:
                auc_lr = np.nan
            else:
                m = LogisticRegression(max_iter=3000).fit(Xsyn, zsyn)
                auc_lr = roc_auc_score(zte, m.predict_proba(Xte)[:, 1])
            rows.append(dict(data=name, rep=rep, strategy=strat, auc_lr=auc_lr, auc_direct=auc_d))
    print(name, "done", flush=True)
out = pd.DataFrame(rows)
Path(args.out_dir).mkdir(parents=True, exist_ok=True)
out.to_csv(Path(args.out_dir) / f"e17_task_transfer_k{K}.csv", index=False)
ref = out[out.strategy == "real_train_Z"].groupby("data").auc_lr.mean()
x = out[out.strategy != "real_train_Z"].copy()
x["lr_loss"] = x.data.map(ref) - x.auc_lr
x["direct_loss"] = x.data.map(ref) - x.auc_direct
print("ref AUC Z:\n", ref.round(3))
print(x.groupby(["data", "strategy"])[["lr_loss", "direct_loss"]].mean().round(3))
print(x.groupby("strategy")[["lr_loss", "direct_loss"]].mean().round(3))
