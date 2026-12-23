"""E16 - training-size sweep for the rounded release at k = 3.

The headline experiments train on 454-600 records so that all datasets,
including Lanark (n=567) and Mroz (n=753), share a comparable regime and
rounding/suppression actually bind. This sweep checks that the ordering is
not an artefact of that choice: n_train in {250, 500, 1000, 2000} where the
dataset allows it (test set capped at 3000, at least 200 held out), rounded-
to-5 / suppressed-below-5 release, label-first vs outcome-aware greedy vs
joint-KL greedy vs MI-tree, logistic regression and direct scoring.
Output: results/e16_training_size_sweep.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

from aggsyn import Selector, TableSpace, datasets, label_first, mi_tree
from aggsyn.cli import make_parser, setup

args = setup(make_parser(__doc__, default_reps=15).parse_args())
SIZES = [250, 500, 1000, 2000]


def lr_auc(space, dtr, dte):
    if len(set(dtr.y.values)) < 2:
        return 0.5
    prob = LogisticRegression(max_iter=3000).fit(
        space.feats(dtr), dtr.y.values).predict_proba(space.feats(dte))[:, 1]
    return roc_auc_score(dte.y.values, prob)


rows = []
for name in args.datasets:
    if name == "census":
        continue
    d = datasets.load(name, args.data_dir)
    s = TableSpace(d)
    S = Selector(s, tol=1e-8, maxit=400)
    for ntr in SIZES:
        if ntr + 200 > len(d):
            continue
        for rep in range(args.reps):
            S.clear()
            rng = np.random.default_rng(rep)
            tr, te = next(StratifiedShuffleSplit(
                1, train_size=ntr, test_size=min(3000, len(d) - ntr),
                random_state=rep).split(d, d.y))
            dtr = d.iloc[tr].reset_index(drop=True)
            dte = d.iloc[te].reset_index(drop=True)
            t = s.table(dtr)
            p = t / ntr
            rows.append(dict(data=name, rep=rep, n_train=ntr, strategy="real_train",
                             auc_direct=np.nan, auc_lr=lr_auc(s, dtr, dte)))
            selections = {
                "label_first": label_first(s, p, 3),
                "cond_greedy": S.greedy(p, 3, "cond"),
                "joint_kl_greedy": S.greedy(p, 3, "joint"),
                "mi_tree": mi_tree(s, p, 3),
            }
            for nm, sel in selections.items():
                tabs = S.ones + list(sel)
                pub = s.publish(t, tabs, 5)
                q = s.ipf(tabs, s.naive_targets(pub), ntr, iters=250)
                syn = s.trs(q, ntr, rng)
                pos = q[..., 1] / np.maximum(q.sum(-1), 1e-300)
                rows.append(dict(
                    data=name, rep=rep, n_train=ntr, strategy=nm,
                    auc_direct=roc_auc_score(dte.y.values, pos[tuple(dte[c].values for c in s.cols[:-1])]),
                    auc_lr=lr_auc(s, syn, dte)))
        print(name, ntr, flush=True)

r = pd.DataFrame(rows)
r.to_csv(Path(args.out_dir) / "e16_training_size_sweep.csv", index=False)
ref = r[r.strategy == "real_train"].groupby(["data", "n_train"]).auc_lr.mean()
x = r[r.strategy != "real_train"].copy()
x["lr_loss"] = [ref.loc[(d_, n_)] - a for d_, n_, a in zip(x.data, x.n_train, x.auc_lr)]
print(x.groupby(["n_train", "strategy"]).lr_loss.mean().round(3).to_string())
print(x.groupby(["data", "n_train", "strategy"]).lr_loss.mean().round(3).to_string())
