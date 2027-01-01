"""E15 - private table selection within the same epsilon (companion to E14).

E14's non-adaptive rules selected tables for free while the AIM-style release
paid for selection. Here selection itself is differentially private, via a
two-stage Gaussian release with exact zCDP accounting (delta = 1e-6):
  stage 1 (25% of rho): jointly measure a candidate set of margins;
  select tables from the noisy margins only (post-processing);
  stage 2 (75% of rho): jointly measure one-way totals + the selected tables.
  - label_first_private: stage 1 measures all outcome x feature tables;
    rank features by MI computed from the noisy margins, take top 3.
  - cond_greedy_private: stage 1 measures all two-way tables, IPF-fits a proxy
    joint, and runs conditional-KL greedy selection against that proxy.
Compare with E14's label_first / cond_greedy (free selection) and aim_yx
(adaptive, pays for selection) at the same total epsilon in {1, 4, 8}.
Output: results/e25_dp_greedy_yx_proxy.csv
"""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

from aggsyn import Selector, TableSpace, datasets
from aggsyn.cli import make_parser, setup
from aggsyn.metrics import mutual_information

args = setup(make_parser(__doc__, default_reps=15).parse_args())
EPSILONS = [1.0, 4.0, 8.0]
DELTA = 1e-6
import os
STAGE1_SHARE = float(os.environ.get("STAGE1_SHARE","0.25"))


def rho_of_eps(eps, delta=DELTA):
    a = np.sqrt(np.log(1.0 / delta))
    return float((np.sqrt(a * a + eps) - a) ** 2)


def clean_q(q):
    q = np.maximum(np.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    return q / q.sum() if q.sum() > 0 else np.full(q.shape, 1.0 / q.size)


def measure(space, t, tabs, rho, rng):
    """Joint Gaussian measurement; returns clipped noisy margins (list)."""
    sigma = np.sqrt(len(tabs) / (2.0 * rho))
    return [np.maximum(space.marg(t, ax) + rng.normal(0, sigma, size=space.marg(t, ax).shape), 0.0)
            for ax in tabs]


def fit(space, tabs, targets, N):
    return clean_q(space.ipf(tabs, np.concatenate([x.ravel() for x in targets]), N, iters=250))


def mi_from_margin(m):
    p = m / m.sum() if m.sum() > 0 else np.full(m.shape, 1.0 / m.size)
    a, b = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    mask = p > 0
    return float((p[mask] * np.log(p[mask] / (a * b)[mask])).sum())


def lr_auc(space, syn, dte):
    if len(set(syn.y.values)) < 2:
        return 0.5
    prob = LogisticRegression(max_iter=3000).fit(
        space.feats(syn), syn.y.values).predict_proba(space.feats(dte))[:, 1]
    return roc_auc_score(dte.y.values, prob)


rows = []
for name in args.datasets:
    if name == "census":
        continue
    d = datasets.load(name, args.data_dir)
    s = TableSpace(d)
    S = Selector(s, tol=1e-8, maxit=400)
    L, ntr = s.L, datasets.TRAIN_SIZES[name]
    pairs = list(itertools.combinations(range(s.K), 2))
    yx = [(i, L) for i in range(L)]
    for rep in range(args.reps):
        S.clear()
        rng = np.random.default_rng(20_000 + rep)
        tr, te = next(StratifiedShuffleSplit(
            1, train_size=ntr, test_size=min(3000, len(d) - ntr),
            random_state=rep).split(d, d.y))
        dtr = d.iloc[tr].reset_index(drop=True)
        dte = d.iloc[te].reset_index(drop=True)
        N = len(dtr)
        t = s.table(dtr)
        ref = lr_auc(s, dtr, dte)
        rows.append(dict(data=name, rep=rep, strategy="real_train", eps=np.nan,
                         auc_direct=np.nan, auc_lr=ref))
        for eps in EPSILONS:
            rho = rho_of_eps(eps)
            rho1, rho2 = STAGE1_SHARE * rho, (1 - STAGE1_SHARE) * rho
            # label-first, private selection
            noisy_yx = measure(s, t, yx, rho1, rng)
            order = sorted(range(L), key=lambda i: -mi_from_margin(noisy_yx[i]))
            sel = [(i, L) for i in order[:3]]
            q = fit(s, S.ones + sel, measure(s, t, S.ones + sel, rho2, rng), N)
            syn = s.trs(q, N, rng)
            pos = q[..., 1] / np.maximum(q.sum(-1), 1e-300)
            rows.append(dict(data=name, rep=rep, strategy="label_first_private", eps=eps,
                             auc_direct=roc_auc_score(dte.y.values, pos[tuple(dte[c].values for c in s.cols[:-1])]),
                             auc_lr=lr_auc(s, syn, dte)))
            # conditional-KL greedy, private selection via YX-only proxy (same stage-1 cost as label-first)
            tabs1 = S.ones + yx
            proxy = fit(s, tabs1, measure(s, t, tabs1, rho1, rng), N)
            S.clear()
            sel = S.greedy(proxy, 3, "cond")
            q = fit(s, S.ones + list(sel), measure(s, t, S.ones + list(sel), rho2, rng), N)
            syn = s.trs(q, N, rng)
            pos = q[..., 1] / np.maximum(q.sum(-1), 1e-300)
            rows.append(dict(data=name, rep=rep, strategy="cond_greedy_private_yx", eps=eps,
                             auc_direct=roc_auc_score(dte.y.values, pos[tuple(dte[c].values for c in s.cols[:-1])]),
                             auc_lr=lr_auc(s, syn, dte)))
        print(name, "rep", rep, flush=True)

r = pd.DataFrame(rows)
r.to_csv(Path(args.out_dir) / "e25_dp_greedy_yx_proxy.csv", index=False)
ref = r[r.strategy == "real_train"].groupby("data").auc_lr.mean()
x = r[r.strategy != "real_train"].copy()
x["lr_loss"] = x.data.map(ref) - x.auc_lr
x["direct_loss"] = x.data.map(ref) - x.auc_direct
print(x.groupby(["eps", "strategy"])[["lr_loss", "direct_loss"]].mean().round(3).to_string())
