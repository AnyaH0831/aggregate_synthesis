"""E14 - does outcome-first selection survive differential-privacy noise?

Two DP release styles at the same total privacy budget (zCDP accounting,
delta = 1e-6, epsilon in {1, 4, 8}):

  1. Non-adaptive Gaussian table release: the k = 3 tables chosen by each rule
     (plus one-way totals) are measured jointly. One record changes one cell in
     each of the T tables, so the count vector has L2 sensitivity sqrt(T) and
     Gaussian noise sigma = sqrt(T / (2 rho)) gives rho-zCDP. Selection is
     treated as fixed from public/prior information (the agency knows the task);
     this favours the non-adaptive rules and is stated as a scope limit.
  2. AIM-style adaptive release (after McKenna et al.'s AIM): R rounds of
     report-noisy-max marginal selection (score = L1 margin error of the current
     model, sensitivity 2/n) and Gaussian measurement of the chosen margin,
     with the model refit by IPF to all measurements so far. 10% of rho goes to
     selection, 90% to measurement. Candidates are either all two-way tables
     (aim_all) or only outcome x feature tables (aim_yx, outcome workload).

Analyst reconstruction mirrors E06/E11: clip noisy counts at zero, IPF, direct
scoring and logistic regression on truncate-replicate-sample synthetic rows.
Splits/seeds match E06/E11. Output: results/e14_dp_gaussian_aim.csv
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

from aggsyn import Selector, TableSpace, datasets, label_first, mi_tree, random_pairs
from aggsyn.cli import make_parser, setup

args = setup(make_parser(__doc__, default_reps=15).parse_args())
EPSILONS = [1.0, 4.0, 8.0]
DELTA = 1e-6
ROUNDS = 20
SEL_SHARE = 0.10


def rho_of_eps(eps, delta=DELTA):
    """zCDP rho implying (eps, delta)-DP: eps = rho + 2 sqrt(rho ln(1/delta))."""
    a = np.sqrt(np.log(1.0 / delta))
    return float((np.sqrt(a * a + eps) - a) ** 2)


def lr_auc(Xtr, ytr, Xte, yte):
    if len(set(ytr)) < 2:
        return 0.5
    prob = LogisticRegression(max_iter=3000).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    return roc_auc_score(yte, prob)


def clean_q(q):
    q = np.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)
    q = np.maximum(q, 0.0)
    return q / q.sum() if q.sum() > 0 else np.full(q.shape, 1.0 / q.size)


def evaluate(space, q, syn, dte):
    pos = q[..., 1] / np.maximum(q.sum(-1), 1e-300)
    direct = pos[tuple(dte[c].values for c in space.cols[:-1])]
    return (roc_auc_score(dte.y.values, direct),
            lr_auc(space.feats(syn), syn.y.values, space.feats(dte), dte.y.values))


def gaussian_release(space, t, tabs, rho, rng):
    """Joint Gaussian measurement of all tables in tabs; returns IPF fit q."""
    N = t.sum()
    targets = []
    sigma = np.sqrt(len(tabs) / (2.0 * rho))
    for ax in tabs:
        noisy = space.marg(t, ax) + rng.normal(0, sigma, size=space.marg(t, ax).shape)
        targets.append(np.maximum(noisy, 0.0))
    return space.ipf(tabs, np.concatenate([x.ravel() for x in targets]), N, iters=250)


def aim_release(space, t, candidates, rho, rng, ones):
    """AIM-style adaptive marginal selection + measurement; returns IPF fit q."""
    N = t.sum()
    p = t / N
    rho_sel = SEL_SHARE * rho / ROUNDS
    rho_meas = (1 - SEL_SHARE) * rho / ROUNDS
    sigma_score = (2.0 / N) / np.sqrt(2.0 * rho_sel)     # report-noisy-max, prob units
    sigma_meas = 1.0 / np.sqrt(2.0 * rho_meas)           # one margin, L2 sens. 1 (counts: sqrt2)
    sigma_meas *= np.sqrt(2.0)
    measured_tabs, measured_targets = list(ones), [space.marg(t, ax) * 0 + 0 for ax in ones]
    # one-way totals are measured in round 0 with a small share of the budget:
    # simpler and conservative: treat them as public (agency publishes population totals)
    measured_targets = [space.marg(t, ax).astype(float) for ax in ones]
    q = np.full(space.dims, 1.0 / np.prod(space.dims))
    for _ in range(ROUNDS):
        scores = []
        for ax in candidates:
            err = np.abs(space.marg(p, ax) - space.marg(q, ax)).sum()
            scores.append(err + rng.normal(0, sigma_score))
        ax = candidates[int(np.argmax(scores))]
        noisy = space.marg(t, ax) + rng.normal(0, sigma_meas, size=space.marg(t, ax).shape)
        measured_tabs.append(ax)
        measured_targets.append(np.maximum(noisy, 0.0))
        q = clean_q(space.ipf(measured_tabs, np.concatenate([x.ravel() for x in measured_targets]), N, iters=150))
    return q


rows = []
for name in args.datasets:
    if name == "census":
        continue
    d = datasets.load(name, args.data_dir)
    s = TableSpace(d)
    S = Selector(s, tol=1e-8, maxit=400)
    L, ntr = s.L, datasets.TRAIN_SIZES[name]
    pairs = list(itertools.combinations(range(s.K), 2))
    yx_pairs = [(i, L) for i in range(L)]
    for rep in range(args.reps):
        S.clear()
        rng = np.random.default_rng(10_000 + rep)
        tr, te = next(StratifiedShuffleSplit(
            1, train_size=ntr, test_size=min(3000, len(d) - ntr),
            random_state=rep).split(d, d.y))
        dtr = d.iloc[tr].reset_index(drop=True)
        dte = d.iloc[te].reset_index(drop=True)
        N = len(dtr)
        t = s.table(dtr)
        p = t / N
        ref_auc = lr_auc(s.feats(dtr), dtr.y.values, s.feats(dte), dte.y.values)
        rows.append(dict(data=name, rep=rep, strategy="real_train", eps=np.nan,
                         auc_direct=np.nan, auc_lr=ref_auc))
        selections = {
            "label_first": label_first(s, p, 3),
            "cond_greedy": S.greedy(p, 3, "cond"),
            "joint_kl_greedy": S.greedy(p, 3, "joint"),
            "mi_tree": mi_tree(s, p, 3),
            "random": random_pairs(s, 3, rng),
            "label_first_all_yx": label_first(s, p, L),
        }
        for eps in EPSILONS:
            rho = rho_of_eps(eps)
            for nm, sel in selections.items():
                q = clean_q(gaussian_release(s, t, S.ones + list(sel), rho, rng))
                syn = s.trs(q, N, rng)
                a_dir, a_lr = evaluate(s, q, syn, dte)
                rows.append(dict(data=name, rep=rep, strategy=nm, eps=eps,
                                 auc_direct=a_dir, auc_lr=a_lr))
            for nm, cand in [("aim_all", pairs), ("aim_yx", yx_pairs)]:
                q = clean_q(aim_release(s, t, cand, rho, rng, S.ones))
                syn = s.trs(q, N, rng)
                a_dir, a_lr = evaluate(s, q, syn, dte)
                rows.append(dict(data=name, rep=rep, strategy=nm, eps=eps,
                                 auc_direct=a_dir, auc_lr=a_lr))
        print(name, "rep", rep, flush=True)

r = pd.DataFrame(rows)
r.to_csv(Path(args.out_dir) / "e14_dp_gaussian_aim.csv", index=False)
ref = r[r.strategy == "real_train"].groupby("data").auc_lr.mean()
x = r[r.strategy != "real_train"].copy()
x["lr_loss"] = x.data.map(ref) - x.auc_lr
x["direct_loss"] = x.data.map(ref) - x.auc_direct
print(x.groupby(["eps", "strategy"])[["lr_loss", "direct_loss"]].mean().round(3).to_string())
