"""E11 - budget curve under the rounded release, plus stronger baselines.

Extends E06 in three ways:
  1. every rule is evaluated at every budget k = 1..6 (prefixes of one ordering
     per split), not only k = 3, under the same rounded-to-5 / suppressed-below-5
     release and IPF + truncate-replicate-sample reconstruction;
  2. stronger baselines a sceptic would propose: conditional-MI greedy feature
     selection (Fleuret-style), univariate-AUC ranking, a label-first-then-greedy
     hybrid, and an exhaustive oracle minimising conditional KL at k = 3;
  3. extra metrics and budget accounting: direct-score log-loss/Brier, number of
     outcome x feature tables chosen, published cells, and exact small cells (1-4)
     in the selected tables, so utility can be plotted against disclosure-relevant
     budgets rather than table count alone.

XGBoost is evaluated at k = 3 only (secondary classifier); logistic regression
and direct scoring at every k. Splits/seeds match E06 (seed = rep).
Output: results/e11_budget_and_baselines.csv
"""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

from aggsyn import Selector, TableSpace, datasets, label_first, mi_tree, random_pairs
from aggsyn.cli import make_parser, setup
from aggsyn.metrics import entropy, mutual_information

args = setup(make_parser(__doc__, default_reps=15).parse_args())
KMAX = 6
EPS = 1e-6


def cond_mi_order(space, p):
    """Greedy conditional-MI feature selection; returns Y x feature tables in order."""
    L, chosen, rest = space.L, [], list(range(space.L))
    while rest:
        def cmi(j):
            # I(Y ; Xj | X_chosen) via entropies of the relevant margins
            def h(axes):
                return entropy(space.marg(p, tuple(sorted(axes))).ravel()) if axes else 0.0
            return h(chosen + [j]) + h(chosen + [L]) - h(chosen) - h(chosen + [j, L])
        j = max(rest, key=cmi)
        chosen.append(j)
        rest.remove(j)
    return [(j, L) for j in chosen]


def univariate_auc_order(space, dtr):
    """Rank features by in-sample AUC of the per-category outcome rate."""
    L, scores = space.L, {}
    y = dtr.y.values
    for i, c in enumerate(space.cols[:-1]):
        rate = dtr.groupby(c).y.transform("mean").values
        scores[i] = roc_auc_score(y, rate) if len(set(rate)) > 1 else 0.5
    order = sorted(scores, key=lambda i: -scores[i])
    return [(i, L) for i in order]


def fill_order(space, p, head):
    """Append remaining pairs by mutual information so any k can be served."""
    pairs = list(itertools.combinations(range(space.K), 2))
    rest = [e for e in sorted(pairs, key=lambda e: -mutual_information(space, p, *e)) if e not in head]
    return list(head) + rest


def hybrid_order(space, p, selector, n_label=2):
    """Label-first for the first n_label tables, then conditional-KL greedy."""
    sel = label_first(space, p, n_label)
    while len(sel) < KMAX:
        cand = [pr for pr in selector.pairs if pr not in sel]
        sel.append(min(cand, key=lambda pr: selector.loss(p, sel + [pr], "cond")))
    return fill_order(space, p, sel)


def oracle_k3(space, p, selector):
    """Exhaustive conditional-KL optimum over all 3-table sets."""
    return list(min(itertools.combinations(selector.pairs, 3),
                    key=lambda sel: selector.loss(p, list(sel), "cond")))


def lr_probs(Xtr, ytr, Xte):
    if len(set(ytr)) < 2:
        return np.full(len(Xte), 0.5)
    return LogisticRegression(max_iter=3000).fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def xgb_probs(Xtr, ytr, Xte):
    if len(set(ytr)) < 2:
        return np.full(len(Xte), 0.5)
    m = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                          verbosity=0, n_jobs=1).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def metrics(y, prob):
    prob = np.clip(prob, EPS, 1 - EPS)
    return dict(auc=roc_auc_score(y, prob), logloss=log_loss(y, prob),
                brier=float(np.mean((prob - y) ** 2)))


rows = []
for name in args.datasets:
    if name == "census":
        continue
    d = datasets.load(name, args.data_dir)
    s = TableSpace(d)
    S = Selector(s, tol=1e-8, maxit=400)
    L, ntr = s.L, datasets.TRAIN_SIZES[name]
    for rep in range(args.reps):
        S.clear()
        rng = np.random.default_rng(rep)
        tr, te = next(StratifiedShuffleSplit(
            1, train_size=ntr, test_size=min(3000, len(d) - ntr),
            random_state=rep).split(d, d.y))
        dtr = d.iloc[tr].reset_index(drop=True)
        dte = d.iloc[te].reset_index(drop=True)
        N = len(dtr)
        t = s.table(dtr)
        p = t / N
        Xte, yte, Xtr = s.feats(dte), dte.y.values, s.feats(dtr)

        ref = metrics(yte, lr_probs(Xtr, dtr.y.values, Xte))
        ref_x = metrics(yte, xgb_probs(Xtr, dtr.y.values, Xte))
        rows.append(dict(data=name, rep=rep, strategy="real_train", k=0,
                         auc_lr=ref["auc"], logloss_lr=ref["logloss"], brier_lr=ref["brier"],
                         auc_xgb=ref_x["auc"], auc_direct=np.nan, logloss_direct=np.nan,
                         brier_direct=np.nan, n_yx=np.nan, cells=np.nan,
                         small_cells=np.nan, tables=""))

        orders = {
            "label_first": label_first(s, p, KMAX),
            "cond_greedy": fill_order(s, p, S.greedy(p, KMAX, "cond")),
            "joint_kl_greedy": fill_order(s, p, S.greedy(p, KMAX, "joint")),
            "mi_tree": mi_tree(s, p, KMAX),
            "random": fill_order(s, p, random_pairs(s, KMAX, rng)),
            "cond_mi": fill_order(s, p, cond_mi_order(s, p)),
            "univariate_auc": fill_order(s, p, univariate_auc_order(s, dtr)),
            "hybrid_label2_greedy": hybrid_order(s, p, S),
        }
        configs = [(nm, k, order[:k]) for nm, order in orders.items()
                   for k in range(1, KMAX + 1)]
        configs.append(("oracle_cond", 3, oracle_k3(s, p, S)))

        for nm, k, sel in configs:
            tabs = S.ones + list(sel)
            pub = s.publish(t, tabs, 5)
            q = s.ipf(tabs, s.naive_targets(pub), N, iters=250)
            syn = s.trs(q, N, rng)
            pos = q[..., 1] / np.maximum(q.sum(-1), 1e-300)
            direct = pos[tuple(dte[c].values for c in s.cols[:-1])]
            m_lr = metrics(yte, lr_probs(s.feats(syn), syn.y.values, Xte))
            m_di = metrics(yte, direct)
            auc_x = (metrics(yte, xgb_probs(s.feats(syn), syn.y.values, Xte))["auc"]
                     if k == 3 else np.nan)
            cells = int(sum(int(np.prod([s.dims[i] for i in ax])) for ax in sel))
            small = int(sum(int(((s.marg(t, ax) >= 1) & (s.marg(t, ax) <= 4)).sum())
                            for ax in sel))
            rows.append(dict(
                data=name, rep=rep, strategy=nm, k=k,
                auc_lr=m_lr["auc"], logloss_lr=m_lr["logloss"], brier_lr=m_lr["brier"],
                auc_xgb=auc_x, auc_direct=m_di["auc"],
                logloss_direct=m_di["logloss"], brier_direct=m_di["brier"],
                n_yx=int(sum(1 for ax in sel if L in ax)), cells=cells,
                small_cells=small,
                tables=";".join(f"{s.cols[a]}x{s.cols[b]}" for a, b in sel)))
        print(name, "rep", rep, flush=True)

r = pd.DataFrame(rows)
r.to_csv(Path(args.out_dir) / "e11_budget_and_baselines.csv", index=False)
ref = r[r.strategy == "real_train"].groupby("data")[["auc_lr", "auc_xgb"]].mean()
x = r[r.strategy != "real_train"].copy()
x["lr_loss"] = x.data.map(ref.auc_lr) - x.auc_lr
x["direct_loss"] = x.data.map(ref.auc_lr) - x.auc_direct
print(x.groupby(["strategy", "k"])[["lr_loss", "direct_loss", "n_yx", "cells",
                                    "small_cells"]].mean().round(3).to_string())
