"""E12 - subgroup-rate identification bounds for the k = 3 sets the paper recommends.

E05 bounds subgroup rates under all outcome x feature tables (S2) and all pairs
(S3). This script computes the same bounds for the actual 3-table releases:
label-first, outcome-aware greedy, joint-KL greedy and MI-tree (exact margins,
full-data empirical joint), plus label-first under the rounded-to-5 /
suppressed-below-5 release scaled to N = 500. Subgroups match E05's sampling
(two-feature subgroups covering >= 2% of the population, 24 per dataset, seed 0).
Output: results/e12_subgroup_bounds_k3.csv
"""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from aggsyn import Selector, TableSpace, datasets, label_first, mi_tree, subgroup_rate_bounds
from aggsyn.cli import make_parser, setup

args = setup(make_parser(__doc__).parse_args())
N = 500
rows = []
for name in args.datasets:
    if name == "census":
        continue
    d = datasets.load(name, args.data_dir)
    s = TableSpace(d)
    S = Selector(s, tol=1e-10, maxit=1500)
    t = s.table(d)
    p = t / t.sum()
    L, base = s.L, p[..., 1].sum()
    rng = np.random.default_rng(0)
    cand = []
    for i, j in itertools.combinations(range(L), 2):
        for a in range(s.dims[i]):
            for b in range(s.dims[j]):
                m = (s.idx[i] == a) & (s.idx[j] == b)
                sz = p.ravel()[m].sum()
                if sz >= 0.02 and p.ravel()[m & (s.idx[L] == 1)].sum() > 0:
                    cand.append((i, j, a, b, sz))
    pick = [cand[k] for k in rng.choice(len(cand), min(24, len(cand)), replace=False)]

    scenarios = {
        "label_first_k3": S.ones + label_first(s, p, 3),
        "cond_greedy_k3": S.ones + S.greedy(p, 3, "cond"),
        "joint_kl_k3": S.ones + S.greedy(p, 3, "joint"),
        "mi_tree_k3": S.ones + mi_tree(s, p, 3),
        "all_yx": s.tabs("S2"),
    }
    for sc, tabs in scenarios.items():
        lo = hi = s.flat_margins(p, tabs)
        q = S.fit(p, tabs).ravel()
        for (i, j, a, b, sz) in pick:
            mask = (s.idx[i] == a) & (s.idx[j] == b)
            rlo, rhi = subgroup_rate_bounds(s, tabs, lo, hi, mask)
            true = p.ravel()[mask & (s.idx[L] == 1)].sum() / sz
            est = q[mask & (s.idx[L] == 1)].sum() / q[mask].sum()
            rows.append(dict(data=name, scen=sc, sub=f"{i},{j},{a},{b}", size=sz,
                             true=true, lo=rlo, hi=rhi, width=rhi - rlo,
                             maxent=est, base=base,
                             inside=bool(rlo - 1e-7 <= true <= rhi + 1e-7)))
        print(name, sc, flush=True)

    # label-first k=3 under the rounded release (scaled to N=500, as in E05's S3r)
    tabs = scenarios["label_first_k3"]
    pub = s.publish(p * N, tabs, 5)
    lo, hi = s.intervals(pub, 5)
    lo, hi = lo / N, hi / N
    q = S.fit(p, tabs).ravel()
    for (i, j, a, b, sz) in pick:
        mask = (s.idx[i] == a) & (s.idx[j] == b)
        rlo, rhi = subgroup_rate_bounds(s, tabs, lo, hi, mask)
        true = p.ravel()[mask & (s.idx[L] == 1)].sum() / sz
        est = q[mask & (s.idx[L] == 1)].sum() / q[mask].sum()
        rows.append(dict(data=name, scen="label_first_k3_rounded5",
                         sub=f"{i},{j},{a},{b}", size=sz, true=true, lo=rlo, hi=rhi,
                         width=rhi - rlo, maxent=est, base=base,
                         inside=bool(rlo - 1e-7 <= true <= rhi + 1e-7)))
    print(name, "label_first_k3_rounded5", flush=True)

r = pd.DataFrame(rows)
r.to_csv(Path(args.out_dir) / "e12_subgroup_bounds_k3.csv", index=False)
r["err"] = (r.maxent - r.true).abs()
r["certified"] = (r.lo > r.base) | (r.hi < r.base)
print("truth inside bounds in all cases:", bool(r.inside.all()), f"({len(r)} cases)")
print(r.groupby("scen").agg(width_mean=("width", "mean"), width_med=("width", "median"),
                            err=("err", "mean"), certified=("certified", "mean")).round(3))
