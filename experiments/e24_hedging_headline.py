"""E24 - hedged allocation under headline protocol (LR on synthetic sample),
with published-cell / exact-small-cell costs and 5 synthetic draws per split
to separate Monte Carlo (draw) variance from split variance.
k=6: four six-feature datasets (Mroz excluded, m=6 undefined), m=0..6.
k=3: all five datasets, m=0..3. 15 splits/dataset, seeds match E11/E18.
Reference: LR trained on real training split (headline protocol).
"""
import sys, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from aggsyn import Selector, TableSpace, datasets, label_first
from aggsyn.cli import make_parser, setup

args = setup(make_parser(__doc__, default_reps=15).parse_args())
DRAWS = 5
rows = []
for name in args.datasets:
    if name == "census":
        continue
    d = datasets.load(name, args.data_dir); s = TableSpace(d); L = s.L
    ntr = datasets.TRAIN_SIZES[name]
    for rep in range(args.reps):
        tr, te = next(StratifiedShuffleSplit(1, train_size=ntr,
                      test_size=min(3000, len(d)-ntr), random_state=rep).split(d, d.y))
        dtr, dte = d.iloc[tr].reset_index(drop=True), d.iloc[te].reset_index(drop=True)
        N = len(dtr); t = s.table(dtr); p = t / N
        S = Selector(s, tol=1e-8, maxit=400)
        Xte, yte = s.feats(dte), dte.y.values
        ref = roc_auc_score(yte, LogisticRegression(max_iter=3000)
                            .fit(s.feats(dtr), dtr.y.values).predict_proba(Xte)[:, 1])
        y_order = [x for x in label_first(s, p, L) if L in x]
        def mi_pair(ax):
            m = s.marg(p, ax); m = m / m.sum()
            a, b = m.sum(1, keepdims=True), m.sum(0, keepdims=True); nz = m > 0
            return float((m[nz] * np.log(m[nz] / (a @ b)[nz])).sum())
        ff_order = sorted(itertools.combinations(range(L), 2), key=mi_pair, reverse=True)
        for k in [3, 6]:
            if k == 6 and name == "mroz":
                continue
            for m in range(k + 1):
                sel = y_order[:m] + ff_order[:k-m]
                tabs = S.ones + list(sel)
                pub = s.publish(t, tabs, b=5)
                q = s.ipf(tabs, s.naive_targets(pub), N, iters=250); q = q / q.sum()
                cells = int(sum(int(np.prod([s.dims[i] for i in ax])) for ax in sel))
                small = int(sum(int(((s.marg(t, ax) >= 1) & (s.marg(t, ax) <= 4)).sum()) for ax in sel))
                for draw in range(DRAWS):
                    rng = np.random.default_rng(10000 * rep + 100 * k + 10 * m + draw)
                    syn = s.trs(q, N, rng)
                    auc = roc_auc_score(yte, LogisticRegression(max_iter=3000)
                                        .fit(s.feats(syn), syn.y.values).predict_proba(Xte)[:, 1])
                    rows.append(dict(data=name, rep=rep, k=k, m_y=m, draw=draw,
                                     ref_auc=ref, auc_lr=auc, lr_loss=ref-auc,
                                     cells=cells, small_cells=small))
    print(name, "done", flush=True)
out = pd.DataFrame(rows); Path(args.out_dir).mkdir(parents=True, exist_ok=True)
out.to_csv(Path(args.out_dir) / "e24_hedging_headline.csv", index=False)
# split-level means (average draws), then across splits/datasets
sp = out.groupby(["data", "rep", "k", "m_y"]).agg(
    lr_loss=("lr_loss", "mean"), draw_sd=("lr_loss", "std"),
    cells=("cells", "first"), small_cells=("small_cells", "first"),
    ref_auc=("ref_auc", "first")).reset_index()
print(sp.groupby(["k", "m_y"]).agg(
    lr_loss=("lr_loss", "mean"), split_sd=("lr_loss", "std"),
    draw_sd=("draw_sd", "mean"), cells=("cells", "mean"),
    small=("small_cells", "mean"), ref=("ref_auc", "mean"),
    n=("lr_loss", "size")).round(4).to_string())
print(sp.groupby(["data", "k", "m_y"])["lr_loss"].mean().round(3).to_string())
