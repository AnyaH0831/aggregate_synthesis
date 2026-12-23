"""E13 - does the AUC-regret certificate survive finite-sample estimation?

The certificate in the paper is computed under a known reference joint p, which
raises the question of why not compute exact regret instead. This script checks
the practically relevant version: the data holder computes the certificate from
the TRAINING empirical joint p_train (n ~ 500, exact margins of the selected
k = 3 tables), while regret is evaluated under the held-out test empirical joint
and under the full-data joint. If the plug-in certificate usually covers
held-out regret, it is a usable pre-release diagnostic; the coverage rate and
slack quantify how much estimation error matters. Splits match E06/E11.
Output: results/e13_certificate_finite_sample.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from aggsyn import Selector, TableSpace, datasets, label_first, population_certificate
from aggsyn.cli import make_parser, setup

args = setup(make_parser(__doc__, default_reps=15).parse_args())
rows = []
for name in args.datasets:
    if name == "census":
        continue
    d = datasets.load(name, args.data_dir)
    s = TableSpace(d)
    S = Selector(s, tol=1e-8, maxit=400)
    ntr = datasets.TRAIN_SIZES[name]
    p_full = s.table(d) / len(d)
    for rep in range(args.reps):
        S.clear()
        tr, te = next(StratifiedShuffleSplit(
            1, train_size=ntr, test_size=min(3000, len(d) - ntr),
            random_state=rep).split(d, d.y))
        dtr = d.iloc[tr].reset_index(drop=True)
        dte = d.iloc[te].reset_index(drop=True)
        p_tr = s.table(dtr) / len(dtr)
        p_te = s.table(dte) / len(dte)
        for nm, sel in [("label_first", label_first(s, p_tr, 3)),
                        ("cond_greedy", S.greedy(p_tr, 3, "cond"))]:
            q = S.fit(p_tr, S.ones + list(sel))
            cert_tr = population_certificate(s, p_tr, q)
            regret_te = population_certificate(s, p_te, q)["regret"]
            regret_full = population_certificate(s, p_full, q)["regret"]
            rows.append(dict(
                data=name, rep=rep, strategy=nm,
                certificate_train=cert_tr["certificate"],
                regret_train=cert_tr["regret"],
                regret_test=regret_te, regret_full=regret_full,
                bound_tv_train=cert_tr["bound_tv"],
                covers_test=bool(cert_tr["certificate"] >= regret_te),
                covers_full=bool(cert_tr["certificate"] >= regret_full)))
        print(name, "rep", rep, flush=True)

r = pd.DataFrame(rows)
r.to_csv(Path(args.out_dir) / "e13_certificate_finite_sample.csv", index=False)
print(r.groupby("strategy").agg(
    certificate=("certificate_train", "mean"), regret_train=("regret_train", "mean"),
    regret_test=("regret_test", "mean"), regret_full=("regret_full", "mean"),
    covers_test=("covers_test", "mean"), covers_full=("covers_full", "mean")).round(3))
