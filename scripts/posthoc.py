"""Post-hoc (exploratory, not pre-registered) analyses. Writes results/posthoc.json.

1. Per-actor evasion-cost distribution at the joint-path settings and the H4 config.
2. Ablation: drop the sub-second-gap feature (sub1), retrain naive and adversarially trained
   classifiers, and score them against full evasion and the H4 config.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from potlh import evaluate as ev  # noqa: E402
from potlh import features as F  # noqa: E402
from potlh.calib import load_calibration  # noqa: E402
from potlh.sim import with_params  # noqa: E402


def main():
    cal = load_calibration()
    ev.set_pools(cal["train_pool"], cal["test_pool"])
    G = dict(params=with_params(tick_P=cal["tick_P"]))
    R = json.load(open(os.path.join(ROOT, "results", "passive_empirical", "summary.json")))
    h4 = tuple(R["E3"]["h4cfg"])
    out = {"cost_distribution": {}, "ablation_no_sub1": {}}
    teHD = ev.generate(ev.TEST_SEEDS, classes=("H", "D"), **G)
    teU = {}
    for name, lam in (("joint_0.5", (0.5,) * 4), ("joint_1.0", (1.0,) * 4), ("h4cfg", h4)):
        d = ev.generate(ev.TEST_SEEDS, classes=("U",), lam=lam, **G)
        teU[name] = d
        c = d["cost"]
        out["cost_distribution"][name] = dict(
            lam=list(lam), mean=float(c.mean()), median=float(np.median(c)),
            q10=float(np.quantile(c, 0.1)), q90=float(np.quantile(c, 0.9)),
            share_le1=float(np.mean(c <= 1)), share_gt2=float(np.mean(c > 2)),
            ratio_of_totals=None, n=int(len(c)))
    # ratio of total time (aggregate throughput) for the same actors
    base = ev.generate(ev.TEST_SEEDS, classes=("U",), **G)
    for name, d in teU.items():
        tot_ev = np.sum(d["dur"])
        tot_b = np.sum(base["dur"])
        out["cost_distribution"][name]["ratio_of_totals"] = float(tot_ev / tot_b)
    # ablation
    tr = ev.generate(ev.TRAIN_SEEDS, **G)
    trU = ev.generate(ev.TRAIN_SEEDS, classes=("U",), lam_sampler=ev.adv_sampler, salt=1, **G)
    keep = tr["y"] != 2
    Xa = np.vstack([tr["X"][200][keep], trU["X"][200]])
    ya = np.concatenate([tr["y"][keep], trU["y"]])
    for fam in ("F1", "Stack", "Stack-noinbound"):
        orig = F.FAMILIES[fam]
        F.FAMILIES[fam + "-nosub1"] = [f for f in orig if f != "sub1"]
        for f in (fam, fam + "-nosub1"):
            for trn, (X, y) in (("naive", (tr["X"][200], tr["y"])), ("adv", (Xa, ya))):
                m = ev.fit(X, y, f, "gb")
                for name in ("joint_1.0", "h4cfg"):
                    Xt = np.vstack([teHD["X"][200], teU[name]["X"][200]])
                    yt = np.concatenate([teHD["y"], teU[name]["y"]])
                    st = np.concatenate([teHD["seed"], teU[name]["seed"]])
                    out["ablation_no_sub1"][f"{f}|{trn}|{name}"] = ev.boot(
                        ev.auc_u, ev.proba(m, Xt, f), yt, st, B=500)
    json.dump(out, open(os.path.join(ROOT, "results", "posthoc.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
