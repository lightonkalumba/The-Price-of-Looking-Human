"""Main simulation experiments (E0 baseline, E1 joint path, E2 adaptive adversary,
E3 time-to-attribution). Usage:
    python scripts/run_sim.py --scenario passive --variant empirical [--quick]
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from potlh import evaluate as ev  # noqa: E402
from potlh.calib import load_calibration  # noqa: E402
from potlh.sim import Params, with_params  # noqa: E402

BUDGETS = (1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0)
JOINT = tuple(np.round(np.linspace(0, 1, 11), 2))


def families(scenario):
    fams = ["F1", "F2", "F3", "Stack", "Stack-noinbound"]
    if scenario == "probe":
        fams += ["F3probe", "Stack+probe"]
    return fams


def stack(a, b, n=200):
    return np.vstack([a["X"][n], b["X"][n]]), np.concatenate([a["y"], b["y"]]), \
        np.concatenate([a["seed"], b["seed"]])


def merge(a, b, n):
    return (np.vstack([a["X"][n], b["X"][n]]), np.concatenate([a["y"], b["y"]]),
            np.concatenate([a["seed"], b["seed"]]))


def only(d, cls_ids):
    keep = np.isin(d["y"], cls_ids)
    return dict(X={n: x[keep] for n, x in d["X"].items()}, y=d["y"][keep],
                seed=d["seed"][keep], cost=d["cost"][keep], dur=d["dur"][keep])


def crossing(costs, aucs, thr=0.6):
    """Cost at which the AUC curve first falls to <= thr (linear interp.), or None."""
    for i, a in enumerate(aucs):
        if a <= thr:
            if i == 0:
                return float(costs[0])
            c0, c1, a0, a1 = costs[i - 1], costs[i], aucs[i - 1], aucs[i]
            if a1 == a0:
                return float(c1)
            return float(c0 + (a0 - thr) * (c1 - c0) / (a0 - a1))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="passive", choices=["passive", "probe"])
    ap.add_argument("--variant", default="empirical", choices=["empirical", "tick"])
    ap.add_argument("--set", default="", help="param overrides k=v,k=v (sensitivity)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--sensitivity", action="store_true", help="E1 only, test seeds 2000-2009")
    ap.add_argument("--no-adaptive", action="store_true")
    args = ap.parse_args()
    t_start = time.time()

    cal = load_calibration()
    ev.set_pools(cal["train_pool"], cal["test_pool"])
    kw = {"tick_P": cal["tick_P"]}
    for item in filter(None, args.set.split(",")):
        k, v = item.split("=")
        kw[k] = float(v)
    params = with_params(**kw)
    probes = args.scenario == "probe"
    tag = args.tag or f"{args.scenario}_{args.variant}"
    out_dir = os.path.join(ROOT, "results", tag)
    os.makedirs(out_dir, exist_ok=True)
    fams = families(args.scenario)
    test_seeds = ev.TEST_SEEDS[:10] if args.sensitivity else ev.TEST_SEEDS
    n_list = (200,) if args.sensitivity else ev.N_LIST
    G = dict(variant=args.variant, params=params, probes=probes)
    R = dict(tag=tag, scenario=args.scenario, variant=args.variant,
             params=params.__dict__, families=fams)

    # ---- data ----
    tr = ev.generate(ev.TRAIN_SEEDS, n_list=n_list, **G)
    trU_adv = ev.generate(ev.TRAIN_SEEDS, classes=("U",), lam_sampler=ev.adv_sampler,
                          salt=1, n_list=n_list, **G)
    teHD = ev.generate(test_seeds, classes=("H", "D"), n_list=n_list, **G)
    teU0 = ev.generate(test_seeds, classes=("U",), n_list=n_list, **G)
    trHD = only(tr, [0, 1])

    def train_sets(n):
        Xn, yn = tr["X"][n], tr["y"]
        Xa = np.vstack([trHD["X"][n], trU_adv["X"][n]])
        ya = np.concatenate([trHD["y"], trU_adv["y"]])
        return (Xn, yn), (Xa, ya)

    models = {}
    (Xn, yn), (Xa, ya) = train_sets(200)
    for f in fams:
        for kind in ("gb", "lr"):
            models[(f, kind, "naive")] = ev.fit(Xn, yn, f, kind)
            models[(f, kind, "adv")] = ev.fit(Xa, ya, f, kind)

    # ---- E0 baseline table (n = 200, no evasion) ----
    Xt, yt, st = merge(teHD, teU0, 200)
    E0 = {}
    for (f, kind, trn), m in models.items():
        P = ev.proba(m, Xt, f)
        E0[f"{f}|{kind}|{trn}"] = dict(
            auc_u=ev.boot(ev.auc_u, P, yt, st), macro_auc=ev.boot(ev.macro_auc, P, yt, st),
            bal_acc=ev.boot(ev.bal_acc, P, yt, st))
    # sanity: label shuffle, duration-only
    rng = np.random.default_rng(99)
    m_sh = ev.fit(Xn, rng.permutation(yn), "Stack", "gb")
    P = ev.proba(m_sh, Xt, "Stack")
    sanity = dict(label_shuffle_auc_u=ev.boot(ev.auc_u, P, yt, st),
                  label_shuffle_macro=ev.boot(ev.macro_auc, P, yt, st))
    from sklearn.linear_model import LogisticRegression
    dtr = np.log10(np.concatenate([tr["dur"]]))[:, None]
    dte = np.log10(np.concatenate([teHD["dur"], teU0["dur"]]))[:, None]
    lr = LogisticRegression(max_iter=1000).fit(dtr, yn)
    P = lr.predict_proba(dte)
    sanity["duration_only_auc_u"] = ev.boot(ev.auc_u, P, yt, st)
    sanity["duration_only_macro"] = ev.boot(ev.macro_auc, P, yt, st)
    R["E0"], R["sanity"] = E0, sanity
    print("E0 done", round(time.time() - t_start), "s", flush=True)

    # ---- E1 joint evasion path ----
    E1 = dict(lam=list(JOINT), cost=[], curves={})
    for lam in JOINT:
        teU = teU0 if lam == 0 else ev.generate(test_seeds, classes=("U",),
                                                lam=(lam,) * 4, n_list=(200,), **G)
        E1["cost"].append(float(np.mean(teU["cost"])))
        Xt, yt, st = merge(teHD, teU, 200)
        for (f, kind, trn), m in models.items():
            P = ev.proba(m, Xt, f)
            key = f"{f}|{kind}|{trn}"
            val = ev.boot(ev.auc_u, P, yt, st, B=300) if kind == "gb" else \
                (ev.auc_u(P, yt), None, None)
            E1["curves"].setdefault(key, []).append(val)
    E1["c_star"] = {k: crossing(E1["cost"], [v[0] for v in vals])
                    for k, vals in E1["curves"].items()}
    R["E1"] = E1
    print("E1 done", round(time.time() - t_start), "s", flush=True)

    if args.sensitivity or args.no_adaptive:
        json.dump(R, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
        print("total", round(time.time() - t_start), "s")
        return

    # ---- E2 adaptive adversary ----
    selHD = ev.generate(ev.SEL_SEEDS, classes=("H", "D"), **G)
    sel = {}
    for cfg in ev.CONFIGS:
        d = ev.generate(ev.SEL_SEEDS, classes=("U",), lam=cfg, **G)
        sel[cfg] = d
    cfg_cost = {cfg: float(np.mean(d["cost"])) for cfg, d in sel.items()}
    sel_auc = {}
    for (f, kind, trn), m in models.items():
        if kind != "gb":
            continue
        for cfg, d in sel.items():
            Xs, ys, _ = merge(selHD, d, 200)
            sel_auc[(f, trn, cfg)] = ev.auc_u(ev.proba(m, Xs, f), ys)
    test_cache = {}

    def test_U(cfg, n_list=(200,)):
        key = (cfg, n_list)
        if key not in test_cache:
            test_cache[key] = ev.generate(test_seeds, classes=("U",), lam=cfg,
                                          n_list=n_list, **G)
        return test_cache[key]

    E2 = {}
    for f in fams:
        for trn in ("naive", "adv"):
            m = models[(f, "gb", trn)]
            rows = []
            for B in BUDGETS:
                ok = [c for c in ev.CONFIGS if cfg_cost[c] <= B]
                if not ok:
                    rows.append(dict(budget=B, cfg=None))
                    continue
                best = min(ok, key=lambda c: (sel_auc[(f, trn, c)], cfg_cost[c]))
                d = test_U(best)
                Xt, yt, st = merge(teHD, d, 200)
                P = ev.proba(m, Xt, f)
                rows.append(dict(budget=B, cfg=list(best), sel_cost=cfg_cost[best],
                                 sel_auc=sel_auc[(f, trn, best)],
                                 test_cost=float(np.mean(d["cost"])),
                                 test_auc=ev.boot(ev.auc_u, P, yt, st, B=500),
                                 ))
            E2[f"{f}|{trn}"] = rows
        # H6: adversarially trained model scored at the config chosen against the naive one
        m_adv = models[(f, "gb", "adv")]
        for r in E2[f"{f}|naive"]:
            if r["cfg"] is None:
                continue
            d = test_U(tuple(r["cfg"]))
            Xt, yt, st = merge(teHD, d, 200)
            r["adv_model_auc_at_this_cfg"] = ev.boot(ev.auc_u, ev.proba(m_adv, Xt, f), yt, st,
                                                     B=500)
    # c* on the adaptive frontier with bootstrap CI over test seeds
    cstar = {}
    for key, rows in E2.items():
        f, trn = key.split("|")
        m = models[(f, "gb", trn)]
        pts = [r for r in rows if r["cfg"] is not None]
        aucs = [r["test_auc"][0] for r in pts]
        c = next((r["budget"] for r, a in zip(pts, aucs) if a <= 0.6), None)
        # bootstrap
        brng = np.random.default_rng(4242)
        useeds = np.array(test_seeds)
        Ps = []
        for r in pts:
            d = test_U(tuple(r["cfg"]))
            Xt, yt, st = merge(teHD, d, 200)
            Ps.append((ev.proba(m, Xt, f)[:, 2], yt, st))
        bc = []
        for _ in range(500):
            pick = brng.choice(useeds, len(useeds))
            found = None
            for r, (s, yt, st) in zip(pts, Ps):
                idx = np.concatenate([np.where(st == p)[0] for p in pick])
                if ev.auc(s[idx], yt[idx] == 2) <= 0.6:
                    found = r["budget"]
                    break
            bc.append(np.inf if found is None else found)
        lo, hi = np.percentile(bc, [2.5, 97.5])
        cstar[key] = dict(c_star=c, lo=float(lo), hi=float(hi),
                          share_never=float(np.mean(np.isinf(bc))))
    R["E2"] = dict(budgets=BUDGETS, frontier=E2, c_star=cstar,
                   n_configs=len(ev.CONFIGS),
                   config_costs={",".join(map(str, c)): v for c, v in cfg_cost.items()},
                   sel_auc={f"{k[0]}|{k[1]}|{','.join(map(str, k[2]))}": v
                            for k, v in sel_auc.items()})
    print("E2 done", round(time.time() - t_start), "s", flush=True)

    # ---- E3 time-to-attribution ----
    E3 = {}
    stack_f = "Stack+probe" if probes else "Stack"
    # H4 config: best config with cost <= 2 against the adversarially trained stack
    ok = [c for c in ev.CONFIGS if cfg_cost[c] <= 2.0]
    h4cfg = min(ok, key=lambda c: (sel_auc[(stack_f, "adv", c)], cfg_cost[c]))
    teU_h4 = test_U(h4cfg, ev.N_LIST)
    for n in ev.N_LIST:
        (Xn_, yn_), (Xa_, ya_) = train_sets(n)
        for f in fams:
            for trn, (X_, y_) in (("naive", (Xn_, yn_)), ("adv", (Xa_, ya_))):
                m = ev.fit(X_, y_, f, "gb")
                for cond, U in (("unevaded", teU0), ("h4cfg", teU_h4)):
                    Xt, yt, st = merge(teHD, U, n)
                    P = ev.proba(m, Xt, f)
                    E3.setdefault(f"{f}|{trn}|{cond}", []).append(
                        dict(n=n, bal_acc=ev.boot(ev.bal_acc, P, yt, st, B=300),
                             auc_u=ev.auc_u(P, yt), macro_auc=ev.macro_auc(P, yt)))
    def n_req(rows):
        return next((r["n"] for r in rows if r["bal_acc"][0] >= 0.9), None)
    R["E3"] = dict(curves=E3, h4cfg=list(h4cfg), h4cfg_cost_sel=cfg_cost[h4cfg],
                   h4cfg_cost_test=float(np.mean(teU_h4["cost"])),
                   n_required={k: n_req(v) for k, v in E3.items()})
    print("E3 done", round(time.time() - t_start), "s", flush=True)
    R["runtime_s"] = round(time.time() - t_start)
    json.dump(R, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    print("total", R["runtime_s"], "s")


if __name__ == "__main__":
    main()
