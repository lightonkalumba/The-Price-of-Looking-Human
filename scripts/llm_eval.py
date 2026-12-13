"""Score the real-LLM validation runs with simulation-trained classifiers (sanity check only)."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from potlh import evaluate as ev  # noqa: E402
from potlh.calib import load_calibration  # noqa: E402
from potlh.features import extract  # noqa: E402
from potlh.sim import with_params  # noqa: E402

FAMS = ["F1", "F2", "F3", "Stack-noinbound", "Stack"]


def main():
    runs = json.load(open(os.path.join(ROOT, "results", "llm", "runs.json")))
    n = min(len(r["events"]) for r in runs)
    cal = load_calibration()
    ev.set_pools(cal["train_pool"], cal["test_pool"])
    params = with_params(tick_P=cal["tick_P"])
    tr = ev.generate(ev.TRAIN_SEEDS, n_list=(n,), params=params)
    trU = ev.generate(ev.TRAIN_SEEDS, classes=("U",), lam_sampler=ev.adv_sampler, salt=1,
                      n_list=(n,), params=params)
    keep = tr["y"] != 2
    Xa = np.vstack([tr["X"][n][keep], trU["X"][n]])
    ya = np.concatenate([tr["y"][keep], trU["y"]])
    X = np.array([extract(np.array(r["events"]), np.array(r["inbound"]), np.empty(0), n)
                  for r in runs])
    cond = np.array([r["cond"] for r in runs])
    out = dict(n_events=n, n_runs={c: int(np.sum(cond == c)) for c in np.unique(cond)},
               served_models=sorted({m for r in runs for m in r["served_models"]}),
               llm_latency_s=dict(
                   median=float(np.median(np.concatenate([r["llm_latency_s"] for r in runs]))),
                   p90=float(np.percentile(np.concatenate([r["llm_latency_s"] for r in runs]),
                                           90))),
               results={})
    for f in FAMS:
        for trn, (Xt, yt) in (("naive", (tr["X"][n], tr["y"])), ("adv", (Xa, ya))):
            m = ev.fit(Xt, yt, f, "gb")
            P = ev.proba(m, X, f)
            res = {}
            for c in ("auto", "auto_delayed"):
                sel = np.isin(cond, [c, "directed"])
                res[f"auc_{c}_vs_directed"] = ev.auc(P[sel, 2], cond[sel] == c)
            for c in np.unique(cond):
                pred = P[cond == c].argmax(1)
                res[f"pred_share_{c}"] = {k: float(np.mean(pred == i))
                                          for k, i in ev.CLS_ID.items()}
            out["results"][f"{f}|{trn}"] = res
    json.dump(out, open(os.path.join(ROOT, "results", "llm", "llm_summary.json"), "w"),
              indent=1)
    print(json.dumps(out, indent=1)[:3000])


if __name__ == "__main__":
    main()
