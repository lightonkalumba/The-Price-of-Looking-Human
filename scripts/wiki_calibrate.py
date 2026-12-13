"""Real-data step: unzip the collusion.wiki export into an empty directory, verify SHA256SUMS,
read (label, timestamp) pairs ONLY, compute aggregates, the periodicity test (H5), its
size/power check on simulated data, and the U-simulator calibration (data/calibration.pkl).

No page text is opened, printed or stored. Labels are only used as grouping keys and are
never written out. Run with:  python -I scripts/wiki_calibrate.py <export.zip>
"""
import csv
import datetime as dt
import hashlib
import json
import os
import pickle
import sys
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from potlh.calib import CAL_PATH, split_pool  # noqa: E402
from potlh.features import extract  # noqa: E402
from potlh.sim import Params, simulate_actor  # noqa: E402
from potlh import wiki  # noqa: E402

UNZIP = os.path.join(ROOT, "data", "wiki_unzipped")
OUT = os.path.join(ROOT, "results", "wiki")
LABEL_KEYS = ("label", "actor", "actor_label", "user", "username", "editor", "author",
              "contributor", "pseudonym", "user_label")
TIME_KEYS = ("timestamp", "time", "ts", "created_at", "edited_at", "datetime", "date",
             "timestamp_utc")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def unzip_verify(zpath):
    if os.path.isdir(UNZIP) and os.listdir(UNZIP):
        raise SystemExit(f"{UNZIP} not empty; remove it first")
    os.makedirs(UNZIP, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            target = os.path.realpath(os.path.join(UNZIP, info.filename))
            if not target.startswith(os.path.realpath(UNZIP) + os.sep):
                raise SystemExit("unsafe path in zip; aborting")
        z.extractall(UNZIP)
    sums = [os.path.join(d, f) for d, _, fs in os.walk(UNZIP) for f in fs
            if f.upper().startswith("SHA256SUMS")]
    ok = bad = 0
    for s in sums:
        base = os.path.dirname(s)
        for line in open(s, encoding="utf-8", errors="replace"):
            parts = line.strip().split(None, 1)
            if len(parts) != 2:
                continue
            p = os.path.join(base, parts[1].lstrip("*"))
            if os.path.isfile(p) and sha256(p) == parts[0].lower():
                ok += 1
            else:
                bad += 1
    return dict(sha_files=len(sums), sha_ok=ok, sha_bad=bad)


def parse_time(v):
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        x = float(v)
        return x / 1000 if x > 1e11 else x
    s = str(v).strip()
    try:
        x = float(s)
        return x / 1000 if x > 1e11 else x
    except ValueError:
        pass
    s = s.replace("Z", "+00:00")
    try:
        d = dt.datetime.fromisoformat(s)
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=dt.timezone.utc)
    return d.timestamp()


def pick(keys, cands):
    low = {k.lower(): k for k in keys}
    for c in cands:
        if c in low:
            return low[c]
    return None


def rows_from(path):
    low = path.lower()
    if low.endswith((".csv", ".tsv")):
        with open(path, newline="", encoding="utf-8", errors="replace") as fh:
            yield from csv.DictReader(fh, delimiter="\t" if low.endswith(".tsv") else ",")
    elif low.endswith((".jsonl", ".ndjson")):
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    o = json.loads(line)
                    if isinstance(o, dict):
                        yield o
    elif low.endswith(".json"):
        o = json.load(open(path, encoding="utf-8", errors="replace"))
        if isinstance(o, list):
            yield from (x for x in o if isinstance(x, dict))
        elif isinstance(o, dict):
            for v in o.values():
                if isinstance(v, list):
                    yield from (x for x in v if isinstance(x, dict))


def load_label_times(source_file=None):
    """Find the edit table (a file with a label column and a time column)."""
    cands = []
    for d, _, fs in os.walk(UNZIP):
        for f in fs:
            if f.lower().endswith((".csv", ".tsv", ".jsonl", ".ndjson", ".json")):
                cands.append(os.path.join(d, f))
    if source_file:
        cands = [c for c in cands if c.endswith(source_file)]
    for path in sorted(cands):
        it = rows_from(path)
        first = next(it, None)
        if not first:
            continue
        lk, tk = pick(first.keys(), LABEL_KEYS), pick(first.keys(), TIME_KEYS)
        if lk is None or tk is None:
            continue
        lt = {}
        n_bad = 0
        for r in [first, *it]:
            t = parse_time(r.get(tk))
            if t is None:
                n_bad += 1
                continue
            lt.setdefault(str(r.get(lk)), []).append(t)
        return lt, dict(file=os.path.relpath(path, UNZIP), label_col=lk, time_col=tk,
                        unparsable_times=n_bad)
    raise SystemExit("no table with label and time columns found; adapt LABEL_KEYS/TIME_KEYS")


def ecdf(x, grid):
    x = np.sort(x)
    return (np.searchsorted(x, grid, side="right") / len(x)).tolist()


def main():
    zpath = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    meta = unzip_verify(zpath)
    meta["zip_sha256"] = sha256(zpath)
    lt, src = load_label_times(os.environ.get("WIKI_TABLE"))
    meta.update(src)
    # time resolution: share of timestamps that are whole seconds
    allt = np.concatenate([np.asarray(v) for v in lt.values()])
    meta["share_integer_timestamps"] = float(np.mean(np.isclose(allt, np.round(allt))))
    res = 1.0 if meta["share_integer_timestamps"] > 0.99 else 0.0
    S = wiki.summary_stats(lt)
    seqs = wiki.gap_seqs(lt)
    # calibration (pool split by fixed seed 0)
    pooled = np.concatenate(seqs)
    tick_P = float(np.median(pooled))
    tr, te = split_pool(seqs, seed=0)
    os.makedirs(os.path.dirname(CAL_PATH), exist_ok=True)
    pickle.dump(dict(train_pool=tr, test_pool=te, tick_P=tick_P, smoke=False,
                     n_labels=len(seqs)), open(CAL_PATH, "wb"))
    # H5 periodicity on real labels; size/power check first
    val = wiki.test_validation(tick_P=tick_P, resolution=res or None)
    per = wiki.periodicity_real(seqs, resolution=res or None)
    # Figure 3 inputs: pooled gap CDFs, per-actor CV
    grid = np.logspace(-1, 6, 200)
    gap_cdf = {"real wiki (labels ≥10 edits)": dict(x=grid.tolist(), y=ecdf(pooled, grid))}
    cvs = {"real wiki (labels ≥10 edits)": [float(g.std() / g.mean()) for g in seqs
                                            if g.mean() > 0]}
    p = Params(tick_P=tick_P)
    for name, cls, var in (("sim H (assumed)", "H", None), ("sim D (assumed)", "D", None),
                           ("sim U scheduled tick", "U", "tick"),
                           ("sim U empirical gaps", "U", "empirical")):
        gs, cv = [], []
        for i in range(300):
            a = simulate_actor(cls, (8000, ord(cls), i), n=50, p=p, u_variant=var or "empirical",
                               pool=te)
            g = np.diff(a["events"])
            gs.append(g)
            cv.append(float(g.std() / g.mean()))
        gap_cdf[name] = dict(x=grid.tolist(), y=ecdf(np.concatenate(gs), grid))
        cvs[name] = cv
    # real F1/F2 feature summary (no inbound in export)
    X, names = wiki.features_real(lt)
    feat_med = {k: float(np.nanmedian(X[:, j])) for j, k in enumerate(names)
                if not k.startswith(("in_", "pr_"))}
    W = dict(meta=meta, stats=S, tick_P=tick_P, periodicity_test_validation=val,
             periodicity=per, gap_cdf=gap_cdf, cv=cvs, real_feature_medians=feat_med)
    json.dump(W, open(os.path.join(OUT, "wiki_summary.json"), "w"), indent=1)
    print(json.dumps(dict(meta=meta, stats=S, tick_P=tick_P,
                          validation=val,
                          periodicity={k: v for k, v in per.items() if k not in ("stat", "p")}),
                     indent=1))


if __name__ == "__main__":
    main()
