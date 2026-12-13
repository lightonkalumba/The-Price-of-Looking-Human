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
    import shutil
    if os.path.isdir(UNZIP):
        shutil.rmtree(UNZIP)  # always start from a fresh, empty directory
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
    """collusion.wiki export: per-label edit times from revisions.jsonl (fields `label`,
    `time` only). Unlabelled revisions and the export's flagged human handles are excluded."""
    rev = os.path.join(UNZIP, "revisions.jsonl")
    lab = os.path.join(UNZIP, "labels.jsonl")
    human = set()
    for line in open(lab, encoding="utf-8"):
        o = json.loads(line)
        if o.get("is_human_handle"):
            human.add(o.get("label"))
    lt, n_unl, n_hum, n_bad, n_rows = {}, 0, 0, 0, 0
    grades = {}
    for line in open(rev, encoding="utf-8"):
        o = json.loads(line)
        n_rows += 1
        lbl = o.get("label")
        if lbl in (None, ""):
            n_unl += 1
            continue
        if lbl in human:
            n_hum += 1
            continue
        t = parse_time(o.get("time"))
        if t is None:
            n_bad += 1
            continue
        grades[o.get("time_grade")] = grades.get(o.get("time_grade"), 0) + 1
        lt.setdefault(str(lbl), []).append(t)
    return lt, dict(file="revisions.jsonl", label_col="label", time_col="time",
                    n_revision_rows=n_rows, n_unlabelled_rows=n_unl,
                    n_human_handle_rows=n_hum, n_human_handles=len(human),
                    unparsable_times=n_bad, time_grades_used=grades)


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
    gap_cdf = {"real wiki, pooled gaps": dict(x=grid.tolist(), y=ecdf(pooled, grid)),
               "real wiki (labels ≥10 edits)": dict(
                   x=grid.tolist(),
                   y=np.mean([ecdf(g, grid) for g in seqs], axis=0).tolist())}
    S["share_gaps_lt10s_account_weighted"] = float(np.mean([np.mean(g < 10) for g in seqs]))
    S["median_of_account_median_gaps"] = float(np.median([np.median(g) for g in seqs]))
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
