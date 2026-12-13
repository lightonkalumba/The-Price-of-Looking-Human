"""Data generation, classifiers, metrics and bootstrap (PREREG.md section 5)."""
from __future__ import annotations

import itertools
import os
from multiprocessing import Pool

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import ALL, FAMILIES, extract
from .sim import NO_EVASION, Params, simulate_actor

N_LIST = (5, 10, 20, 50, 100, 200)
TRAIN_SEEDS = tuple(range(1000, 1030))
TEST_SEEDS = tuple(range(2000, 2030))
SEL_SEEDS = tuple(range(3000, 3010))
PER_CLASS = 20
GRID5 = (0.0, 0.25, 0.5, 0.75, 1.0)
CONFIGS = list(itertools.product(GRID5, repeat=4))
CLS_ID = {"H": 0, "D": 1, "U": 2}
_POOLS = {}


def set_pools(train_pool, test_pool):
    _POOLS["train"], _POOLS["test"] = train_pool, test_pool


def _pool_for(seed):
    return _POOLS.get("test" if 2000 <= seed < 3000 else "train")


def _job(args):
    cls, seed, i, lam, variant, params, probes, n_list, salt = args
    a = simulate_actor(cls, (seed, CLS_ID[cls], i, salt), n=max(n_list), p=params,
                       lam=lam, u_variant=variant, pool=_pool_for(seed), probes=probes)
    feats = {n: extract(a["events"], a["inbound"], a["probe"], n) for n in n_list}
    return feats, a["cost"], a["events"][-1] - a["events"][0]


_WORKERS = None


def _map(jobs):
    global _WORKERS
    if _WORKERS is None:
        _WORKERS = Pool(int(os.environ.get("POTLH_PROCS", os.cpu_count() or 1)))
    return _WORKERS.map(_job, jobs, chunksize=64)


def generate(seeds, classes=("H", "D", "U"), lam=NO_EVASION, variant="empirical",
             params=Params(), probes=False, n_list=(200,), lam_sampler=None, salt=0):
    """Features for PER_CLASS actors per class per seed. Returns dict with X[n], y, seed, cost."""
    jobs, ys, ss, lams = [], [], [], []
    for s in seeds:
        rng = np.random.default_rng([s, 777, salt])
        for c in classes:
            for i in range(PER_CLASS):
                l = NO_EVASION
                if c == "U":
                    l = tuple(lam_sampler(rng)) if lam_sampler else tuple(lam)
                jobs.append((c, s, i, l, variant, params, probes, tuple(n_list), salt))
                ys.append(CLS_ID[c]); ss.append(s); lams.append(l)
    out = _map(jobs)
    X = {n: np.array([o[0][n] for o in out]) for n in n_list}
    return dict(X=X, y=np.array(ys), seed=np.array(ss), cost=np.array([o[1] for o in out]),
                dur=np.array([o[2] for o in out]), lam=np.array(lams))


def adv_sampler(rng):
    return rng.choice(GRID5, size=4)


def cols(family):
    return [ALL.index(f) for f in FAMILIES[family]]


def make_model(kind):
    if kind == "gb":
        return HistGradientBoostingClassifier(random_state=0)
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), LogisticRegression(max_iter=2000))


def fit(X, y, family, kind="gb"):
    m = make_model(kind)
    m.fit(X[:, cols(family)], y)
    return m


def proba(m, X, family):
    return m.predict_proba(X[:, cols(family)])


# ---- metrics ----
def auc(score, pos):
    pos = np.asarray(pos, bool)
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_u(P, y):
    return auc(P[:, 2], y == 2)


def macro_auc(P, y):
    return float(np.mean([auc(P[:, k], y == k) for k in range(3)]))


def bal_acc(P, y):
    return float(balanced_accuracy_score(y, P.argmax(1)))


def boot(metric, P, y, seed, B=1000, rs=12345):
    """Cluster bootstrap over seeds. Returns (point, lo, hi)."""
    point = metric(P, y)
    useeds = np.unique(seed)
    idx_by = {s: np.where(seed == s)[0] for s in useeds}
    rng = np.random.default_rng(rs)
    vals = []
    for _ in range(B):
        pick = rng.choice(useeds, len(useeds))
        idx = np.concatenate([idx_by[s] for s in pick])
        vals.append(metric(P[idx], y[idx]))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)
