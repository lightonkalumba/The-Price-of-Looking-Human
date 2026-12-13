"""Calibration of the U simulator from the collusion.wiki export.

`scripts/wiki_calibrate.py` writes data/calibration.pkl (per-label gap sequences for labels
with >= 10 edits, split 50/50 by a fixed RNG seed 0, and the pooled median gap used as the
scheduled-tick period). POTLH_SMOKE=1 swaps in a synthetic pool for pipeline smoke tests
only; smoke outputs are never used in the report.
"""
import os
import pickle

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CAL_PATH = os.path.join(ROOT, "data", "calibration.pkl")


def split_pool(gap_seqs, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(gap_seqs))
    half = len(idx) // 2
    return [gap_seqs[i] for i in idx[:half]], [gap_seqs[i] for i in idx[half:]]


def load_calibration():
    if os.environ.get("POTLH_SMOKE") == "1":
        rng = np.random.default_rng(0)
        seqs = [np.exp(rng.normal(5, 2, 40)) for _ in range(100)]
        tr, te = split_pool(seqs)
        return dict(train_pool=tr, test_pool=te, tick_P=179.0, smoke=True)
    with open(CAL_PATH, "rb") as fh:
        return pickle.load(fh)
