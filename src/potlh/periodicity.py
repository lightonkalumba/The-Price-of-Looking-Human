"""Lattice-periodicity test (PREREG.md section 5, real data).

Statistic: max over candidate periods P (5 s .. median gap) of the Rayleigh phase
concentration of the gaps modulo P. Null: the label's own gaps multiplied by lognormal noise
(log-sd 0.3) and rounded to the data's time resolution, which keeps the coarse shape of the
gap distribution but removes fine lattice structure. 200 null draws.
"""
import numpy as np

from .features import PERIODS, rayleigh_max


def lattice_test(gaps, rng, n_null=200, jitter=0.3, resolution=1.0):
    gaps = np.asarray(gaps, float)
    obs = rayleigh_max(gaps)
    if not np.isfinite(obs):
        return np.nan, np.nan
    null = np.empty(n_null)
    for k in range(n_null):
        g = gaps * np.exp(jitter * rng.standard_normal(len(gaps)))
        if resolution:
            g = np.maximum(np.round(g / resolution) * resolution, resolution)
        null[k] = rayleigh_max(g)
    null = null[np.isfinite(null)]
    p = (1 + np.sum(null >= obs)) / (1 + len(null))
    return float(obs), float(p)


def bh(p, q=0.05):
    """Benjamini-Hochberg: boolean mask of discoveries."""
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    out = np.zeros(len(p), bool)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv)
    thr = q * np.arange(1, m + 1) / m
    passed = pv[order] <= thr
    k = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    sel = np.zeros(m, bool)
    sel[order[:k]] = True
    out[np.where(ok)[0]] = sel
    return out
