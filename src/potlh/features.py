"""Signal-family features (PREREG.md section 4). Uses only the first n events."""
from __future__ import annotations

import numpy as np

PERIODS = np.exp(np.linspace(np.log(5.0), np.log(3600.0), 60))

F1 = ["q05", "q25", "q50", "q75", "q95", "lmean", "lsd", "cv", "burst", "fano60",
      "sub1", "sub10"]
F2 = ["rayleigh", "lv", "acf1", "acf2", "acf3", "spec_peak", "near_med"]
F3 = ["in_lat", "in_5", "in_30", "in_120", "in_ratio60"]
F3P = ["pr_lat", "pr_5", "pr_30", "pr_120", "pr_ratio60"]
ALL = F1 + F2 + F3 + F3P
FAMILIES = {
    "F1": F1,
    "F2": F2,
    "F3": F3,
    "F3probe": F3P,
    "Stack": F1 + F2 + F3,
    "Stack-noinbound": F1 + F2,
    "Stack+probe": F1 + F2 + F3 + F3P,
}


def rayleigh_max(gaps, periods=PERIODS):
    """Max over candidate periods (<= median gap) of the phase concentration of gaps mod P."""
    if len(gaps) < 3:
        return np.nan
    med = np.median(gaps)
    P = periods[periods <= med]
    if len(P) == 0:
        return np.nan
    ph = 2 * np.pi * gaps[None, :] / P[:, None]
    R = np.abs(np.exp(1j * ph).mean(axis=1))
    return float(R.max())


def _acf(x, k):
    if len(x) <= k + 2:
        return np.nan
    a, b = x[:-k], x[k:]
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _resp(t, msgs, prefix):
    """Response features to a set of messages, within the observation window."""
    out = {}
    t0, t1 = t[0], t[-1]
    a = msgs[(msgs >= t0) & (msgs < t1)]
    if len(a) == 0:
        return {f"{prefix}_lat": np.nan, f"{prefix}_5": np.nan, f"{prefix}_30": np.nan,
                f"{prefix}_120": np.nan, f"{prefix}_ratio60": np.nan}
    nxt = t[np.searchsorted(t, a, side="right")]
    lat = nxt - a
    out[f"{prefix}_lat"] = float(np.log10(np.median(lat) + 0.1))
    out[f"{prefix}_5"] = float(np.mean(lat < 5))
    out[f"{prefix}_30"] = float(np.mean(lat < 30))
    out[f"{prefix}_120"] = float(np.mean(lat < 120))
    # observed vs expected share of actions within 60 s after a message
    W = 60.0
    idx = np.searchsorted(a, t, side="right") - 1
    inwin = (idx >= 0) & (t - a[np.clip(idx, 0, None)] <= W)
    ends = np.minimum(a + W, t1)
    starts = a.copy()
    # union length of [a, a+W] intersected with the window
    cover, cur_s, cur_e = 0.0, None, None
    for s, e in zip(starts, ends):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                cover += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    cover += cur_e - cur_s
    expected = cover / max(t1 - t0, 1e-9)
    out[f"{prefix}_ratio60"] = float(np.mean(inwin) / max(expected, 1e-3))
    return out


def extract(events, inbound, probe, n):
    t = np.asarray(events[:n], float)
    g = np.diff(t)
    g = np.maximum(g, 1e-3)
    lg = np.log10(g)
    f = {}
    q = np.quantile(lg, [0.05, 0.25, 0.5, 0.75, 0.95])
    for k, v in zip(["q05", "q25", "q50", "q75", "q95"], q):
        f[k] = float(v)
    f["lmean"], f["lsd"] = float(lg.mean()), float(lg.std())
    mu, sd = g.mean(), g.std()
    f["cv"] = float(sd / mu)
    f["burst"] = float((sd - mu) / (sd + mu))
    span = t[-1] - t[0]
    if span >= 120:
        nb = int(span // 60)
        c = np.histogram(t, bins=nb, range=(t[0], t[0] + nb * 60))[0]
        f["fano60"] = float(c.var() / c.mean()) if c.mean() > 0 else np.nan
    else:
        f["fano60"] = np.nan
    f["sub1"], f["sub10"] = float(np.mean(g < 1)), float(np.mean(g < 10))
    # F2
    f["rayleigh"] = rayleigh_max(g)
    if len(g) >= 2:
        f["lv"] = float(3 * np.mean(((g[:-1] - g[1:]) / (g[:-1] + g[1:])) ** 2))
    else:
        f["lv"] = np.nan
    for k in (1, 2, 3):
        f[f"acf{k}"] = _acf(lg, k)
    bw = max(10.0, span / 2048)
    nb = int(span // bw)
    if nb >= 16:
        c = np.histogram(t, bins=nb, range=(t[0], t[0] + nb * bw))[0].astype(float)
        pw = np.abs(np.fft.rfft(c - c.mean())) ** 2
        pw = pw[1:]
        f["spec_peak"] = float(pw.max() / (np.median(pw) + 1e-9))
    else:
        f["spec_peak"] = np.nan
    med = np.median(g)
    f["near_med"] = float(np.mean(np.abs(g - med) <= 0.1 * med))
    # F3
    f.update(_resp(t, np.asarray(inbound, float), "in"))
    f.update(_resp(t, np.asarray(probe, float), "pr"))
    return np.array([f[k] for k in ALL], float)
