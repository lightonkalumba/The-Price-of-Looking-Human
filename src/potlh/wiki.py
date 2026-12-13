"""Real-data analysis of the collusion.wiki export: aggregates only (PREREG.md section 5)."""
from __future__ import annotations

import numpy as np

from .features import ALL, extract
from .periodicity import bh, lattice_test
from .sim import Params, simulate_actor


def gap_seqs(label_times, min_edits=10):
    """label -> sorted timestamps (s). Returns list of within-label gap arrays."""
    out = []
    for lab in sorted(label_times):
        t = np.sort(np.asarray(label_times[lab], float))
        if len(t) >= min_edits:
            out.append(np.diff(t))
    return out


def summary_stats(label_times):
    n_per = np.array([len(v) for v in label_times.values()])
    seqs = gap_seqs(label_times)
    pooled = np.concatenate(seqs) if seqs else np.empty(0)
    cv = np.array([g.std() / g.mean() for g in seqs if g.mean() > 0])
    near = np.concatenate([np.abs(g - np.median(g)) <= 0.1 * np.median(g) for g in seqs])
    return dict(
        n_labels=int(len(n_per)), n_labels_ge10=int(np.sum(n_per >= 10)),
        n_labels_ge20=int(np.sum(n_per >= 20)), n_events=int(n_per.sum()),
        n_gaps_ge10=int(len(pooled)),
        gap_quantiles_s={str(q): float(np.quantile(pooled, q))
                         for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        share_gaps_lt10s=float(np.mean(pooled < 10)),
        share_gaps_zero=float(np.mean(pooled == 0)),
        median_cv=float(np.median(cv)),
        share_within10pct_of_own_median=float(np.mean(near)),
        mean_gap_s=float(pooled.mean()),
    )


def periodicity_real(seqs, seed=0, resolution=1.0):
    rng = np.random.default_rng(seed)
    res = [lattice_test(g, rng, resolution=resolution) for g in seqs]
    stat = np.array([r[0] for r in res])
    p = np.array([r[1] for r in res])
    sig = bh(p)
    tested = np.isfinite(p)
    return dict(n_labels=len(seqs), n_tested=int(tested.sum()),
                n_raw_p05=int(np.sum(p[tested] < 0.05)),
                n_bh_sig=int(sig.sum()),
                share_bh_sig_of_labels=float(sig.sum() / len(seqs)),
                share_bh_sig_of_tested=float(sig.sum() / max(tested.sum(), 1)),
                stat=stat.tolist(), p=p.tolist())


def test_validation(n_actors=200, n_events_list=(10, 20, 50), tick_P=179.0, seed=0,
                    resolution=1.0):
    """Size (H, D, empirical-free) and power (tick U) of the lattice test on simulated data."""
    rng = np.random.default_rng(seed)
    p = Params(tick_P=tick_P)
    out = {}
    for cls, variant in (("H", None), ("D", None), ("U", "tick")):
        for n in n_events_list:
            ps = []
            for i in range(n_actors):
                a = simulate_actor(cls, (9000, ord(cls), n, i), n=n, p=p,
                                   u_variant=variant or "empirical")
                g = np.diff(np.round(a["events"] / resolution) * resolution)
                ps.append(lattice_test(g, rng, resolution=resolution)[1])
            ps = np.array(ps)
            ok = np.isfinite(ps)
            out[f"{cls}{'-tick' if variant else ''}|n={n}"] = dict(
                reject_rate_p05=float(np.mean(ps[ok] < 0.05)), n_tested=int(ok.sum()))
    return out


def features_real(label_times, n=None, min_edits=10):
    """F1/F2 features per label on its own events (no inbound visible in the export)."""
    rows = []
    for lab in sorted(label_times):
        t = np.sort(np.asarray(label_times[lab], float))
        if len(t) < min_edits:
            continue
        rows.append(extract(t, np.empty(0), np.empty(0), n or len(t)))
    return np.array(rows), ALL
