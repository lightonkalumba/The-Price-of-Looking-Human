"""All figures, drawn only from saved results/*.json. Usage: python scripts/figures.py"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, os.environ.get("POTLH_RESULTS", "results"))
FIG = os.path.join(ROOT, os.environ.get("POTLH_FIGURES", "figures"))
os.makedirs(FIG, exist_ok=True)

COL = {"F1": "#257de0", "F2": "#f47230", "F3": "#00b894", "Stack": "#6a4ce2",
       "Stack-noinbound": "#ee7fac", "F3probe": "#f2a600", "Stack+probe": "#008a17"}
LAB = {"F1": "F1 timing marginals", "F2": "F2 periodicity/regularity", "F3": "F3 causal response",
       "Stack": "Stack (inbound visible)", "Stack-noinbound": "Stack (no inbound)",
       "F3probe": "F3 active probe", "Stack+probe": "Stack + probe"}
TXT = "#191919"
TXT2 = "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "lines.linewidth": 2, "legend.frameon": False})


def load(tag):
    p = os.path.join(RES, tag, "summary.json")
    return json.load(open(p)) if os.path.exists(p) else None


def fig1(R, Rp=None):
    fams = ["F1", "F2", "F3", "Stack-noinbound", "Stack"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for ax, trn, title in zip(axes, ("naive", "adv"),
                              ("(a) classifier trained on non-evasive agents",
                               "(b) adversarially trained classifier")):
        series = [(R, f) for f in fams]
        if Rp is not None:
            series.append((Rp, "F3probe"))
        for src, f in series:
            rows = [r for r in src["E2"]["frontier"][f"{f}|{trn}"] if r["cfg"] is not None]
            x = [r["budget"] for r in rows]
            y = np.array([r["test_auc"] for r in rows])
            ax.fill_between(x, y[:, 1], y[:, 2], color=COL[f], alpha=0.15, lw=0)
            ax.plot(x, y[:, 0], color=COL[f], marker="o", ms=4, label=LAB[f])
        ax.axhline(0.6, color=TXT2, lw=1, ls="--")
        ax.text(x[-1], 0.61, "near chance (0.6)", ha="right", va="bottom", color=TXT2,
                fontsize=7)
        ax.set_xscale("log")
        ax.set_xticks([1, 1.5, 2, 3, 5, 10])
        ax.set_xticklabels(["1", "1.5", "2", "3", "5", "10"])
        ax.set_xlabel("evasion budget: allowed slowdown (×, log scale)")
        ax.set_title(title, fontsize=9, color=TXT)
        ax.set_ylim(0.3, 1.02)
    axes[0].set_ylabel("AUC, autonomous vs rest\n(best evasion within budget)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(FIG, "fig1_evasion_cost.png"), dpi=200)
    plt.close(fig)


def fig2(R):
    E3 = R["E3"]["curves"]
    fams = ["F1", "F3", "Stack-noinbound", "Stack"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, trn, title in zip(axes, ("naive", "adv"),
                              ("(a) trained on non-evasive agents",
                               "(b) adversarially trained")):
        for f in fams:
            for cond, ls in (("unevaded", "-"), ("h4cfg", ":")):
                rows = E3[f"{f}|{trn}|{cond}"]
                ax.plot([r["n"] for r in rows], [r["bal_acc"][0] for r in rows], ls=ls,
                        color=COL[f], marker="o", ms=3,
                        label=LAB[f] if cond == "unevaded" else None)
        ax.axhline(0.9, color=TXT2, lw=1, ls="--")
        ax.axhline(1 / 3, color=TXT2, lw=0.8, ls="-.")
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 20, 50, 100, 200])
        ax.set_xticklabels(["5", "10", "20", "50", "100", "200"])
        ax.set_xlabel("events observed (n)")
        ax.set_title(title, fontsize=9, color=TXT)
    axes[0].set_ylabel("balanced accuracy (H / D / U)")
    axes[0].plot([], [], color=TXT2, ls=":", label="vs. best evasion with cost ≤ 2×")
    axes[0].legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_time_to_attribution.png"), dpi=200)
    plt.close(fig)


def fig3(W):
    if W is None:
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    ax = axes[0]
    for name, col, ls in (("real wiki (labels ≥10 edits)", TXT, "-"),
                          ("real wiki, pooled gaps", "#9c9c9c", "-"),
                          ("sim H (assumed)", COL["F1"], "-"),
                          ("sim D (assumed)", COL["F2"], "-"),
                          ("sim U scheduled tick", COL["F3"], "--"),
                          ("sim U empirical gaps", COL["Stack"], ":")):
        q = W["gap_cdf"].get(name)
        if q is None:
            continue
        lab = {"real wiki (labels ≥10 edits)": "real, each account equal",
               "real wiki, pooled gaps": "real, all gaps pooled"}.get(name, name)
        ax.plot(q["x"], q["y"], color=col, ls=ls, lw=1.6, label=lab)
    ax.set_xscale("log")
    ax.set_xlabel("gap between actions (s)")
    ax.set_ylabel("cumulative share")
    ax.set_title("(a) gap distribution", fontsize=9)
    ax.legend(fontsize=5.5, loc="lower right")
    ax = axes[1]
    bins = np.linspace(0, 6, 25)
    for name, col in (("real wiki (labels ≥10 edits)", TXT), ("sim H (assumed)", COL["F1"]),
                      ("sim U scheduled tick", COL["F3"]), ("sim U empirical gaps", COL["Stack"])):
        v = W["cv"].get(name)
        if v is None:
            continue
        ax.hist(np.clip(v, 0, 6), bins=bins, density=True, histtype="step", color=col, lw=1.6,
                label=name, ls=":" if "empirical" in name else "-")
    ax.set_xlabel("coefficient of variation of gaps (per actor)")
    ax.set_ylabel("density")
    ax.set_title("(b) regularity per actor", fontsize=9)
    ax = axes[2]
    p = np.array(W["periodicity"]["p"], float)
    p = p[np.isfinite(p)]
    ax.hist(p, bins=np.linspace(0, 1, 21), color=COL["F1"], alpha=0.85, rwidth=0.9)
    ax.axhline(len(p) / 20, color=TXT2, ls="--", lw=1)
    ax.text(0.98, len(p) / 20, "uniform (no periodicity)", ha="right", va="bottom",
            fontsize=6.5, color=TXT2)
    ax.set_xlabel("lattice-periodicity p-value")
    ax.set_ylabel("labels")
    ax.set_title("(c) periodicity test, real labels", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_real_vs_sim.png"), dpi=200)
    plt.close(fig)


def figA1(R):
    E1 = R["E1"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, trn in zip(axes, ("naive", "adv")):
        for f in R["families"]:
            k = f"{f}|gb|{trn}"
            if k not in E1["curves"]:
                continue
            y = np.array([v[0] for v in E1["curves"][k]])
            ax.plot(E1["lam"], y, color=COL[f], marker="o", ms=3, label=LAB[f])
        ax.axhline(0.6, color=TXT2, lw=1, ls="--")
        ax.set_xlabel("joint evasion strength λ")
        ax.set_title("naive classifier" if trn == "naive" else "adversarially trained",
                     fontsize=9)
        ax2 = ax.twiny()
        ax2.set_xlim(ax.get_xlim())
        ticks = [0, 0.25, 0.5, 0.75, 1.0]
        ax2.set_xticks(ticks)
        ax2.set_xticklabels([f"{np.interp(t, E1['lam'], E1['cost']):.2f}×" for t in ticks],
                            fontsize=7)
        ax2.set_xlabel("mean slowdown", fontsize=7)
        ax2.grid(False)
    axes[0].set_ylabel("AUC, autonomous vs rest")
    axes[0].legend(fontsize=6.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "figA1_joint_path.png"), dpi=200)
    plt.close(fig)


def figA2(S):
    if not S:
        return
    fams = ["F1", "F2", "F3", "Stack-noinbound", "Stack"]
    names = list(S)
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for j, f in enumerate(fams):
        ys = []
        for nm in names:
            c = S[nm]["E1"]["c_star"].get(f"{f}|gb|naive")
            ys.append(np.nan if c is None else c)
        xs = np.arange(len(names)) + (j - 2) * 0.12
        ys = np.array(ys, float)
        ax.scatter(xs, np.where(np.isfinite(ys), ys, 12), color=COL[f], s=18, label=LAB[f],
                   marker="o")
    ax.axhline(12, color=TXT2, lw=0.6, ls=":")
    ax.text(len(names) - 0.5, 12.3, "never reached on λ path", fontsize=6.5, color=TXT2,
            ha="right")
    ax.set_yscale("log")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=6.5)
    ax.set_ylabel("price of evasion c* (×)")
    ax.legend(fontsize=6.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "figA2_sensitivity.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    R = load("passive_empirical")
    Rp = load("probe_empirical")
    if R and "E2" in R:
        fig1(R, Rp if Rp and "E2" in Rp else None)
        fig2(R)
    if R:
        figA1(R)
    wp = os.path.join(RES, "wiki", "wiki_summary.json")
    fig3(json.load(open(wp)) if os.path.exists(wp) else None)
    S = {}
    for p in sorted(glob.glob(os.path.join(RES, "sens_*", "summary.json"))):
        S[os.path.basename(os.path.dirname(p)).replace("sens_", "")] = json.load(open(p))
    figA2(S)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
