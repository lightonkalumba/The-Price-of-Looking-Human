"""Score the pre-registered hypotheses from saved results. Writes results/hypotheses.md."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, os.environ.get("POTLH_RESULTS", "results"))


def load(p):
    p = os.path.join(RES, p)
    return json.load(open(p)) if os.path.exists(p) else None


def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


def ci(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def main():
    R = load("passive_empirical/summary.json")
    W = load("wiki/wiki_summary.json")
    rows = []
    if R and "E2" in R:
        fr = R["E2"]["frontier"]
        cs = R["E2"]["c_star"]
        # H1
        f1 = [r for r in fr["F1|naive"] if r["cfg"] is not None and r["budget"] <= 1.5]
        best = min(f1, key=lambda r: r["test_auc"][0]) if f1 else None
        ok = best is not None and best["test_auc"][0] <= 0.65
        rows.append(("H1", "PASS" if ok else "FAIL",
                     f"lowest F1 AUC at budget ≤1.5×: {ci(best['test_auc'])} "
                     f"(budget {best['budget']}×, measured cost {best['test_cost']:.2f}×)"
                     if best else "no config within budget"))
        # H2
        f3r = [r for r in fr["F3|naive"] if r["cfg"] is not None and r["budget"] < 3]
        worst = min(f3r, key=lambda r: r["test_auc"][0])
        c1, c3 = cs["F1|naive"]["c_star"], cs["F3|naive"]["c_star"]
        inf = float("inf")
        part1 = worst["test_auc"][0] >= 0.8
        part2 = (c3 if c3 is not None else inf) >= (c1 if c1 is not None else inf)
        rows.append(("H2", "PASS" if part1 and part2 else "FAIL",
                     f"min F3 AUC at budget <3×: {ci(worst['test_auc'])} (budget "
                     f"{worst['budget']}×); c*(F3)={c3}, c*(F1)={c1} (None = not reached ≤10×)"))
        # H3
        a = R["E0"]["F2|gb|naive"]["auc_u"]
        rows.append(("H3", "PASS" if a[0] < 0.6 else "FAIL",
                     f"unevaded F2 AUC (U vs rest) {ci(a)}"))
        # H4
        nr = R["E3"]["n_required"]
        n0, n2 = nr.get("Stack|adv|unevaded"), nr.get("Stack|adv|h4cfg")
        ok = n0 is not None and n0 <= 50 and (n2 is None or n2 >= 2 * n0)
        rows.append(("H4", "PASS" if ok else "FAIL",
                     f"adv-trained stack: n for BA≥0.9 unevaded = {n0}; vs best ≤2× evasion "
                     f"(cfg {R['E3']['h4cfg']}, test cost {R['E3']['h4cfg_cost_test']:.2f}×) "
                     f"= {n2 if n2 is not None else 'never (≤200)'}"))
        # H6
        def gain(f):
            r = next(r for r in fr[f"{f}|naive"] if r["budget"] == 2.0)
            return r["test_auc"][0], r["adv_model_auc_at_this_cfg"][0], r["cfg"]
        n1, a1, cf1 = gain("F1")
        n3, a3, cf3 = gain("F3")
        ok = (a1 - n1 >= 0.10 and a1 >= 0.75) and (a3 - n3 < 0.10)
        rows.append(("H6", "PASS" if ok else "FAIL",
                     f"F1: naive {n1:.3f} → adv-trained {a1:.3f} (Δ {a1 - n1:+.3f}, cfg {cf1}); "
                     f"F3: naive {n3:.3f} → adv-trained {a3:.3f} (Δ {a3 - n3:+.3f}, cfg {cf3})"))
    else:
        for h in ("H1", "H2", "H3", "H4", "H6"):
            rows.append((h, "NOT RUN", "simulation results missing"))
    if W:
        per = W["periodicity"]
        s = per["share_bh_sig_of_labels"]
        rows.append(("H5", "PASS" if s < 0.25 else "FAIL",
                     f"{per['n_bh_sig']} of {per['n_tested']} testable accounts ({per['n_labels']} with at "
                     f"least 10 edits) significant after BH ({100 * s:.1f}% of the {per['n_labels']}; "
                     f"raw p<0.05: {per['n_raw_p05']} of {per['n_tested']})"))
    else:
        rows.append(("H5", "NOT RUN", "wiki export not analysed"))
    rows.sort()
    md = "| Hypothesis | Verdict | Evidence |\n|---|---|---|\n" + "\n".join(
        f"| {h} | {v} | {e} |" for h, v, e in rows)
    open(os.path.join(RES, "hypotheses.md"), "w").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
