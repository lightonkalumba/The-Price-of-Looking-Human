"""Fill report/report.tmpl.md with numbers computed from saved results -> report/report.md.
Every number in the report comes from here. Unfilled placeholders raise an error."""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def J(p):
    p = os.path.join(RES, p)
    return json.load(open(p)) if os.path.exists(p) else None


def f2(x):
    return f"{x:.2f}"


def ci(t, d=2):
    return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def nreq(x):
    return "never (≤200)" if x is None else str(x)


def row(fr, key, budget):
    return next(r for r in fr[key] if r["budget"] == budget and r["cfg"] is not None)


def main():
    W = J("wiki/wiki_summary.json")
    R = J("passive_empirical/summary.json")
    Rp = J("probe_empirical/summary.json")
    Rt = J("tick_none") or J("passive_tick/summary.json")
    PH = J("posthoc.json")
    L = J("llm/llm_summary.json")
    v = {}
    S = W["stats"]
    v["wiki_labels_all"] = f"{S['n_labels']:,}"
    v["wiki_events"] = f"{S['n_events']:,}"
    v["wiki_labels10"] = str(S["n_labels_ge10"])
    v["wiki_labels20"] = str(S["n_labels_ge20"])
    v["wiki_gaps10"] = f"{S['n_gaps_ge10']:,}"
    q = S["gap_quantiles_s"]
    v["wiki_q05"], v["wiki_q25"], v["wiki_q50"] = (f"{q[k]:.0f}" for k in ("0.05", "0.25", "0.5"))
    v["wiki_q75"], v["wiki_q95"] = f"{q['0.75']:,.0f}", f"{q['0.95']:,.0f}"
    v["wiki_lt10"] = pct(S["share_gaps_lt10s"])
    v["wiki_lt10_acc"] = pct(S["share_gaps_lt10s_account_weighted"])
    v["wiki_medmed"] = f"{S['median_of_account_median_gaps']:.0f}"
    v["wiki_cv"] = f2(S["median_cv"])
    v["wiki_near"] = pct(S["share_within10pct_of_own_median"])
    m = W["meta"]
    v["wiki_unlabelled"] = f"{m['n_unlabelled_rows']:,}"
    v["wiki_rows"] = f"{m['n_revision_rows']:,}"
    v["wiki_human_rows"] = str(m["n_human_handle_rows"])
    v["tick_P"] = f"{W['tick_P']:.0f}"
    val = W["periodicity_test_validation"]
    hs = [val[k]["reject_rate_p05"] for k in val if k.startswith("H|")]
    ts = [val[k]["reject_rate_p05"] for k in val if k.startswith("U-tick")]
    v["val_size_lo"], v["val_size_hi"] = pct(min(hs), 1), pct(max(hs), 1)
    v["val_pow_lo"], v["val_pow_hi"] = pct(min(ts), 1), pct(max(ts), 1)
    P = W["periodicity"]
    v["per_tested"], v["per_raw"], v["per_bh"] = str(P["n_tested"]), str(P["n_raw_p05"]), str(P["n_bh_sig"])
    v["per_bh_word"] = "none" if P["n_bh_sig"] == 0 else str(P["n_bh_sig"])
    v["per_raw_pct"] = pct(P["n_raw_p05"] / P["n_tested"], 1)
    # E0
    E0 = R["E0"]
    for f, k in (("F1", "f1"), ("F2", "f2"), ("F3", "f3"), ("Stack", "stack"),
                 ("Stack-noinbound", "stackni")):
        v[f"{k}_auc0"] = ci(E0[f"{f}|gb|naive"]["auc_u"])
        v[f"{k}_ba0"] = f2(E0[f"{f}|gb|naive"]["bal_acc"][0])
        v[f"{k}_auc0_lr"] = f2(E0[f"{f}|lr|naive"]["auc_u"][0])
    v["stack_auc0_pt"] = f2(E0["Stack|gb|naive"]["auc_u"][0])
    v["m_H"] = f"{R['params']['m_H']:g}"
    v["shuffle_auc"] = ci(R["sanity"]["label_shuffle_auc_u"])
    v["shuffle_macro"] = ci(R["sanity"]["label_shuffle_macro"])
    v["dur_auc"] = ci(R["sanity"]["duration_only_auc_u"])
    # E1
    E1 = R["E1"]
    v["joint_cost1"] = f2(E1["cost"][-1])
    v["joint_cost_max"] = f2(max(E1["cost"]))
    for f, k in (("F1", "f1"), ("F3", "f3"), ("Stack", "stack"), ("F2", "f2")):
        v[f"{k}_j1_naive"] = f2(E1["curves"][f"{f}|gb|naive"][-1][0])
        v[f"{k}_j1_adv"] = f2(E1["curves"][f"{f}|gb|adv"][-1][0])
        v[f"{k}_j09_naive"] = f2(E1["curves"][f"{f}|gb|naive"][-2][0])
    # E2
    fr = R["E2"]["frontier"]
    costs = list(R["E2"]["config_costs"].values())
    v["cfg_cost_min"], v["cfg_cost_max"] = f2(min(costs)), f2(max(costs))
    v["n_configs"] = str(R["E2"]["n_configs"])
    for f, k in (("F1", "f1"), ("F2", "f2"), ("F3", "f3"), ("Stack", "stack"),
                 ("Stack-noinbound", "stackni")):
        for trn in ("naive", "adv"):
            for b, bk in ((1.5, "b15"), (2.0, "b2")):
                r = row(fr, f"{f}|{trn}", b)
                v[f"{k}_{trn}_{bk}"] = ci(r["test_auc"])
                v[f"{k}_{trn}_{bk}_pt"] = f2(r["test_auc"][0])
                v[f"{k}_{trn}_{bk}_cost"] = f2(r["test_cost"])
        r = row(fr, f"{f}|naive", 2.0)
        v[f"{k}_advat_b2"] = f2(r["adv_model_auc_at_this_cfg"][0])
    cs = R["E2"]["c_star"]

    def cstar(key):
        c = cs[key]["c_star"]
        return "not reached (≤10×)" if c is None else f"{c:g}×"
    for f, k in (("F1", "f1"), ("F2", "f2"), ("F3", "f3"), ("Stack", "stack"),
                 ("Stack-noinbound", "stackni")):
        v[f"{k}_cstar_naive"] = cstar(f"{f}|naive")
        v[f"{k}_cstar_adv"] = cstar(f"{f}|adv")
    v["f3_cstar_never_share"] = pct(cs["F3|naive"]["share_never"])
    # E3
    E3 = R["E3"]
    nr = E3["n_required"]
    for f, k in (("F1", "f1"), ("F2", "f2"), ("F3", "f3"), ("Stack", "stack"),
                 ("Stack-noinbound", "stackni")):
        for trn in ("naive", "adv"):
            v[f"{k}_n_{trn}"] = nreq(nr[f"{f}|{trn}|unevaded"])
            v[f"{k}_n_{trn}_ev"] = nreq(nr[f"{f}|{trn}|h4cfg"])
    v["h4cfg"] = str(E3["h4cfg"])
    v["h4cost"] = f2(E3["h4cfg_cost_test"])
    st_adv = E3["curves"]["Stack|adv|h4cfg"]
    v["stack_adv_ev_ba200"] = f2(st_adv[-1]["bal_acc"][0])
    st_n = E3["curves"]["Stack|naive|h4cfg"]
    v["stack_naive_ev_ba200"] = f2(st_n[-1]["bal_acc"][0])
    v["stack_ba5_naive"] = f2(E3["curves"]["Stack|naive|unevaded"][0]["bal_acc"][0])
    v["stack_ba10_naive"] = f2(E3["curves"]["Stack|naive|unevaded"][1]["bal_acc"][0])
    # probe
    if Rp and "E2" in Rp:
        fp = Rp["E2"]["frontier"]
        v["probe_auc0"] = ci(Rp["E0"]["F3probe|gb|naive"]["auc_u"])
        v["probe_naive_b2"] = ci(row(fp, "F3probe|naive", 2.0)["test_auc"])
        v["probe_adv_b2"] = ci(row(fp, "F3probe|adv", 2.0)["test_auc"])
        v["probe_naive_b2_cost"] = f2(row(fp, "F3probe|naive", 2.0)["test_cost"])
        v["probe_cstar_naive"] = ("not reached (≤10×)" if Rp["E2"]["c_star"]["F3probe|naive"]["c_star"]
                                  is None else f"{Rp['E2']['c_star']['F3probe|naive']['c_star']:g}×")
        v["probe_n_naive"] = nreq(Rp["E3"]["n_required"]["F3probe|naive|unevaded"])
        v["sp_naive_b2"] = ci(row(fp, "Stack+probe|naive", 2.0)["test_auc"])
        v["sp_adv_b2"] = ci(row(fp, "Stack+probe|adv", 2.0)["test_auc"])
    # tick variant
    if Rt:
        v["tick_f2_auc0"] = ci(Rt["E0"]["F2|gb|naive"]["auc_u"])
        v["tick_f1_auc0"] = ci(Rt["E0"]["F1|gb|naive"]["auc_u"])
        v["tick_cost1"] = f2(Rt["E1"]["cost"][-1])
        cj = Rt["E1"]["c_star"]
        v["tick_cstar_f1"] = "not reached" if cj["F1|gb|naive"] is None else f"{cj['F1|gb|naive']:.2f}×"
        v["tick_cstar_stack"] = ("not reached" if cj["Stack|gb|naive"] is None
                                 else f"{cj['Stack|gb|naive']:.2f}×")
    # sensitivity
    sens = {}
    for d in sorted(os.listdir(RES)):
        if d.startswith("sens_") and os.path.exists(os.path.join(RES, d, "summary.json")):
            sens[d[5:]] = J(f"{d}/summary.json")
    if sens:
        def rng(key):
            vals = [s["E1"]["c_star"].get(key) for s in sens.values()]
            fin = [x for x in vals if x is not None]
            nn = sum(x is None for x in vals)
            s = f"{min(fin):.2f}–{max(fin):.2f}×" if fin else "not reached"
            return s + (f" ({nn} of {len(vals)} settings not reached)" if nn else "")
        v["n_sens"] = str(len(sens))
        _cs = [s["E1"]["c_star"].get("Stack|gb|naive") for s in sens.values()]
        _cs = [x for x in _cs if x is not None]
        v["sens_stack_lo"] = f"{round(min(_cs), 2):g}"
        v["sens_stack_hi"] = f"{round(max(_cs), 2):g}"
        v["sens_f1"] = rng("F1|gb|naive")
        v["sens_f3"] = rng("F3|gb|naive")
        v["sens_stack"] = rng("Stack|gb|naive")
        v["sens_stack_adv"] = rng("Stack|gb|adv")
        nice = {"default": "default", "mach_med-4": "4 s machine step",
                "m_H-20": "human median 20 s", "m_H-180": "human median 180 s",
                "s_H-1.0": "human spread 1.0", "s_H-2.0": "human spread 2.0",
                "m_op-15": "operator delay 15 s", "m_op-240": "operator delay 240 s",
                "m_H-20_s_H-1.0": "human 20 s / spread 1.0",
                "m_H-20_s_H-2.0": "human 20 s / spread 2.0",
                "m_H-180_s_H-1.0": "human 180 s / spread 1.0",
                "m_H-180_s_H-2.0": "human 180 s / spread 2.0"}
        resist = [(nice.get(k, k), s["E1"]["curves"]["Stack|gb|naive"][-1][0])
                  for k, s in sens.items() if s["E1"]["c_star"].get("Stack|gb|naive") is None]
        v["sens_resist"] = "; ".join(f"{n} (AUC {a:.2f})" for n, a in resist)
        v["n_resist"] = str(len(resist))
        v["sens_resist_lo"] = f"{min(a for _, a in resist):.2f}"
        v["sens_resist_hi"] = f"{max(a for _, a in resist):.2f}"
        c1 = [s["E1"]["cost"][-1] for s in sens.values()]
        v["sens_cost1"] = f"{min(c1):.2f}–{max(c1):.2f}×"
    # posthoc
    if PH:
        cd = PH["cost_distribution"]
        for k, nm in (("joint_1.0", "full"), ("h4cfg", "h4")):
            v[f"pc_{nm}_mean"] = f2(cd[k]["mean"])
            v[f"pc_{nm}_med"] = f2(cd[k]["median"])
            v[f"pc_{nm}_le1"] = pct(cd[k]["share_le1"])
            v[f"pc_{nm}_gt2"] = pct(cd[k]["share_gt2"])
            v[f"pc_{nm}_tot"] = f2(cd[k]["ratio_of_totals"])
            v[f"pc_{nm}_q90"] = f2(cd[k]["q90"])
        ab = PH["ablation_no_sub1"]
        v["ab_stack_adv_full"] = ci(ab["Stack|adv|joint_1.0"])
        v["ab_stack_adv_full_nosub1"] = ci(ab["Stack-nosub1|adv|joint_1.0"])
        v["ab_stack_adv_h4"] = ci(ab["Stack|adv|h4cfg"])
        v["ab_stack_adv_h4_nosub1"] = ci(ab["Stack-nosub1|adv|h4cfg"])
    # LLM arm
    v["llm_status"] = "NOT RUN" if not L else "run"
    # hypotheses table
    v["hyp_table"] = open(os.path.join(RES, "hypotheses.md")).read().strip()
    v["main_table"] = main_table(R)
    for name in ("report", "card"):
        tmpl = open(os.path.join(ROOT, "report", f"{name}.tmpl.md")).read()
        missing = sorted(set(re.findall(r"\{\{(\w+)\}\}", tmpl)) - set(v))
        if missing:
            sys.exit(f"{name}: missing values: {missing}")
        out = re.sub(r"\{\{(\w+)\}\}", lambda mm: v[mm.group(1)], tmpl)
        open(os.path.join(ROOT, "report", f"{name}.md"), "w").write(out)
    json.dump(v, open(os.path.join(RES, "report_values.json"), "w"), indent=1)
    print("report/report.md written;", len(v), "values")


def main_table(R):
    fr, E0, nr = R["E2"]["frontier"], R["E0"], R["E3"]["n_required"]
    names = {"F1": "F1 timing marginals", "F2": "F2 periodicity/regularity",
             "F3": "F3 causal response", "Stack-noinbound": "Stack, no inbound (F1+F2)",
             "Stack": "Stack, inbound visible (F1+F2+F3)"}
    lines = ["| Signal family | AUC, no evasion | AUC vs best evasion ≤1.5× | AUC vs best evasion ≤2× (realised cost) | same, adversarially trained | Events to BA ≥ 0.9 (naive / adv.) |",
             "|---|---|---|---|---|---|"]
    for f, nm in names.items():
        r15 = next(r for r in fr[f"{f}|naive"] if r["budget"] == 1.5)
        r2 = next(r for r in fr[f"{f}|naive"] if r["budget"] == 2.0)
        a2 = next(r for r in fr[f"{f}|adv"] if r["budget"] == 2.0)
        lines.append(
            f"| {nm} | {E0[f + '|gb|naive']['auc_u'][0]:.2f} | {r15['test_auc'][0]:.2f} | "
            f"{r2['test_auc'][0]:.2f} ({r2['test_cost']:.2f}×) | {a2['test_auc'][0]:.2f} "
            f"({a2['test_cost']:.2f}×) | {nreq(nr[f + '|naive|unevaded'])} / "
            f"{nreq(nr[f + '|adv|unevaded'])} |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
