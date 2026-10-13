"""Stated measurements against the reference measurements of PTB-XL+ (post hoc; added in the revision).

Run from the repository root:  python analysis/reference.py
Writes paper/generated/reference.tex (macros prefixed RM), paper/generated/table_reference.tex (the body of the
supplementary table) and analysis/reference_results.json. No API calls.

Needs two files of PTB-XL+ 1.0.1 (Strodthoff et al., Sci Data 2023; https://physionet.org/content/ptb-xl-plus/1.0.1/,
CC BY 4.0) in data/ptb-xl-plus/features/: 12sl_features.csv (GE Marquette 12SL) and unig_features.csv (University of
Glasgow ECG analysis program). Both give global measurements for every PTB-XL record.

The values that the model stated in the key findings of the test run (extracted as in posthoc.py: heart rate, PR
interval, QRS duration, QTc and frontal QRS axis) are compared with each program on the test records that have both
values, and the two programs with each other on the same records. Reported are the median and the 90th percentile of
the absolute difference, the mean difference (stated minus reference) with a 95% percentile bootstrap CI (the
resamples of the primary analysis) and the share of records within a tolerance.
For QRS duration, the share of records at or above 120 ms by a program whose stated value is also 120 ms or more
is given as well, and the mean difference by whether the printed output of the record's code contained a QRS label
(posthoc.sandbox). Axis differences are taken on the circle. QTc is Bazett's in all three sources (the prompt asks for it). 12SL gives the
frontal axis of the R wave, which is used as its QRS axis.
"""
import numpy as np
import pandas as pd

from common import GEN, OUT_JSON, ROOT, TEST, boots_for, ci, pct, preds, thousands, write_json, write_macros
from posthoc import sandbox, stated

FEATURES = ROOT / "data" / "ptb-xl-plus" / "features"
PROGRAMS = {"12sl": "12sl_features.csv", "unig": "unig_features.csv"}
# measure -> (label, unit, tolerance, column in 12SL, column in Uni-G)
MEASURES = {
    "hr": ("Heart rate", "/min", 5, "HR_Ventr_Global", "HR_Ventr_Global"),
    "pr": ("PR interval", "ms", 20, "PR_Int_Global", "PR_Int_Global"),
    "qrs": ("QRS duration", "ms", 10, "QRS_Dur_Global", "QRS_Dur_Global"),
    "qtc": ("QTc (Bazett)", "ms", 20, "QT_IntBazett_Global", "QT_IntBazett_Global"),
    "axis": ("Frontal QRS axis", "$^\\circ$", 15, "R_AxisFrontal_Global", "QRS_AxisFront_Global"),
}
NAMES = {"hr": "Hr", "pr": "Pr", "qrs": "Qrs", "qtc": "Qtc", "axis": "Axis"}   # in macro names
WIDE = 120   # ms: the QRS duration of complete bundle branch block in the prompt's criteria


def difference(a, b, what):
    d = np.asarray(a, float) - np.asarray(b, float)
    return (d + 180) % 360 - 180 if what == "axis" else d


def stats(d, tol, boots):
    """d: one difference per test record, NaN where a value is missing; boots: resamples of the test records."""
    ok = np.isfinite(d)
    a = np.abs(d[ok])
    return {"n": int(ok.sum()), "median_abs": float(np.median(a)), "p90_abs": float(np.percentile(a, 90)),
            "mean": float(d[ok].mean()), "mean_ci95": ci([np.nanmean(d[b]) for b in boots]),
            "within": float((a <= tol).mean())}


def signed(x):
    """One decimal with a sign, for math mode."""
    v = round(x, 1)
    return f"{'+' if v > 0 else ('-' if v < 0 else '')}{abs(v):.1f}"


def main():
    code = preds(TEST)
    ids = sorted(code.index)
    boots = boots_for(ids)
    printed_qrs = sandbox(TEST)[1].reindex(ids)["printed_qrs"].to_numpy(bool)
    ref = {}
    for prog, name in PROGRAMS.items():
        cols = sorted({m[3 if prog == "12sl" else 4] for m in MEASURES.values()})
        ref[prog] = pd.read_csv(FEATURES / name, usecols=["ecg_id"] + cols).set_index("ecg_id").reindex(ids)

    out = {"n_test": len(ids), "tolerance": {w: m[2] for w, m in MEASURES.items()}, "measures": {}}
    for what, (label, unit, tol, c12, cug) in MEASURES.items():
        s = code.loc[ids, "key_findings"].fillna("").apply(lambda t, w=what: stated(t, w)).to_numpy(float)
        r12, rug = ref["12sl"][c12].to_numpy(float), ref["unig"][cug].to_numpy(float)
        both = np.isfinite(s) & np.isfinite(r12) & np.isfinite(rug)   # the yardstick uses the same records
        out["measures"][what] = {
            "label": label, "n_stated": int(np.isfinite(s).sum()),
            "stated_vs_12sl": stats(difference(s, r12, what), tol, boots),
            "stated_vs_unig": stats(difference(s, rug, what), tol, boots),
            "unig_vs_12sl_same_records": stats(np.where(both, difference(rug, r12, what), np.nan), tol, boots),
            "unig_vs_12sl_all_test": stats(difference(rug, r12, what), tol, boots),
        }
        if what == "qrs":
            for prog, r in (("12sl", r12), ("unig", rug)):
                ok = np.isfinite(s) & np.isfinite(r)
                out["measures"][what][f"wide_by_{prog}"] = {
                    "n": int((ok & (r >= WIDE)).sum()), "stated_wide": float((s[ok & (r >= WIDE)] >= WIDE).mean()),
                    "n_narrow": int((ok & (r < WIDE)).sum()),
                    "stated_wide_in_narrow": float((s[ok & (r < WIDE)] >= WIDE).mean())}
                d = difference(s, r, what)
                out["measures"][what][f"by_printed_label_{prog}"] = {
                    "printed": stats(np.where(printed_qrs, d, np.nan), tol, boots),
                    "not_printed": stats(np.where(~printed_qrs, d, np.nan), tol, boots)}
    write_json(out, OUT_JSON / "reference_results.json")

    # --- table body -------------------------------------------------------------------------------
    pairs = [("stated_vs_12sl", "Stated, 12SL"), ("stated_vs_unig", "Stated, Uni-G"),
             ("unig_vs_12sl_same_records", "Uni-G, 12SL")]
    rows = ["% Generated by python analysis/reference.py", "\\begin{tabular}{llrcccc}", "\\toprule",
            "Measurement & Compared & $n$ & Median $|$difference$|$ & 90th pct. & Mean difference [95\\% CI] & "
            "Within tol.\\ (\\%) \\\\", "\\midrule"]
    for what, (label, unit, tol, _, _) in MEASURES.items():
        m = out["measures"][what]
        for i, (k, name) in enumerate(pairs):
            x = m[k]
            first = f"{label} ({unit}; $\\pm${tol})" if i == 0 else ""
            rows.append(" & ".join([first, name, thousands(x["n"]), f"{x['median_abs']:.1f}", f"{x['p90_abs']:.1f}",
                                    f"${signed(x['mean'])}$ [${signed(x['mean_ci95'][0])}$, ${signed(x['mean_ci95'][1])}$]", pct(x["within"])]) + " \\\\")
        rows.append("\\addlinespace")
    rows[-1] = "\\bottomrule"
    rows.append("\\end{tabular}")
    (GEN / "table_reference.tex").write_text("\n".join(rows) + "\n")

    # --- macros -----------------------------------------------------------------------------------
    macros = {}
    for what, m in out["measures"].items():
        n = NAMES[what]
        macros[f"RM{n}N"] = thousands(m["stated_vs_12sl"]["n"])
        macros[f"RM{n}Tol"] = MEASURES[what][2]
        for k, tag in (("stated_vs_12sl", "TwelveSL"), ("stated_vs_unig", "UniG"), ("unig_vs_12sl_same_records", "Programs")):
            macros[f"RM{n}{tag}Median"] = f"{m[k]['median_abs']:.1f}"
            macros[f"RM{n}{tag}Within"] = pct(m[k]["within"])
            macros[f"RM{n}{tag}Mean"] = signed(m[k]["mean"])
            macros[f"RM{n}{tag}MeanLow"] = signed(m[k]["mean_ci95"][0])
            macros[f"RM{n}{tag}MeanHigh"] = signed(m[k]["mean_ci95"][1])
    for prog, tag in (("12sl", "TwelveSL"), ("unig", "UniG")):
        w = out["measures"]["qrs"][f"wide_by_{prog}"]
        macros[f"RMWide{tag}N"] = w["n"]
        macros[f"RMWide{tag}Pct"] = pct(w["stated_wide"], 0)
        macros[f"RMWideInNarrow{tag}Pct"] = pct(w["stated_wide_in_narrow"])
        b = out["measures"]["qrs"][f"by_printed_label_{prog}"]
        macros[f"RMQrsPrinted{tag}Mean"] = signed(b["printed"]["mean"])
        macros[f"RMQrsNotPrinted{tag}Mean"] = signed(b["not_printed"]["mean"])
        macros[f"RMQrsPrinted{tag}N"] = thousands(b["printed"]["n"])
        macros[f"RMQrsNotPrinted{tag}N"] = thousands(b["not_printed"]["n"])
    write_macros(GEN / "reference.tex", macros,
                 "Stated measurements against the PTB-XL+ reference measurements (analysis/reference.py)")

    for what, m in out["measures"].items():
        print(f"{MEASURES[what][0]:18s} stated in {m['n_stated']:5d} of {len(ids)}  (tolerance {MEASURES[what][2]})")
        for k, name in pairs + [("unig_vs_12sl_all_test", "Uni-G, 12SL (all test)")]:
            x = m[k]
            print(f"    {name:24s} n {x['n']:5d}  median|d| {x['median_abs']:5.1f}  p90|d| {x['p90_abs']:6.1f}  "
                  f"mean d {x['mean']:+6.1f}  within {100 * x['within']:5.1f}%")
    for prog in ("12sl", "unig"):
        w = out["measures"]["qrs"][f"wide_by_{prog}"]
        print(f"QRS >= {WIDE} ms by {prog}: {w['n']} records, stated >= {WIDE} in {100 * w['stated_wide']:.1f}%; "
              f"below by {prog}: {w['n_narrow']} records, stated >= {WIDE} in {100 * w['stated_wide_in_narrow']:.1f}%")


if __name__ == "__main__":
    main()
