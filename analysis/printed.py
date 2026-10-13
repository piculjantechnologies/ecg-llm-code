"""Stated measurements against the values that the model's code printed (post hoc; added in the revision).

Run from the repository root:  python analysis/printed.py
Writes paper/generated/printed.tex (macros prefixed SP), paper/generated/table_printed.tex (the body of the
supplementary table) and analysis/printed_results.json. No API calls. Needs the two PTB-XL+ files that
analysis/reference.py needs.

For heart rate, PR interval, QRS duration, QTc and frontal QRS axis, the value stated in the key findings of a test
record (extracted as in posthoc.py) is compared with the values that the record's code printed under the
measurement's own label, in any of its code runs. The printed output is free text written by the model's code, so
the labelled values are found with the patterns below, which cover the formats that occur in the test run. A
record's code may print several values under one label (per lead, per beat or per method, or a corrected value in a
later run); the stated value is compared with the nearest of them, so that a difference means that no value printed
under the label matched it. No plausibility range is applied to the printed values: a printed QTc of 850 ms is what
the code reported. Axis differences are taken on the circle.

Reported per measurement: the test records with a stated and a printed value, the median and the 90th percentile of
the absolute difference, and the share of records that differ by more than 5 and by more than 10 (ms, degrees or
beats per minute). For the records that differ by more than the limit (10; 5/min for heart rate), the medians of the
printed and of the stated values are given, and the number of records in which the stated value is closer than the
printed one to the value of each ECG program of PTB-XL+ (analysis/reference.py).

The JSON also holds two variants that the paper does not report: the last printed value in place of the nearest, and
printed values limited to the plausible range that posthoc.py uses for the stated values.
"""
import re

import numpy as np
import pandas as pd

from common import (GEN, OUT_JSON, TEST, custom_to_anon, key, pct, preds, results_lines, thousands, write_json,
                    write_macros)
from posthoc import PLAUSIBLE, stated
from reference import FEATURES, MEASURES as REFERENCE, NAMES, PROGRAMS, difference

N = r"([+-]?\d+(?:\.\d+)?)"
NUMS = re.compile(r"[+-]?\d+(?:\.\d+)?")
LABELS = {"hr": ("Heart rate", "/min"), "pr": ("PR interval", "ms"), "qrs": ("QRS duration", "ms"),
          "qtc": ("QTc", "ms"), "axis": ("Frontal QRS axis", "$^\\circ$")}
LIMIT = {"hr": 5, "pr": 10, "qrs": 10, "qtc": 10, "axis": 10}   # a record 'differs' beyond this
MAX_LINE = 600    # longer lines are rows of samples
MAX_NUMBERS = 8   # a QRS line with more numbers is a row of samples, not a measurement
NOT_A_DURATION = re.compile(r"\b(?:in|around|before|after|fine|pre)\s+$")   # the words before a QRS label


def hr_values(line):
    """'HR 94.9', 'n 10 HR 59.2 RR ...', 'RR [...] HR 56.2'."""
    return [mt.group(1) for mt in re.finditer(r"\b(?:HR|heart ?rate)\b\s*(?:\(?bpm\)?)?\s*[:=]?\s*" + N, line, re.I)]


def pr_values(line):
    """'PR 222', 'PR ms 154', 'PR approx 204'; not the per-lead PR-segment levels ('PR-0.03', 'PR base [...]')."""
    return [mt.group(1) for mt in
            re.finditer(r"\bPR(?:\s+(?:approx|ms|\(ms\)|interval|int))*\s*[:=]?\s+" + N + r"(?![\d.])", line)]


def qrs_values(line):
    """Numbers printed as the QRS duration."""
    if len(NUMS.findall(line)) > MAX_NUMBERS:
        return []
    out = []
    # 'QRS on/off ms -38 28 dur 66', 'QRS on -38 off 20 dur 58'
    for mt in re.finditer(r"QRS[^\n]*?\bdur\w*\s*(?:\(?ms\)?)?\s*[:=]?\s*" + N + r"(?!\s*[+-]?\d)", line):
        out.append(mt.group(1))
    # 'QRSdur 90', 'QRSd 94'
    for mt in re.finditer(r"\bQRSd(?:ur)?\w*\s*(?:\(?ms\)?)?\s*[:=]?\s*" + N + r"(?!\s*[+-]?\d)", line):
        out.append(mt.group(1))
    # one number after the label: 'QRS 80', 'QRS ms 94', 'on -40 off 40 QRS 80', 'QRS 100 on 270 off 320';
    # not a number that describes something else ('P peak ms before QRS 128', 'fine QRS 2ms steps', 'QRS 284 None 78')
    for mt in re.finditer(r"(?<![A-Za-z-])QRS(?:\s+approx)?\s*(?:\(?ms\)?)?\s*[:=]?\s*" + N
                          + r"(?!\s*[+-]?\d)(?![\d.])(?!\s*None)(?!ms\b)", line):
        if not NOT_A_DURATION.search(line[:mt.start()]):
            out.append(mt.group(1))
    # three numbers after the label, one of them the difference of the other two (in ms, or in samples of 2 ms):
    # 'QRS -52 32 84', 'QRS on off 277 323 92', 'QRS ms 44 295 317', 'QRS on off dur 275 320 90'
    mt = re.search(r"(?<![A-Za-z-])QRS(?:\s+approx)?(?:\s+on\s*[/,]?\s*off)?(?:\s+dur)?(?:\s*\(?ms\)?)?\s*[:=]?\s*"
                   + N + r"[ ,]+" + N + r"[ ,]+" + N + r"(?:\s*ms)?\s*$", line)
    if mt and not out:
        a, b, d = (float(x) for x in mt.groups())
        if abs((b - a) - d) < 1.5 or abs(2 * (b - a) - d) < 1.5:
            out.append(mt.group(3))
        elif abs(2 * (d - b) - a) < 1.5 or abs((d - b) - a) < 1.5:
            out.append(mt.group(1))
    return out


def qtc_values(line):
    """'QT 484 QTc 500.99', 'V2 QT 340 QTc 370.05'."""
    return [mt.group(1) for mt in re.finditer(r"\bQTc\w*\s*(?:\(\w+\))?\s*[:=]?\s*" + N, line)]


def axis_values(line):
    """'axis 77.9', 'axis area -25.3', 'axis2 -8.2', 'axis -22.0 -22.0', 'axis 2.07 alt 3.52'; not a P or T axis."""
    out = []
    for mt in re.finditer(r"(?<![PT] )(?<![PT]_)(?<![PT]-)\b(?:[Aa]xis\w*|alt)\b(?:\s+(?:area|amp|net|peak))?\s*[:=]?\s*"
                          + N + r"(?:\s+" + N + r")?(?![\d.])", line):
        out.extend(g for g in mt.groups() if g is not None)
    return out


EXTRACT = {"hr": hr_values, "pr": pr_values, "qrs": qrs_values, "qtc": qtc_values, "axis": axis_values}


def outputs(run_dir):
    """ecg_id -> the printed output (stdout) of each code run of the record, in order."""
    c2a, k = custom_to_anon(run_dir), key(run_dir)
    out = {}
    for r in results_lines(run_dir):
        if r.get("type") != "succeeded":
            continue
        outs = []
        for b in r.get("content", []):
            if str(b.get("type", "")).endswith("_tool_result"):
                c = b.get("content", {})
                if isinstance(c, dict):
                    outs.append(str(c.get("stdout", "")))
        out[k[c2a[r["custom_id"]]]] = outs
    return out


def printed(outs, what, plausible=False):
    """The values printed under the measurement's label, in the order of printing."""
    lo, hi = PLAUSIBLE[what]
    vals = []
    for o in outs:
        for line in o.splitlines():
            if len(line) > MAX_LINE:
                continue
            for g in EXTRACT[what](line):
                v = float(g)
                if not plausible or lo <= v <= hi:
                    vals.append(v)
    return vals


def nearest(s, vals, what):
    return min(vals, key=lambda v: abs(float(difference(s, v, what))))


def spread(d):
    a = np.abs(np.asarray(d, float))
    return {"n": int(len(a)), "median_abs": float(np.median(a)), "p90_abs": float(np.percentile(a, 90)),
            "over_5": float((a > 5).mean()), "over_10": float((a > 10).mean())}


def main():
    code = preds(TEST)
    ids = sorted(code.index)
    outs = outputs(TEST)
    assert sorted(outs) == ids
    ref = {}
    for prog, name in PROGRAMS.items():
        cols = sorted({m[3 if prog == "12sl" else 4] for m in REFERENCE.values()})
        ref[prog] = pd.read_csv(FEATURES / name, usecols=["ecg_id"] + cols).set_index("ecg_id").reindex(ids)

    out = {"n_test": len(ids), "limit": LIMIT, "measures": {}}
    for what, (label, unit) in LABELS.items():
        s = {e: stated(str(code.loc[e, "key_findings"]) if pd.notna(code.loc[e, "key_findings"]) else "", what)
             for e in ids}
        vals = {e: printed(outs[e], what) for e in ids}
        both = [e for e in ids if np.isfinite(s[e]) and vals[e]]
        near = {e: nearest(s[e], vals[e], what) for e in both}
        d = np.array([float(difference(s[e], near[e], what)) for e in both])
        m = {"label": label, "n_stated": int(sum(np.isfinite(s[e]) for e in ids)),
             "n_printed": int(sum(bool(vals[e]) for e in ids)),
             "several_printed": float(np.mean([len({round(v, 1) for v in vals[e]}) > 1 for e in both])),
             **spread(d)}
        # the records that differ: which of the two values is closer to each program's value
        differ = [e for e, x in zip(both, d) if abs(x) > LIMIT[what]]
        m["differ"] = {"n": len(differ), "share": len(differ) / len(both),
                       "stated_above_printed": int(sum(s[e] > near[e] for e in differ)) if what != "axis" else None,
                       "printed_median": float(np.median([near[e] for e in differ])),
                       "stated_median": float(np.median([s[e] for e in differ])),
                       "printed_outside_plausible": int(sum(not PLAUSIBLE[what][0] <= near[e] <= PLAUSIBLE[what][1]
                                                            for e in differ))}
        for prog in PROGRAMS:
            r = ref[prog][REFERENCE[what][3 if prog == "12sl" else 4]]
            have = [e for e in differ if np.isfinite(r[e])]
            ds = np.array([abs(float(difference(s[e], r[e], what))) for e in have])
            dp = np.array([abs(float(difference(near[e], r[e], what))) for e in have])
            m["differ"][f"vs_{prog}"] = {"n": len(have), "stated_closer": int((ds < dp).sum()),
                                         "printed_closer": int((dp < ds).sum()), "tie": int((ds == dp).sum()),
                                         "stated_median_abs": float(np.median(ds)),
                                         "printed_median_abs": float(np.median(dp))}
        # variants, for information
        m["variant_last_printed"] = spread([float(difference(s[e], vals[e][-1], what)) for e in both])
        pv = {e: printed(outs[e], what, plausible=True) for e in ids}
        pb = [e for e in ids if np.isfinite(s[e]) and pv[e]]
        m["variant_plausible_only"] = spread([float(difference(s[e], nearest(s[e], pv[e], what), what)) for e in pb])
        out["measures"][what] = m
    write_json(out, OUT_JSON / "printed_results.json")

    # --- table body -------------------------------------------------------------------------------
    num = lambda x: f"${x:.0f}$"   # noqa: E731  (math mode: a true minus sign)
    rows = ["% Generated by python analysis/printed.py", "\\begin{tabular}{lrccccrcccc}", "\\toprule",
            " & & \\multicolumn{4}{c}{$|$Stated $-$ printed$|$} & "
            "\\multicolumn{5}{c}{Records that differ by more than the limit} \\\\",
            "\\cmidrule(lr){3-6}\\cmidrule(lr){7-11}",
            " & & & & & & & \\multicolumn{2}{c}{Median value} & \\multicolumn{2}{c}{Stated closer to} \\\\",
            "\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}",
            "Measurement & $n$ & Median & 90th pct. & $>$5 (\\%) & $>$10 (\\%) & $n$ & Printed & Stated & "
            "12SL & Uni-G \\\\", "\\midrule"]
    for what, (label, unit) in LABELS.items():
        m = out["measures"][what]
        x = m["differ"]
        closer = [f"{x[f'vs_{p}']['stated_closer']} of {x[f'vs_{p}']['n']}" for p in PROGRAMS]
        rows.append(" & ".join([f"{label} ({unit})", thousands(m["n"]), f"{m['median_abs']:.1f}",
                                f"{m['p90_abs']:.1f}", pct(m["over_5"]), pct(m["over_10"]), thousands(x["n"]),
                                num(x["printed_median"]), num(x["stated_median"])] + closer) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "table_printed.tex").write_text("\n".join(rows) + "\n")

    # --- macros -----------------------------------------------------------------------------------
    macros = {}
    for what, m in out["measures"].items():
        n = NAMES[what]
        macros[f"SP{n}N"] = thousands(m["n"])
        macros[f"SP{n}Limit"] = LIMIT[what]
        macros[f"SP{n}DifferN"] = thousands(m["differ"]["n"])
        macros[f"SP{n}DifferPct"] = pct(m["differ"]["share"])
        macros[f"SP{n}PrintedMedian"] = f"{m['differ']['printed_median']:.0f}"
        macros[f"SP{n}StatedMedian"] = f"{m['differ']['stated_median']:.0f}"
        for prog, tag in (("12sl", "TwelveSL"), ("unig", "UniG")):
            v = m["differ"][f"vs_{prog}"]
            macros[f"SP{n}Closer{tag}Pct"] = pct(v["stated_closer"] / v["n"], 0)
    for tag in ("TwelveSL", "UniG"):   # the three intervals
        shares = [int(macros[f"SP{NAMES[w]}Closer{tag}Pct"]) for w in ("pr", "qrs", "qtc")]
        macros[f"SPIntervalCloser{tag}Min"], macros[f"SPIntervalCloser{tag}Max"] = min(shares), max(shares)
    write_macros(GEN / "printed.tex", macros,
                 "Stated measurements against the values the code printed (analysis/printed.py)")

    for what, m in out["measures"].items():
        x = m["differ"]
        print(f"{m['label']:17s} stated {m['n_stated']:5d}  printed {m['n_printed']:5d}  both {m['n']:5d}  "
              f"median|d| {m['median_abs']:5.1f}  p90 {m['p90_abs']:6.1f}  >5 {100 * m['over_5']:5.1f}%  "
              f">10 {100 * m['over_10']:5.1f}%")
        print(f"    differ by more than {LIMIT[what]}: {x['n']} ({100 * x['share']:.1f}%), printed median "
              f"{x['printed_median']:.1f}, stated median {x['stated_median']:.1f}; stated closer to 12SL in "
              f"{x['vs_12sl']['stated_closer']} of {x['vs_12sl']['n']}, to Uni-G in "
              f"{x['vs_unig']['stated_closer']} of {x['vs_unig']['n']}")
        print(f"    variants: last printed value >10 {100 * m['variant_last_printed']['over_10']:.1f}%; "
              f"plausible printed values only (n {m['variant_plausible_only']['n']}) >10 "
              f"{100 * m['variant_plausible_only']['over_10']:.1f}%")


if __name__ == "__main__":
    main()
