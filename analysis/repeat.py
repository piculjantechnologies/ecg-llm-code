"""Repeat run of the frozen configuration on validation records (post hoc; added in the revision).

Run from the repository root:  python analysis/repeat.py
Writes paper/generated/repeat.tex (macros prefixed RR) and analysis/repeat_results.json. No API calls.

runs/dev200b_v2 (development, before the freeze) and runs/dev200b_v2_repeat (after the test run) hold the frozen
prompt and configuration on the same 200 validation-fold records. The two runs are compared by macro AUROC, with
the paired bootstrap of the development table (the same resamples of the records), and by their probabilities:
the Pearson correlation per class, the mean absolute difference, the share of differences above 0.2 and the share
of records whose most probable class is the same. The difference between the runs includes any change in the
model as served between the two dates.
"""
import datetime as dt
import json

import numpy as np
from scipy.stats import pearsonr

from common import (GEN, LABELS, OUT_JSON, PROB_COLS, RUNS, boots_for, f2, f3, paired, pct, preds, s3, summary,
                    write_json, write_macros)

FIRST, REPEAT = RUNS / "dev200b_v2", RUNS / "dev200b_v2_repeat"
SAME = ("prompt_sha256", "split", "n_records", "ecg_ids")          # manifest entries that must agree
SAME_CONFIG = ("input", "model", "output", "examples", "prompt")   # and the experiment settings
LARGE = 0.2                                                        # a large change in a probability


def submitted(run_dir):
    """Time of the run's first batch submission."""
    batches = json.loads((run_dir / "batches.json").read_text())
    return min(dt.datetime.fromisoformat(b["started_utc"]) for b in batches)


def main():
    ma, mb = (json.loads((r / "manifest.json").read_text()) for r in (FIRST, REPEAT))
    for k in SAME:
        assert ma[k] == mb[k], f"the two runs differ in {k}"
    for k in SAME_CONFIG:
        assert ma["config"][k] == mb["config"][k], f"the two runs differ in config.{k}"

    a, b = preds(FIRST), preds(REPEAT)
    ids = sorted(a.index)
    assert ids == sorted(b.index)
    boots = boots_for(ids)
    first, repeat = summary(a, ids, boots), summary(b, ids, boots)
    diff = paired(b, a, ids, boots)            # repeat minus first

    pa, pb = a.loc[ids, PROB_COLS].to_numpy(float), b.loc[ids, PROB_COLS].to_numpy(float)
    d = np.abs(pb - pa)
    large = np.round(d, 9) > LARGE             # 0.55 - 0.35 is 0.20000000000000007 as a float: not above 0.2
    r = {l: float(pearsonr(pa[:, j], pb[:, j])[0]) for j, l in enumerate(LABELS)}
    t_first, t_repeat = submitted(FIRST), submitted(REPEAT)
    out = {
        "runs": {"first": FIRST.name, "repeat": REPEAT.name},
        "submitted_utc": {"first": t_first.isoformat(), "repeat": t_repeat.isoformat()},
        "days_apart": (t_repeat - t_first).total_seconds() / 86400,
        "n_records": len(ids), "n_probabilities": int(d.size),
        "first": first, "repeat": repeat, "repeat_minus_first": diff,
        "pearson_per_class": r,
        "mean_abs_diff": float(d.mean()), "median_abs_diff": float(np.median(d)),
        "mean_abs_diff_per_class": {l: float(d[:, j].mean()) for j, l in enumerate(LABELS)},
        "share_abs_diff_over_0.2": float(large.mean()),
        "share_same_top_class": float((pa.argmax(1) == pb.argmax(1)).mean()),
    }
    write_json(out, OUT_JSON / "repeat_results.json")

    macros = {
        "RRN": len(ids),
        "RRFirst": f3(first["macro_auroc"]),
        "RRRepeat": f3(repeat["macro_auroc"]),
        "RRRepeatLow": f3(repeat["macro_auroc_ci95"][0]), "RRRepeatHigh": f3(repeat["macro_auroc_ci95"][1]),
        "RRDiff": s3(diff["diff"]), "RRDiffLow": s3(diff["ci95"][0]), "RRDiffHigh": s3(diff["ci95"][1]),
        "RRPearsonMin": f2(min(r.values())), "RRPearsonMax": f2(max(r.values())),
        "RRMeanAbsDiff": f3(out["mean_abs_diff"]),
        "RROverPointTwoPct": pct(out["share_abs_diff_over_0.2"]),
        "RRTopSamePct": pct(out["share_same_top_class"], 0),
    }
    write_macros(GEN / "repeat.tex", macros,
                 "Repeat run of the frozen configuration on validation records (analysis/repeat.py)")
    print(f"first {first['macro_auroc']:.4f}, repeat {repeat['macro_auroc']:.4f}, "
          f"repeat - first {diff['diff']:+.4f} [{diff['ci95'][0]:+.4f}, {diff['ci95'][1]:+.4f}], "
          f"{out['days_apart']:.1f} days apart")
    for name, value in macros.items():
        print(f"  \\{name} = {value}")


if __name__ == "__main__":
    main()
