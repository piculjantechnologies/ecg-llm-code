"""The use of inter-beat intervals in the code and in the key findings (post hoc; added in the revision).

Run from the repository root:  python analysis/rhythm.py
Writes paper/generated/rhythm.tex (macros prefixed IB) and analysis/rhythm_results.json. No API calls.

Three counts on the test run that the other post hoc analyses do not give:
  - the records whose code printed RR intervals under an RR label, or a heart rate (the pattern of printed.py);
  - the records whose key findings describe the rhythm, with any of these terms: sinus, atrial fibrillation or
    flutter, regular or irregular, premature or ectopic, bigeminy or trigeminy, paced, junctional, tachycardia or
    bradycardia, or the word rhythm itself;
  - the records whose key findings name premature beats (premature, ectopic, early or extra beats, ectopy,
    extrasystoles, PVCs, PACs, bigeminy, trigeminy or couplets; an ectopic atrial rhythm is not counted), among the
    records with and without extra beats noted in the PTB-XL metadata (the field extra_beats, as in the subgroup
    analysis of posthoc.py).
What rests on beat morphology (median beats, stated intervals and axes, their agreement with the references) is
counted in posthoc.py, reference.py and printed.py.
"""
import re

from common import GEN, OUT_JSON, TEST, meta, pct, preds, thousands, write_json, write_macros
from printed import hr_values, outputs

RR_PRINTED = re.compile(r"\b(?:RR|rr)\b[^\n]{0,14}?[\[\d]")   # 'RR [926. 888. ...]', 'RR 440 1022 147.4'
RHYTHM = re.compile(r"\bsinus\b|fibrillation|flutter|\b(?:ir)?regular|rhythm|premature|ectopi|bigemin|trigemin"
                    r"|\bpac(?:ed|ing|emaker)|tachycardia|bradycardia|junctional", re.I)
PREMATURE = re.compile(r"premature|ectopy|ectopics\b|ectopic\s+(?:or\s+\w+\s+)?beat|extrasystol|\bPVCs?\b|\bPACs?\b"
                       r"|\bS?VES\b|bigemin|trigemin|couplet"
                       r"|early beat|extra beat|early (?:narrow|wide|supraventricular|ventricular|atrial)", re.I)
NOT_PREMATURE = re.compile(r"(?:\bno\b|\bnot\b|without|absence of)\s+(?:\w+\s+){0,3}"
                           r"(?:premature|ectop|extrasystol|early beat|extra beat)", re.I)


def names_premature(text):
    return bool(PREMATURE.search(text)) and not NOT_PREMATURE.search(text)


def main():
    code = preds(TEST)
    ids = sorted(code.index)
    outs = outputs(TEST)
    assert sorted(outs) == ids
    text = code.loc[ids, "key_findings"].fillna("").astype(str)
    extra = meta().loc[ids, "extra_beats"].notna()

    rr = [bool(RR_PRINTED.search("\n".join(outs[e]))) for e in ids]
    hr = [any(hr_values(line) for o in outs[e] for line in o.splitlines()) for e in ids]
    either = [a or b for a, b in zip(rr, hr)]
    # the paper says 'in every record'
    assert all(either), "a record printed neither RR intervals nor a heart rate: change the sentence in Section 3.1"
    rhythm = text.apply(lambda t: bool(RHYTHM.search(t)))
    premature = text.apply(names_premature)

    n = len(ids)
    out = {"n_test": n, "rr_printed": int(sum(rr)), "hr_printed": int(sum(hr)), "rr_or_hr_printed": int(sum(either)),
           "rhythm_named": int(rhythm.sum()),
           "premature_named": {"extra_beats_noted": {"n": int(extra.sum()), "named": int(premature[extra].sum())},
                               "not_noted": {"n": int((~extra).sum()), "named": int(premature[~extra].sum())}}}
    write_json(out, OUT_JSON / "rhythm_results.json")
    p = out["premature_named"]
    write_macros(GEN / "rhythm.tex", {
        "IBRRPrintedPct": pct(sum(rr) / n), "IBRhythmNamedPct": pct(rhythm.mean()),
        "IBExtraN": thousands(p["extra_beats_noted"]["n"]),
        "IBPrematureExtraPct": pct(p["extra_beats_noted"]["named"] / p["extra_beats_noted"]["n"]),
        "IBPrematureOtherPct": pct(p["not_noted"]["named"] / p["not_noted"]["n"]),
    }, "The use of inter-beat intervals in the code and in the key findings (analysis/rhythm.py)")
    print(f"RR intervals printed {sum(rr)} ({100 * sum(rr) / n:.1f}%), heart rate printed {sum(hr)}, either {sum(either)} "
          f"of {n}; rhythm named {int(rhythm.sum())} ({100 * rhythm.mean():.1f}%)")
    print(f"premature beats named in {p['extra_beats_noted']['named']} of {p['extra_beats_noted']['n']} with extra "
          f"beats noted, in {p['not_noted']['named']} of {p['not_noted']['n']} without")


if __name__ == "__main__":
    main()
