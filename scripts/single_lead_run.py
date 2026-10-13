"""Build the single-lead run (post hoc; added in the revision). Offline; run from the repository root:

    python scripts/single_lead_run.py                                   # writes runs/dev200b_v2_leadII
    python -m ecgcode upload  --run runs/dev200b_v2_leadII              # free
    python -m ecgcode submit  --run runs/dev200b_v2_leadII --max-usd 12 --budget-basis expected   # PAID
    python -m ecgcode collect --run runs/dev200b_v2_leadII

The pipeline (ecgcode/) writes 12-lead files and a message that announces a 12-lead recording. This script leaves
the pipeline, the configuration and the frozen prompt unchanged. It builds a normal run of the frozen configuration
on the 200 validation records of step 3(c) (protocol/dev200b_ids.txt, the records of runs/dev200b_v2 and
runs/dev200b_v2_repeat) and then changes two things in the run folder, before anything is uploaded or sent:

  - each record file keeps only the columns t_ms and II (the values as the pipeline wrote them);
  - in the user message, the sentence that describes the file says that only lead II is available, and the
    instruction to classify adds "as far as this one lead allows".

The system prompt is the frozen prompt, byte for byte; it still describes a 12-lead file, and the user message
corrects that. The manifest records the change under "single_lead".
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from ecgcode import runs  # noqa: E402
from ecgcode.config import load_config  # noqa: E402

RUN = Path("runs/dev200b_v2_leadII")
IDS = "protocol/dev200b_ids.txt"
LEAD = "II"
OLD_FILE = "The attached file {anon}.csv holds the raw 10-second 12-lead recording."
NEW_FILE = ("The attached file {anon}.csv holds a raw 10-second recording of lead " + LEAD + " only: its columns are "
            "t_ms and " + LEAD + ", and the other eleven leads are not available.")
OLD_TASK = "Classify it as described, then answer with the JSON object only."
NEW_TASK = "Classify it as described, as far as this one lead allows, then answer with the JSON object only."


def one_lead(csv_text):
    """The CSV text with the columns t_ms and LEAD only."""
    lines = csv_text.splitlines()
    header = lines[0].split(",")
    t, k = header.index("t_ms"), header.index(LEAD)
    out = [",".join((cells[t], cells[k])) for cells in (line.split(",") for line in lines)]
    return "\n".join(out) + "\n"


def main():
    manifest = runs.build_run(load_config(), RUN, "dev", include_ids=runs.read_ids(IDS))
    assert manifest["n_records"] == 200 and not manifest["config_diff_from_default"]
    for path in sorted((RUN / "files").glob("*.csv")):
        text = one_lead(path.read_text())
        assert text.splitlines()[0] == f"t_ms,{LEAD}" and len(text.splitlines()) == 5001
        path.write_text(text)
    requests = runs.load_requests(RUN)
    for r in requests:
        anon = r["record_ids"][0]
        block = r["params"]["messages"][0]["content"][0]
        old_file, old_task = OLD_FILE.format(anon=anon), OLD_TASK
        assert block["type"] == "text" and block["text"].count(old_file) == 1 and block["text"].count(old_task) == 1
        block["text"] = block["text"].replace(old_file, NEW_FILE.format(anon=anon)).replace(old_task, NEW_TASK)
    with open(RUN / "requests.jsonl", "w") as f:
        for r in requests:
            f.write(json.dumps(r) + "\n")
    manifest["single_lead"] = {"lead": LEAD, "file_columns": ["t_ms", LEAD],
                               "user_message": {"replaced": [OLD_FILE, OLD_TASK], "with": [NEW_FILE, NEW_TASK]},
                               "built_by": "scripts/single_lead_run.py"}
    (RUN / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Built {RUN}: {manifest['n_records']} records, lead {LEAD} only; prompt sha256 "
          f"{manifest['prompt_sha256'][:12]} (the frozen prompt)")
    print("  first message:", requests[0]["params"]["messages"][0]["content"][0]["text"])


if __name__ == "__main__":
    main()
