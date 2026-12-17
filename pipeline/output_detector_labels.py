"""Export binary runtime output detector labels for the frozen retained call inventory."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from pipeline.input_slice_conditions import FRAME

BASE = FRAME.parent.parent
RUNS = {
    "local": BASE / "2026-12-12-slice-runtime-guardrail-candidates-v1/summary.json",
    "binding_recovery": BASE / "2026-12-14-slice-coverage-recovery-v1.json",
    "caller": BASE / "2026-12-14-returned-output-callers-v1.json",
    "wrapper": BASE / "2026-12-14-nested-output-consumers-v2.json",
}
ACTIONS = {"rejection_branch", "output_assertion", "alternate_return"}


def evidence(run, data):
    if run == "local":
        for row in data["positive_findings"]:
            yield row["call_id"], row["mark"], row["slice_id"]
        return
    for cid, record in data["records"].items():
        if run == "binding_recovery":
            groups = record.get("output", {}).get("matches", [])
        elif run == "caller":
            groups = [s for entry in record["callers"] if entry["resolution"] == "lexical_direct"
                      for s in entry.get("slices", [])]
        else:
            groups = record.get("slices", [])
        for group in groups:
            for finding in group["findings"]:
                yield cid, finding["mark"], group["slice_id"]


def report():
    with FRAME.open(encoding="utf-8-sig", newline="") as stream:
        frame = [r["call_id"] for r in csv.DictReader(stream)]
    ids = set(frame)
    if len(ids) != len(frame):
        raise ValueError("Duplicate call IDs in frame")
    found = defaultdict(set)
    inputs = {}
    for key, path in {"frame": FRAME, **RUNS}.items():
        raw = path.read_bytes()
        inputs[key] = dict(path=path.relative_to(BASE).as_posix(), sha256=hashlib.sha256(raw).hexdigest())
        if key == "frame":
            continue
        for cid, mark, sid in evidence(key, json.loads(raw)):
            if cid not in ids:
                raise ValueError(f"Out-of-frame call ID: {cid}")
            if mark in ACTIONS:
                found[cid].add((key, mark, str(sid)))
    rows = []
    for cid in frame:
        hits = sorted(found.get(cid, ()))
        rows.append(dict(call_id=cid, label="Found" if hits else "Not Found",
                         matches=[dict(run=k, mark=m, slice_id=s) for k, m, s in hits]))
    return dict(frame_size=len(frame), counts=dict(Counter(r["label"] for r in rows)),
                inputs=inputs, calls=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    result = report()
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result["counts"])
