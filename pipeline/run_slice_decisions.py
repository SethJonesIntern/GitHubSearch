"""Replay the two output decision forms and export evidence by slice and method."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from collections import Counter, defaultdict
from pipeline import paths, slice_guardrail_detector as reader


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def table(path, fields, items):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(items)


def main(output):
    root = paths.ARTIFACTS_DIR
    old = root / "response_guardrail_slices"
    manifest = old / "2026-11-04-v1/manifest.json"
    methods = list(rows(old / "2026-11-12-method-prevalence-v1/methods.csv"))
    by_file = defaultdict(list)
    for m in methods:
        by_file[m["repo"], m["rel_path"]].append(m)
    calls = {r["call_id"]: r for r in rows(root / "slice_calls_by_call.csv") if r["code_kind"] == "production"}
    members = {}
    for cid, c in calls.items():
        matches = [m for m in by_file[c["repo"], c["rel_path"]]
                   if int(m["line"]) <= int(c["call_line"]) <= int(m["line_end"])]
        if matches:
            matches.sort(key=lambda m: int(m["line_end"]) - int(m["line"]))
            members[cid] = matches[0]["producer_method_id"]
    frame_counts = Counter(members.values())
    assert all(frame_counts[m["producer_method_id"]] == int(m["canonical_production_call_sites"]) for m in methods)
    grouped = defaultdict(lambda: defaultdict(list))
    eligible = set()
    for h in rows(root / "slice_call_hits.csv"):
        if h["call_id"] in calls and h["code_kind"] == "production" and h["is_duplicate"] == "0":
            grouped[h["repo"]][h["rel_path"],h["method"],h["variable"]].append(h)
            if h["role"] == "binding":
                eligible.add(h["call_id"])
    evidence, assessment = [], []
    assessed = set()
    for num, (repo, index) in enumerate(sorted(grouped.items()), 1):
        archive = root / "slices" / repo / "programs.jsonl"
        for source, record in reader.read_slices(archive):
            hits = reader.linked_hits(index, repo, source, record)
            counts = Counter(h["call_id"] for h in hits)
            for h in hits:
                if h["role"] != "binding":
                    continue
                cid = h["call_id"]
                if counts[cid] > 1:
                    result = "Unassessed: ambiguous slice identity."
                else:
                    try:
                        result = reader.output_result(record, h, manifest)
                    except SyntaxError:
                        result = "Unassessed: syntax error."
                base = dict(repo=h["call_repo"], file=h["rel_path"], method=h["enclosing_qname"],
                            frame_method_id=members.get(cid, ""), call_id=cid,
                            slice_id=h["slice_id"], variable=h["variable"])
                prefix = "Output decision evidence: "
                if result.startswith(prefix):
                    assessed.add(cid)
                    result = result.removeprefix(prefix)
                    if result != "none":
                        for finding in result.splitlines():
                            mark = finding.split(" (", 1)[0]
                            assert mark in {"output_assertion","rejection_branch","alternate_return","output_check"}, finding
                            evidence.append(dict(base,mark=mark,evidence=finding))
                    status = "assessed"
                else:
                    status = result
                assessment.append(dict(base,status=status))
        if num % 100 == 0:
            print(f"{num}/{len(grouped)} repositories processed",flush=True)
    output.mkdir(parents=True,exist_ok=False)
    fields = ["repo","file","method","frame_method_id","call_id","slice_id","variable"]
    table(output/"findings.csv",fields+["mark","evidence"],evidence)
    table(output/"slice_assessment.csv",fields+["status"],assessment)
    marks = defaultdict(set)
    for e in evidence:
        if e["frame_method_id"]:
            marks[e["frame_method_id"]].add(e["mark"])
    assessed_methods = {members[c] for c in assessed if c in members}
    method_rows = [dict(method_id=m["producer_method_id"], assessed_any=m["producer_method_id"] in assessed_methods,
                        marks="|".join(sorted(marks[m["producer_method_id"]])),
                        historical_runtime=m["runtime_category"]) for m in methods]
    table(output/"methods.csv",["method_id","assessed_any","marks","historical_runtime"],method_rows)
    action={"output_assertion","rejection_branch","alternate_return"}
    positive={m for m,v in marks.items() if v & action}
    previous={m["producer_method_id"] for m in methods if int(m["runtime_verified_count"])>0}
    summary = dict(production_calls=len(calls),calls_with_indexed_binding=len(eligible),assessed_calls=len(assessed),
                   frame_methods=len(methods),frame_with_binding=len({members[c] for c in eligible if c in members}),
                   frame_assessed= len(assessed_methods),
                   frame_mark_counts=dict(Counter(mark for v in marks.values() for mark in v)),
                   frame_any_decision=sum(bool(v) for v in marks.values()),frame_candidate_methods=len(positive),
                   frame_check_only=sum(v=={"output_check"} for v in marks.values()),
                   frame_overlaps_previous=len(previous & positive),previous_total=len(previous),
                   production_mark_rows=dict(Counter(e["mark"] for e in evidence)),
                   slice_status=dict(Counter(a["status"] for a in assessment)),
                   detector_sha256=hashlib.sha256(Path(reader.__file__).read_bytes()).hexdigest())
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main(Path(sys.argv[1]))
