"""Reassess previously uncovered retained sites using verified source and saved slice IDs."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from pipeline.input_argument_inventory import arguments
from pipeline.input_slice_conditions import FRAME, MANIFEST, ROOT, reads
from pipeline.input_slice_decisions import trace
from pipeline.response_guardrail_slices import _rows, _safe_source
from pipeline import paths
from pipeline.slice_guardrail_detector import describe, source_hashes, trace_decisions

INPUT = FRAME.parent.parent / "2026-12-14-input-slice-decisions-v1.json"
OUTPUT = ROOT / "slice_decisions/branch-followup-run/slice_assessment.csv"
COMPS = (ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp)


def input_slots(call, name):
    slots = []
    for label, expr in arguments(call):
        if reads(expr, name):
            slots.append(label)
        elif isinstance(expr, COMPS) and reads(expr.generators[0].iter, name):
            slots.append(label + ":comprehension_iterable")
    if isinstance(call.func, ast.Attribute):
        receiver = call.func.value
        if isinstance(receiver, ast.Name) and receiver.id == name:
            slots.append("receiver")
        if isinstance(receiver, ast.Call) and any(reads(x, name) for _, x in arguments(receiver)):
            slots.append("receiver_construction_argument")
    return slots


def output_binding(call, parents):
    node = call
    projection = False
    while node in parents:
        p = parents[node]
        if isinstance(p, ast.Await):
            node = p
        elif isinstance(p, (ast.Attribute, ast.Subscript)) and p.value is node:
            projection = True
            node = p
        else:
            break
    p = parents.get(node)
    if isinstance(p, (ast.For, ast.AsyncFor)) and p.iter is node and isinstance(p.target, ast.Name):
        return "iteration_item", p.target.id, p.body
    if isinstance(p, (ast.Assign, ast.AnnAssign)) and p.value is node:
        targets = p.targets if isinstance(p, ast.Assign) else [p.target]
        if len(targets) == 1 and isinstance(targets[0], ast.Name):
            suite = next(s for _, s in ast.iter_fields(parents[p]) if isinstance(s, list) and p in s)
            return "assigned_projection" if projection else "assigned_result", targets[0].id, suite[suite.index(p)+1:]
    return None


def run():
    frame = {r["call_id"]: r for r in _rows(FRAME, ["call_id"])}
    prior_input = set(json.loads(INPUT.read_text(encoding="utf-8"))["assessed_call_ids"]) & frame.keys()
    prior_output = {r["call_id"] for r in _rows(OUTPUT, ["call_id", "status"])
                    if r["status"] == "assessed" and r["call_id"] in frame}
    missing = frame.keys() - (prior_input & prior_output)
    hits = defaultdict(list)
    methods = set()
    for h in _rows(ROOT / "slice_call_hits.csv", ["call_id"]):
        if h["call_id"] in missing:
            hits[h["call_id"]].append(h)
            if h["call_id"] not in prior_input:
                methods.add((h["repo"], h["rel_path"], h["method"]))
    lines = {h["slice_id"]: set() for rows in hits.values() for h in rows}
    siblings = defaultdict(lambda: defaultdict(list))
    for item in _rows(ROOT / "slice_index.csv", ["method"]):
        key = item["repo"], item["rel_path"], item["method"]
        if key in methods:
            siblings[key][item["variable"]].append(item["slice_id"])
            lines.setdefault(item["slice_id"], set())
    for item in _rows(ROOT / "slice_pdg_lines.csv.gz", ["slice_id", "line"]):
        if item["slice_id"] in lines:
            lines[item["slice_id"]].add(int(item["line"]))
    groups = defaultdict(list)
    for cid in sorted(missing):
        r = frame[cid]
        groups[r["repo"], r["rel_path"]].append(cid)
    records = {}
    hashes = source_hashes(MANIFEST)
    for (repo, rel), group in groups.items():
        slug = repo.replace("/", "_")
        path = _safe_source(paths.REPOS_DIR, dict(repo_slug=slug, repo=repo, rel_path=rel))
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != hashes.get(f"{slug}/{rel}"):
            raise ValueError(f"Source differs from frozen snapshot: {path}")
        tree = ast.parse(source)
        parents = {n: p for p in ast.walk(tree) for n in ast.iter_child_nodes(p)}
        locations = defaultdict(list)
        for n in parents:
            if isinstance(n, ast.Call):
                locations[n.lineno, n.col_offset, getattr(n.func, "attr", getattr(n.func, "id", ""))].append(n)
        numbering = range(1, len(source.splitlines()) + 1)
        for cid in group:
            r = frame[cid]
            call, = locations[int(r["call_line"]), int(r["call_col"]), r["pattern"].rsplit(".", 1)[-1]]
            owner = call
            while owner in parents and not isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                owner = parents[owner]
            local = [h for h in hits[cid] if h["method"] == getattr(owner, "name", None)
                     and call.lineno in lines[h["slice_id"]]]
            record = records[cid] = {}
            if cid not in prior_input:
                roots = []
                for h in local:
                    name, sid = h["variable"], h["slice_id"]
                    slots = input_slots(call, name)
                    if slots:
                        events = trace(call, name, sid, parents, siblings[slug, rel, h["method"]], lines)
                        roots.append(dict(slice_id=sid, variable=name, slots=slots, evidence=events))
                record["input"] = dict(status="recovered" if roots else "no_supported_input_slice", roots=roots)
            if cid not in prior_output:
                matches = []
                bound = output_binding(call, parents)
                if bound:
                    route, name, body = bound
                    for h in local:
                        sid = h["slice_id"]
                        if h["variable"] != name:
                            continue
                        flow = trace_decisions(body, {name: ("model", (f"{name} [{route}, call {call.lineno}]",))},
                                               numbering, lines[sid], verified=True)
                        findings = [dict(mark=f["mark"], detail=describe(f)) for f in flow]
                        matches.append(dict(slice_id=sid, variable=name, route=route, findings=findings))
                record["output"] = dict(status="recovered" if matches else "unresolved",
                                        source_form=r["output_form"], supported_binding=bound[0] if bound else None,
                                        matches=matches)
    summary = {"frame": len(frame)}
    for arm, prior in (("input", prior_input), ("output", prior_output)):
        recovered = [v[arm] for v in records.values() if arm in v and v[arm]["status"] == "recovered"]
        total = len(prior) + len(recovered)
        if arm == "output":
            candidates = sum(any(f["mark"] in {"output_assertion", "alternate_return", "rejection_branch"}
                                 for m in v["matches"] for f in m["findings"]) for v in recovered)
        else:
            candidates = sum(any(e["kind"] in {"assertion", "conditional_reassignment", "early_exit"}
                                 for m in v["roots"] for e in m["evidence"]) for v in recovered)
        summary[arm] = dict(previous=len(prior), recovered=len(recovered), assessed=total,
                            unresolved=len(frame)-total, newly_identified_action_candidates=candidates)
    return dict(summary=summary, records=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = run()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["summary"]))
