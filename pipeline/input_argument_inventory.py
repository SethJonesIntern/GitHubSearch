"""Inspect explicit call arguments in the retained frame and corroborate local conditions."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from pipeline import paths
from pipeline.input_slice_conditions import FRAME, MANIFEST, ROOT, predicates, reads
from pipeline.response_guardrail_slices import _rows, _safe_source
from pipeline.slice_guardrail_detector import source_hashes


def arguments(call):
    slots = [(f"positional_{i}", arg) for i, arg in enumerate(call.args)]
    slots.extend((kw.arg or "**kwargs", kw.value) for kw in call.keywords)
    return slots


def run():
    files = defaultdict(list)
    ids = set()
    for row in _rows(FRAME, ["call_id"]):
        files[row["repo"], row["rel_path"]].append(row)
        ids.add(row["call_id"])
    hits = defaultdict(list)
    lines = {}
    for hit in _rows(ROOT / "slice_call_hits.csv", ["call_id", "role"]):
        if hit["call_id"] in ids and hit["role"] == "argument":
            hits[hit["call_id"], hit["variable"]].append(hit["slice_id"])
            lines[hit["slice_id"]] = set()
    for row in _rows(ROOT / "slice_pdg_lines.csv.gz", ["slice_id", "line"]):
        if row["slice_id"] in lines:
            lines[row["slice_id"]].add(int(row["line"]))
    hashes = source_hashes(MANIFEST)
    counts = Counter()
    zero = []
    findings = []
    unresolved = {}
    for (repo, rel), rows in files.items():
        slug = repo.replace("/", "_")
        path = _safe_source(paths.REPOS_DIR, dict(repo_slug=slug, repo=repo, rel_path=rel))
        source = path.read_bytes() if path.is_file() else None
        if source is None or hashlib.sha256(source).hexdigest() != hashes.get(f"{slug}/{rel}"):
            unresolved.update({r["call_id"]: "unverified source" for r in rows})
            continue
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            unresolved.update({r["call_id"]: "source parse failure" for r in rows})
            continue
        parents = {n: p for p in ast.walk(tree) for n in ast.iter_child_nodes(p)}
        locations = defaultdict(list)
        for n in parents:
            if isinstance(n, ast.Call):
                terminal = getattr(n.func, "attr", getattr(n.func, "id", ""))
                locations[n.lineno, n.col_offset, terminal].append(n)
        for row in rows:
            cid = row["call_id"]
            matches = locations[int(row["call_line"]), int(row["call_col"]), row["pattern"].rsplit(".", 1)[-1]]
            if len(matches) != 1:
                unresolved[cid] = "missing or ambiguous call"
                continue
            call = matches[0]
            slots = arguments(call)
            if not slots:
                zero.append(dict(call_id=cid, expression=ast.unparse(call)))
                continue
            counts["explicit_arguments"] += 1
            variables = defaultdict(list)
            for slot, expr in slots:
                names = {n.id for n in ast.walk(expr) if isinstance(n, ast.Name)}
                for name in sorted(names):
                    if reads(expr, name):
                        variables[name].append(slot)
            counts["traceable_names"] += bool(variables)
            has_slice = False
            has_predicate = False
            has_supported = False
            for name, used_slots in variables.items():
                slices = [sid for sid in hits[cid, name] if call.lineno in lines[sid]]
                has_slice |= bool(slices)
                for pred in predicates(call, parents, name, range(1, call.lineno + 1)):
                    support = [sid for sid in slices if pred["line"] in lines[sid]]
                    has_predicate = True
                    has_supported |= bool(support)
                    findings.append(dict(call_id=cid, variable=name, slots=used_slots, **pred, slice_ids=support))
            counts["indexed_argument"] += has_slice
            counts["local_predicate"] += has_predicate
            counts["slice_supported_predicate"] += has_supported
    return dict(summary=dict(frame=len(ids), unresolved=len(unresolved), zero_arguments=len(zero), **counts),
                zero_argument_calls=zero, unresolved=unresolved, findings=findings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = run()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["summary"]))
