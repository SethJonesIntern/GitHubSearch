"""Find local pre-call predicates on named arguments in saved Joern slices."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from pipeline import paths
from pipeline.response_guardrail_slices import _rows, _safe_source
from pipeline.slice_guardrail_detector import source_hashes

ROOT = paths.ARTIFACTS_DIR
FRAME = ROOT / "test_code_ratio/2026-12-12-retained-statistics-v1/production_calls.csv"
MANIFEST = ROOT / "response_guardrail_slices/2026-11-04-v1/manifest.json"


def reads(node, name):
    if isinstance(node, ast.Name):
        return node.id == name and isinstance(node.ctx, ast.Load)
    if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        return False
    if isinstance(node, ast.Call):
        args = [*node.args, *(kw.value for kw in node.keywords)]
        if isinstance(node.func, ast.Attribute):
            args.append(node.func.value)
        return any(reads(arg, name) for arg in args)
    return any(reads(child, name) for child in ast.iter_child_nodes(node))


def writes(node, name):
    for child in ast.walk(node):
        if isinstance(child, (ast.Name, ast.Subscript, ast.Attribute)) and isinstance(child.ctx, (ast.Store, ast.Del)):
            if isinstance(child, ast.Name) and child.id == name:
                return True
            if not isinstance(child, ast.Name) and reads(child.value, name):
                return True
    return False


def predicates(call, parents, name, selected):
    """Walk backward through same-suite predecessors and enclosing if arms."""
    found = []

    def inspect(stmt, relation):
        if isinstance(stmt, (ast.Assert, ast.If)) and stmt.lineno in selected and reads(stmt.test, name):
            found.append(dict(line=stmt.lineno, predicate=ast.unparse(stmt.test), relation=relation))

    node = call
    while node in parents:
        parent = parents[node]
        if isinstance(parent, (ast.Lambda, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)):
            break
        if isinstance(node, ast.stmt):
            suite = next((s for _, s in ast.iter_fields(parent) if isinstance(s, list) and node in s), [])
            for prev in reversed(suite[:suite.index(node)] if suite else []):
                if writes(prev, name):
                    return found
                inspect(prev, "preceding_assert" if isinstance(prev, ast.Assert) else "preceding_if")
            if not isinstance(parent, ast.If):
                break
            if writes(parent.test, name):
                break
            inspect(parent, "enclosing_true_arm" if node in parent.body else "enclosing_false_arm")
        node = parent
    return found


def run():
    calls = {row["call_id"]: row for row in _rows(FRAME, ["call_id"])}
    by_file = defaultdict(list)
    wanted = {}
    for hit in _rows(ROOT / "slice_call_hits.csv", ["call_id", "role"]):
        if hit["call_id"] in calls and hit["role"] == "argument" and hit["is_duplicate"] == "0":
            by_file[hit["repo"], hit["rel_path"]].append(hit)
            wanted[hit["slice_id"]] = set()
    for row in _rows(ROOT / "slice_pdg_lines.csv.gz", ["slice_id", "line"]):
        if row["slice_id"] in wanted:
            wanted[row["slice_id"]].add(int(row["line"]))
    hashes = source_hashes(MANIFEST)
    statuses = Counter()
    assessed = set()
    findings = []
    for (slug, rel), hits in sorted(by_file.items()):
        path = _safe_source(paths.REPOS_DIR, dict(repo_slug=slug, repo=hits[0]["call_repo"], rel_path=rel))
        source = path.read_bytes() if path.is_file() else None
        if source is None or hashlib.sha256(source).hexdigest() != hashes.get(f"{slug}/{rel}"):
            statuses["source_unverified"] += len(hits)
            continue
        try:
            tree = ast.parse(source, filename=str(path))
        except (SyntaxError, ValueError):
            statuses["source_unparseable"] += len(hits)
            continue
        parents = {n: p for p in ast.walk(tree) for n in ast.iter_child_nodes(p)}
        locations = {(n.lineno, n.col_offset): n for n in parents if isinstance(n, ast.Call)}
        for hit in hits:
            cid, sid, name = hit["call_id"], hit["slice_id"], hit["variable"]
            row = calls[cid]
            call = locations.get((int(row["call_line"]), int(row["call_col"])))
            if (not call or call.lineno not in wanted[sid] or
                    getattr(call.func, "attr", getattr(call.func, "id", "")) != row["pattern"].rsplit(".", 1)[-1]):
                statuses["unverified_call"] += 1
                continue
            slots = [f"positional_{i}" for i, arg in enumerate(call.args) if isinstance(arg, ast.Name) and arg.id == name]
            slots.extend(kw.arg for kw in call.keywords if kw.arg and isinstance(kw.value, ast.Name) and kw.value.id == name)
            if not slots:
                statuses["outside_direct_named_argument_rule"] += 1
                continue
            assessed.add(cid)
            matches = predicates(call, parents, name, wanted[sid])
            statuses["with_predicate" if matches else "no_match_in_screen"] += 1
            if matches:
                findings.append(dict(call_id=cid, slice_id=sid, variable=name, argument_slots=slots, predicates=matches))
    return dict(frame_calls=len(calls), indexed_argument_calls=len({h["call_id"] for hs in by_file.values() for h in hs}),
                assessed_calls=len(assessed), candidate_calls=len({f["call_id"] for f in findings}),
                argument_slice_statuses=dict(statuses), findings=findings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="fresh JSON path in an existing directory")
    args = parser.parse_args()
    result = run()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "findings"}))
