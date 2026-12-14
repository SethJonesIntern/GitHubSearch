"""Read saved argument/receiver slices and inspect local pre-call decisions in source."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from pipeline import paths
from pipeline.input_argument_inventory import arguments
from pipeline.input_slice_conditions import FRAME, MANIFEST, ROOT, reads, writes
from pipeline.response_guardrail_slices import _rows, _safe_source
from pipeline.slice_guardrail_detector import source_hashes


def predecessors(point, parents):
    """Yield earlier statements in this suite and enclosing if paths, nearest first."""
    node = point
    while node in parents:
        parent = parents[node]
        if isinstance(parent, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            break
        if isinstance(node, ast.stmt):
            suite = next((s for _, s in ast.iter_fields(parent) if isinstance(s, list) and node in s), [])
            if not suite:
                break
            for stmt in reversed(suite[:suite.index(node)]):
                yield stmt, "preceding"
            if not isinstance(parent, ast.If):
                break
            yield parent, "true_arm" if node in parent.body else "false_arm"
        node = parent


def classify(stmt, relation, name):
    if isinstance(stmt, ast.Assert):
        return "assertion", [stmt]
    if relation != "preceding":
        return "conditionally_reached", []
    exits = []
    for arm in (stmt.body, stmt.orelse):
        for action in arm:
            if isinstance(action, (ast.Raise, ast.Return)):
                exits.append(action)
                break
            if not isinstance(action, (ast.Expr, ast.Assign, ast.AnnAssign)):
                break
    if len(exits) == 1:
        return "early_exit", exits
    if not stmt.orelse and len(stmt.body) == 1:
        action = stmt.body[0]
        if (isinstance(action, ast.Assign) and len(action.targets) == 1
                and isinstance(action.targets[0], ast.Name) and action.targets[0].id == name
                and not (isinstance(action.value, ast.Name) and action.value.id == name)):
            return "conditional_reassignment", [action]
    return "predicate_only", []


def trace(point, name, sid, parents, siblings, lines, path=()):
    """At a simple assignment, join an RHS variable slice at the actual source read."""
    selected = lines[sid]
    evidence = []
    for stmt, relation in predecessors(point, parents):
        if (isinstance(stmt, (ast.If, ast.Assert)) and stmt.lineno in selected
                and reads(stmt.test, name)):
            kind, actions = classify(stmt, relation, name)
            evidence.append(dict(kind=kind, variable=name, slice_id=sid, line=stmt.lineno,
                                 predicate=ast.unparse(stmt.test), relation=relation, path=path,
                                 actions=[dict(line=a.lineno, code=ast.unparse(a),
                                               on_slice=a.lineno in selected) for a in actions]))
        if relation != "preceding" or not writes(stmt, name):
            continue
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == name
                and stmt.lineno in selected and len(path) < 4):
            names = sorted({n.id for n in ast.walk(stmt.value) if isinstance(n, ast.Name)})
            for upstream in names:
                if not reads(stmt.value, upstream):
                    continue
                uses = {n.lineno for n in ast.walk(stmt.value) if isinstance(n, ast.Name) and n.id == upstream}
                for other in siblings.get(upstream, []):
                    if not uses.intersection(lines[other]):
                        continue
                    step = dict(variable=name, slice_id=sid, assignment=stmt.lineno,
                                upstream=upstream, upstream_slice=other)
                    chain = (*path, step)
                    evidence.append(dict(kind="assignment_link", path=chain))
                    evidence.extend(trace(stmt, upstream, other, parents, siblings, lines, chain))
        break
    return evidence


def run():
    frame = {r["call_id"]: r for r in _rows(FRAME, ["call_id"])}
    files = defaultdict(list)
    methods = set()
    for hit in _rows(ROOT / "slice_call_hits.csv", ["call_id", "role"]):
        if hit["call_id"] in frame and hit["role"] in {"argument", "receiver"}:
            files[hit["repo"], hit["rel_path"]].append(hit)
            methods.add((hit["repo"], hit["rel_path"], hit["method"]))
    siblings = defaultdict(lambda: defaultdict(list))
    lines = {}
    for item in _rows(ROOT / "slice_index.csv", ["method", "variable"]):
        key = item["repo"], item["rel_path"], item["method"]
        if key in methods:
            siblings[key][item["variable"]].append(item["slice_id"])
            lines[item["slice_id"]] = set()
    for row in _rows(ROOT / "slice_pdg_lines.csv.gz", ["slice_id", "line"]):
        if row["slice_id"] in lines:
            lines[row["slice_id"]].add(int(row["line"]))
    hashes = source_hashes(MANIFEST)
    results = defaultdict(list)
    assessed = set()
    zero_assessed = set()
    for (slug, rel), hits in files.items():
        repo = hits[0]["call_repo"]
        file = _safe_source(paths.REPOS_DIR, dict(repo_slug=slug, repo=repo, rel_path=rel))
        source = file.read_bytes() if file.is_file() else None
        if source is None or hashlib.sha256(source).hexdigest() != hashes.get(f"{slug}/{rel}"):
            continue
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            continue
        parents = {n: p for p in ast.walk(tree) for n in ast.iter_child_nodes(p)}
        locations = defaultdict(list)
        for n in parents:
            if isinstance(n, ast.Call):
                locations[n.lineno, n.col_offset, getattr(n.func, "attr", getattr(n.func, "id", ""))].append(n)
        for h in hits:
            cid, sid, name = h["call_id"], h["slice_id"], h["variable"]
            row = frame[cid]
            matches = locations[int(row["call_line"]), int(row["call_col"]), row["pattern"].rsplit(".", 1)[-1]]
            if len(matches) != 1 or matches[0].lineno not in lines.get(sid, ()):
                continue
            call = matches[0]
            if h["role"] == "receiver":
                if not isinstance(call.func, ast.Attribute) or not isinstance(call.func.value, ast.Name) or call.func.value.id != name:
                    continue
            elif not any(reads(expr, name) for _, expr in arguments(call)):
                continue
            assessed.add(cid)
            if not arguments(call):
                zero_assessed.add(cid)
            events = trace(call, name, sid, parents, siblings[slug, rel, h["method"]], lines)
            if events:
                results[cid].append(dict(role=h["role"], variable=name, slice_id=sid, evidence=events))
    kinds = Counter()
    actionable = set()
    for cid, roots in results.items():
        observed = {e["kind"] for root in roots for e in root["evidence"]}
        kinds.update(sorted(observed))
        if observed & {"early_exit", "assertion", "conditional_reassignment"}:
            actionable.add(cid)
    return dict(summary=dict(frame=len(frame), assessed=len(assessed), zero_argument_assessed=len(zero_assessed),
                             calls_by_kind=dict(kinds), calls_with_action=len(actionable)),
                assessed_call_ids=sorted(assessed), findings=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = run()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["summary"]))
