"""Count local function use in the preparation of explicit framework-call inputs."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from pipeline import paths
from pipeline.input_detector_labels import PAYLOAD, POSITIONAL
from pipeline.input_slice_conditions import FRAME, MANIFEST, writes
from pipeline.input_slice_decisions import predecessors
from pipeline.response_guardrail_slices import _rows, _safe_source
from pipeline.slice_guardrail_detector import source_hashes


def inputs(call, terminal):
    for kw in call.keywords:
        if kw.arg in PAYLOAD:
            yield kw.arg, kw.value
    if call.args and terminal in POSITIONAL and not isinstance(call.args[0], ast.Starred):
        yield "positional_0", call.args[0]


def parts(expr):
    if isinstance(expr, ast.Dict):
        # Once a payload key is visible, exclude sibling configuration/metadata fields.
        payload = [v for k, v in zip(expr.keys, expr.values) if isinstance(k, ast.Constant) and k.value in PAYLOAD]
        return payload or expr.values
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        return expr.elts
    if isinstance(expr, ast.JoinedStr):
        return [v.value for v in expr.values if isinstance(v, ast.FormattedValue)]
    if isinstance(expr, ast.Await):
        return [expr.value]
    if isinstance(expr, ast.IfExp):
        return [expr.body, expr.orelse]
    if isinstance(expr, ast.BinOp):
        return [expr.left, expr.right]
    return []


def same_value(a, b):
    return ast.dump(a) == ast.dump(b)


def given(expr, value):
    return same_value(expr, value) or any(given(part, value) for part in parts(expr))


def inspect_slot(expr, point, parents):
    events = set()

    def mark(kind, call):
        events.add((kind, call.lineno, call.col_offset, ast.unparse(call.func)))

    def follow(value, use, depth):
        if isinstance(value, ast.Call):
            mark("result_feeds_input", value)
            return
        if isinstance(value, (ast.Attribute, ast.Subscript)):
            if isinstance(value.value, ast.Call):
                mark("result_feeds_input", value.value)
        if not isinstance(value, (ast.Name, ast.Attribute, ast.Subscript)):
            for part in parts(value):
                follow(part, use, depth)
            return
        if isinstance(value, ast.Name) and value.id in {"self", "cls"}:
            return
        base = value
        while isinstance(base, (ast.Attribute, ast.Subscript)):
            base = base.value
        if not isinstance(base, ast.Name):
            return
        for prev, relation in predecessors(use, parents):
            if relation == "preceding" and writes(prev, base.id):
                if depth < 4 and isinstance(prev, (ast.Assign, ast.AnnAssign)) and prev.value is not None:
                    targets = prev.targets if isinstance(prev, ast.Assign) else [prev.target]
                    if any(isinstance(t, ast.Name) and isinstance(value, ast.Name) and t.id == value.id for t in targets):
                        follow(prev.value, prev, depth + 1)
                break
            if isinstance(prev, (ast.If, ast.Assert)):
                tested = prev.test
            elif isinstance(prev, (ast.Expr, ast.Assign, ast.AnnAssign)):
                tested = prev.value
            else:
                continue
            if tested is None:
                continue
            stack = [tested]
            while stack:
                n = stack.pop()
                if isinstance(n, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                    continue
                if isinstance(n, ast.Call):
                    items = [*n.args, *(kw.value for kw in n.keywords)]
                    if isinstance(n.func, ast.Attribute):
                        items.append(n.func.value)
                    if any(given(item, value) for item in items):
                        mark("earlier_use", n)
                stack.extend(ast.iter_child_nodes(n))

    follow(expr, point, 0)
    return [dict(kind=k, line=line, column=col, function=fn) for k, line, col, fn in sorted(events)]


def run():
    groups = defaultdict(list)
    for r in _rows(FRAME, ["call_id"]):
        groups[r["repo"], r["rel_path"]].append(r)
    hashes = source_hashes(MANIFEST)
    records = []
    site_counts, slot_counts = Counter(), Counter()
    for (repo, rel), rows in groups.items():
        slug = repo.replace("/", "_")
        path = _safe_source(paths.REPOS_DIR, dict(repo_slug=slug, repo=repo, rel_path=rel))
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != hashes.get(f"{slug}/{rel}"):
            raise ValueError(f"Snapshot mismatch: {path}")
        tree = ast.parse(raw)
        parents = {n: p for p in ast.walk(tree) for n in ast.iter_child_nodes(p)}
        locations = defaultdict(list)
        for n in parents:
            if isinstance(n, ast.Call):
                locations[n.lineno, n.col_offset, getattr(n.func, "attr", getattr(n.func, "id", ""))].append(n)
        for row in rows:
            terminal = row["pattern"].rsplit(".", 1)[-1]
            call, = locations[int(row["call_line"]), int(row["call_col"]), terminal]
            slots = []
            site_kinds = set()
            for label, expr in inputs(call, terminal):
                events = inspect_slot(expr, call, parents)
                kinds = {e["kind"] for e in events}
                slot_counts.update(kinds)
                slot_counts["both"] += len(kinds) == 2
                slot_counts["any"] += bool(kinds)
                slot_counts["total"] += 1
                site_kinds.update(kinds)
                slots.append(dict(slot=label, evidence=events))
            site_counts.update(site_kinds)
            site_counts["both"] += len(site_kinds) == 2
            site_counts["any"] += bool(site_kinds)
            site_counts["with_input_slot"] += bool(slots)
            records.append(dict(call_id=row["call_id"], slots=slots))
    return dict(frame=len(records), sites=dict(site_counts), slots=dict(slot_counts), calls=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    target = parser.parse_args().output
    result = run()
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result["frame"], result["sites"], result["slots"])
