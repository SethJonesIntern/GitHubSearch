"""Classify unresolved nested output consumers and trace known value-preserving wrappers."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from pipeline import paths
from pipeline.input_slice_conditions import FRAME, MANIFEST, ROOT
from pipeline.response_guardrail_slices import _rows, _safe_source
from pipeline.recover_slice_coverage import output_binding
from pipeline.returned_output_callers import PREVIOUS, binding_names, owner
from pipeline.slice_guardrail_detector import source_hashes, describe, trace_decisions


def expression_path(call, parents):
    path = []
    node = call
    while node in parents:
        parent = parents[node]
        field = next(k for k, v in ast.iter_fields(parent) if v is node or isinstance(v, list) and node in v)
        step = dict(kind=type(parent).__name__, field=field, line=getattr(parent, "lineno", None))
        if isinstance(parent, ast.Call):
            step["callee"] = ast.unparse(parent.func)[:200]
        path.append(step)
        if isinstance(parent, ast.stmt):
            break
        node = parent
    return path


def inventory():
    old = json.loads(PREVIOUS.read_text(encoding="utf8"))["records"]
    groups = defaultdict(list)
    for row in _rows(FRAME, ["call_id"]):
        prev = old.get(row["call_id"], {}).get("output", {})
        if prev.get("status") == "unresolved" and prev.get("source_form") == "nested_expression":
            groups[row["repo"], row["rel_path"]].append(row)
    hashes = source_hashes(MANIFEST)
    for (repo, rel), rows in groups.items():
        slug = repo.replace("/", "_")
        filename = _safe_source(paths.REPOS_DIR, dict(repo_slug=slug, repo=repo, rel_path=rel))
        data = filename.read_bytes()
        if hashlib.sha256(data).hexdigest() != hashes.get(f"{slug}/{rel}"):
            raise ValueError(f"Source mismatch: {filename}")
        tree = ast.parse(data)
        parents = {n: p for p in ast.walk(tree) for n in ast.iter_child_nodes(p)}
        locations = defaultdict(list)
        for n in parents:
            if isinstance(n, ast.Call):
                locations[n.lineno, n.col_offset, getattr(n.func, "attr", getattr(n.func, "id", ""))].append(n)
        for row in rows:
            call, = locations[int(row["call_line"]), int(row["call_col"]), row["pattern"].rsplit(".", 1)[-1]]
            yield row, call, tree, parents, range(1, len(data.splitlines()) + 1)

def imported_callable(expr, tree, bindings, before):
    """Only unconditional module imports with a unique, unmodified binding."""
    if isinstance(expr, ast.Name):
        name = expr.id
    elif isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
        name = expr.value.id
    else:
        return None
    if len(bindings[name]) != 1 or bindings["*"]:
        return None
    alias = bindings[name][0]
    for stmt in tree.body:
        if stmt.lineno >= before:
            break
        if isinstance(stmt, ast.ImportFrom) and alias in stmt.names and not stmt.level and isinstance(expr, ast.Name):
            return f"{stmt.module}.{alias.name}"
        if isinstance(stmt, ast.Import) and alias in stmt.names and isinstance(expr, ast.Attribute):
            return f"{alias.name}.{expr.attr}"
    return None


def value_argument(call, position, keyword):
    if any(isinstance(arg, ast.Starred) for arg in call.args) or any(kw.arg is None for kw in call.keywords):
        return None
    if len(call.args) > position:
        return call.args[position]
    return next((kw.value for kw in call.keywords if kw.arg == keyword), None)


def wrapped_binding(call, parents, tree, bindings):
    node = call
    wrappers = []
    while node in parents:
        parent = parents[node]
        if isinstance(parent, ast.Await):
            node = parent
            continue
        wrapper = parents.get(parent) if isinstance(parent, ast.keyword) else parent
        if not isinstance(wrapper, ast.Call):
            break
        ident = imported_callable(wrapper.func, tree, bindings, call.lineno)
        if ident == "typing.cast" and value_argument(wrapper, 1, "val") is node:
            node = wrapper
        elif ident == "asyncio.run" and value_argument(wrapper, 0, "main") is node:
            node = wrapper
        elif (ident == "asyncio.wait_for" and value_argument(wrapper, 0, "fut") is node
              and isinstance(parents[wrapper], ast.Await)):
            node = parents[wrapper]
        else:
            break
        wrappers.append(ident)
    return wrappers, output_binding(node, parents) if wrappers else None


def consumer_group(path):
    for step in path:
        kind = step["kind"]
        if kind in {"Await", "keyword", "Attribute", "Subscript", "Starred"}:
            continue
        if kind == "Call":
            return "call_wrapper"
        if kind in {"AsyncFor", "For", "comprehension"}:
            return "iteration"
        if kind == "withitem":
            return "context_manager"
        if kind in {"List", "Dict", "Tuple", "Set", "FormattedValue", "JoinedStr"}:
            return "container_or_formatting"
        if kind in {"Yield", "YieldFrom"}:
            return "yield"
        return kind
    return "other"


def run():
    records, targets, slices = {}, defaultdict(list), {}
    last_parents = None
    for row, call, tree, parents, numbering in inventory():
        if parents is not last_parents:
            bindings = defaultdict(list)
            for node in parents:
                for name in binding_names(node):
                    bindings[name].append(node)
            last_parents = parents
        path = expression_path(call, parents)
        record = records[row["call_id"]] = dict(group=consumer_group(path), path=path, status="unresolved")
        wrappers, bound = wrapped_binding(call, parents, tree, bindings)
        if wrappers:
            record["wrappers"] = wrappers
        fn = owner(call, parents)
        if not bound or not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        route, name, body = bound
        record.update(status="no_matching_result_slice", variable=name, route=route, slices=[])
        statement = call
        while not isinstance(statement, ast.stmt):
            statement = parents[statement]
        # Anchor at the verified binding, which may be several lines above the producer.
        binding_line = statement.target.lineno if isinstance(statement, (ast.For, ast.AsyncFor, ast.AnnAssign)) else statement.targets[0].lineno
        record["binding_line"] = binding_line
        key = row["repo"].replace("/", "_"), row["rel_path"], fn.name, name
        targets[key].append((call.lineno, record, body, numbering))
    pairs = {}
    for row in _rows(ROOT / "slice_index.csv", ["slice_id"]):
        key = row["repo"], row["rel_path"], row["method"], row["variable"]
        if key in targets and row["code_kind"] == "production":
            pairs[row["slice_id"]] = targets[key]
            slices[row["slice_id"]] = set()
    for row in _rows(ROOT / "slice_pdg_lines.csv.gz", ["slice_id", "line"]):
        if row["slice_id"] in slices:
            slices[row["slice_id"]].add(int(row["line"]))
    for sid, rows in pairs.items():
        for line, record, body, numbering in rows:
            inner_hit = line in slices[sid]
            binding_hit = record["binding_line"] in slices[sid]
            if not (inner_hit or binding_hit):
                continue
            name = record["variable"]
            seed = {name: ("model", (f"{name} [wrapped call {line}]",))}
            flow = trace_decisions(body, seed, numbering, slices[sid], verified=True)
            record["slices"].append(dict(slice_id=sid, inner_call_selected=inner_hit, binding_selected=binding_hit,
                                         findings=[dict(mark=f["mark"], detail=describe(f)) for f in flow]))
            record["status"] = "assessed"
    summary = dict(frame=len(records), by_consumer=dict(Counter(r["group"] for r in records.values())),
                   statuses=dict(Counter(r["status"] for r in records.values())),
                   action_candidates=sum(any(f["mark"] in {"output_assertion", "rejection_branch", "alternate_return"}
                                             for s in r.get("slices", []) for f in s["findings"])
                                         for r in records.values()))
    return dict(summary=summary, records=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    path = parser.parse_args().output
    result = run()
    with path.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["summary"]))
