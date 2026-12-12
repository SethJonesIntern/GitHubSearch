"""Read saved Python slices and run the configured criteria on each slice."""

import argparse
import ast
import csv
import hashlib
import json
import re
from functools import lru_cache
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

from pipeline import paths
from pipeline.response_guardrail_slices import _safe_source


def checks_result(expr, variables):
    """Recognize direct uses of the bound result in a condition."""
    if isinstance(expr, ast.Name):
        return expr.id in variables
    if isinstance(expr, (ast.Attribute, ast.Subscript)):
        return checks_result(expr.value, variables)
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        return checks_result(expr.operand, variables)
    if isinstance(expr, ast.Compare):
        return any(checks_result(v, variables) for v in [expr.left, *expr.comparators])
    if isinstance(expr, ast.BinOp):
        return checks_result(expr.left, variables) or checks_result(expr.right, variables)
    if isinstance(expr, ast.BoolOp):
        # An independent alternative could trigger the branch on its own.
        return all(checks_result(v, variables) for v in expr.values)
    if isinstance(expr, ast.Call):
        operands = [*expr.args, *(kw.value for kw in expr.keywords)]
        if isinstance(expr.func, ast.Attribute):
            operands.append(expr.func.value)
        return any(checks_result(v, variables) for v in operands)
    return False


def value_origin(expr, bindings):
    """Return the origin and evidence path for a name, field read or literal."""
    base = expr
    while isinstance(base, ast.Attribute):
        base = base.value
    if isinstance(base, ast.Name):
        return bindings.get(base.id, ("other", ()))
    if expr is None or isinstance(expr, ast.Constant):
        return "other", ()
    return "unknown", ()


def evidence_line(line, selected):
    return f"[{line}]" if line in selected else f"[{line}, source follow-up]"


def expression_origin(expr, bindings):
    """A call that reads the response is evidence of use, even if its return value is opaque."""
    kind, path = value_origin(expr, bindings)
    if kind != "unknown":
        return kind, path
    active = {name for name, (origin, _) in bindings.items() if origin in {"model", "uses_model"}}
    if not checks_result(expr, active):
        return kind, path
    used = sorted({n.id for n in ast.walk(expr) if isinstance(n, ast.Name) and n.id in active})
    return "uses_model", tuple(step for name in used for step in bindings[name][1])


def bind_value(node, bindings, line, selected, verified=False):
    """Track simple assignments. An unsupported write invalidates a previous alias."""
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    kind, path = expression_origin(node.value, bindings)
    for target in targets:
        if isinstance(target, ast.Name):
            if line in selected or verified:
                step = f"{target.id} = {ast.unparse(node.value)} {evidence_line(line, selected)}"
                bindings[target.id] = kind, (*path, step)
            else:
                bindings[target.id] = "unknown", ()
        else:
            forget_writes(target, bindings)


def forget_writes(node, bindings):
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
            bindings[child.id] = "unknown", ()
        if isinstance(child, (ast.Attribute, ast.Subscript)) and isinstance(child.ctx, (ast.Store, ast.Del)):
            for name in ast.walk(child.value):
                if isinstance(name, ast.Name):
                    bindings[name.id] = "unknown", ()


def trace_outcome(statements, bindings, lines, selected, verified):
    bindings = bindings.copy()
    for node in statements:
        line = lines[node.lineno - 1]
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            bind_value(node, bindings, line, selected, verified)
        elif isinstance(node, (ast.Return, ast.Raise)):
            if line not in selected and not verified:
                break
            if isinstance(node, ast.Raise):
                return "raise", line, ast.unparse(node)
            kind, path = expression_origin(node.value, bindings)
            detail = " -> ".join((*path, ast.unparse(node)))
            return kind, line, detail
        elif not isinstance(node, ast.Expr):
            # A saved excerpt can contain a synthetic pass for omitted statements.
            break
    return "unknown", None, "unresolved"


def shared_assignment(node, rest, bindings, lines, selected, verified):
    """Show when both arms compute the same local and the next statement reads it."""
    if len(node.body) != 1 or len(node.orelse) != 1 or not rest:
        return None
    arms = []
    for stmt in (node.body[0], node.orelse[0]):
        line = lines[stmt.lineno - 1]
        if (not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1
                or not isinstance(stmt.targets[0], ast.Name) or (line not in selected and not verified)):
            return None
        if expression_origin(stmt.value, bindings)[0] not in {"model", "uses_model"}:
            return None
        arms.append((stmt.targets[0].id, line, ast.unparse(stmt)))
    name = arms[0][0]
    next_stmt = rest[0]
    if name != arms[1][0] or not isinstance(next_stmt, (ast.Assign, ast.AnnAssign, ast.Expr, ast.Return)):
        return None
    if not checks_result(next_stmt.value, {name}):
        return None
    reads = [lines[n.lineno - 1] for n in ast.walk(next_stmt.value)
             if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)]
    available = sorted(line for line in reads if verified or line in selected)
    if not available:
        return None
    join = f"both paths feed {name} into the next statement {evidence_line(available[0], selected)}"
    return [("assignment", line, code) for _, line, code in arms], join


def trace_decisions(statements, bindings, lines, selected, tail=(), *, verified=False):
    """Report observable paths; a branch with insufficient evidence stays unresolved."""
    bindings = bindings.copy()
    for index, node in enumerate(statements):
        line = lines[node.lineno - 1]
        if isinstance(node, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
            break
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            bind_value(node, bindings, line, selected)
            continue
        if isinstance(node, (ast.If, ast.Assert)):
            active = {name for name, (kind, _) in bindings.items() if kind == "model"}
            rest = (*statements[index + 1:], *tail)
            if line in selected and checks_result(node.test, active):
                used = sorted({n.id for n in ast.walk(node.test) if isinstance(n, ast.Name) and n.id in active})
                paths_used = [bindings[name][1] for name in used]
                join = ""
                if isinstance(node, ast.Assert):
                    label = "output_assertion"
                    yes = ("continue", line, "continue")
                    no = ("raise", line, "AssertionError (assertions enabled)")
                else:
                    yes = trace_outcome((*node.body, *rest), bindings, lines, selected, verified)
                    no = trace_outcome((*node.orelse, *rest), bindings, lines, selected, verified)
                    local_raises = {lines[n.lineno - 1] for n in (*node.body, *node.orelse)
                                    if isinstance(n, ast.Raise)}
                    if (yes[0] == "raise") != (no[0] == "raise") and (
                            yes[1] in local_raises or no[1] in local_raises):
                        label = "rejection_branch"
                    elif "other" in (yes[0], no[0]) and {yes[0], no[0]} & {"model", "uses_model"}:
                        label = "alternate_return"
                    else:
                        label = "output_check"
                        shared = shared_assignment(node, rest, bindings, lines, selected, verified)
                        if shared:
                            (yes, no), join = shared
                yield dict(mark=label, condition_line=line, condition=ast.unparse(node.test),
                           value_paths=paths_used, when_true=yes, when_false=no, join=join,
                           selected=selected)
            if isinstance(node, ast.If):
                for arm in (node.body, node.orelse):
                    yield from trace_decisions(arm, bindings, lines, selected, rest, verified=verified)
        forget_writes(node, bindings)


def describe(finding):
    yes, no = finding["when_true"], finding["when_false"]
    line = finding["condition_line"]
    location = f"line {line}"
    if finding["mark"] == "rejection_branch":
        action = yes if yes[0] == "raise" else no
        location = f"condition {line}, action {action[1]}"
    def outcome_text(outcome):
        _, number, text = outcome
        return text if number is None else f"{text} {evidence_line(number, finding['selected'])}"
    paths_used = "; ".join(" -> ".join(path) for path in finding["value_paths"])
    return (f"{finding['mark']} ({location}) | {paths_used} | {finding['condition']} | "
            f"true: {outcome_text(yes)} | false: {outcome_text(no)}"
            + (f" | {finding['join']}" if finding["join"] else ""))


def parse_slice(record):
    code = record["code"]
    try:
        return ast.parse(code)
    except SyntaxError:
        header, newline, body = code.partition("\n")
        # Some slices retain only the first line of a multiline function header.
        # Supply an empty signature on that same line so body locations stay exact.
        if not re.fullmatch(r"(?:async )?def " + re.escape(record["method"]) + r"\(", header.rstrip()):
            raise
        return ast.parse(header.rstrip() + "):" + newline + body)


def load_hits(path, repo):
    hits = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["repo"] == repo and row["is_duplicate"] == "0":
                hits[row["rel_path"], row["method"], row["variable"]].append(row)
    return hits


@lru_cache(maxsize=2)
def source_hashes(manifest):
    if not manifest.is_file():
        return {}
    with manifest.open(encoding="utf-8") as stream:
        saved = json.load(stream)["inspected_sources"]
    return {name.replace("\\", "/").rsplit("/pipeline/repos/", 1)[-1]: digest
            for name, digest in saved.items()}


def output_result(record, hit, manifest=None):
    role = hit["role"]
    if role != "binding":
        return f"Skipped output rules (role: {role or 'unknown'})."
    # The index infers binding by elimination. Check the assignment in the slice.
    lines = record["standalone_lines"]
    original = None
    if manifest is not None:
        key = f"{hit['repo']}/{hit['rel_path']}"
        digest = source_hashes(manifest).get(key)
        if digest:
            path = _safe_source(paths.REPOS_DIR, dict(repo_slug=hit["repo"], repo=hit["call_repo"],
                                                       rel_path=hit["rel_path"]))
            if path.is_file():
                original = path.read_bytes()
                if hashlib.sha256(original).hexdigest() != digest:
                    return "Unassessed: source differs from the saved snapshot."
    if original is not None:
        tree = ast.parse(original)
        lines = range(1, len(original.splitlines()) + 1)
    else:
        if len(lines) != len(record["code"].splitlines()):
            return "Unassessed: excerpt line mapping unavailable and no verified source."
        tree = parse_slice(record)
    call_line = int(hit["call_line"])
    terminal = hit["pattern"].rsplit(".", 1)[-1]
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and lines[n.lineno - 1] == call_line
             and (original is None or n.col_offset == int(hit["call_id"].rsplit("::", 1)[1]))
             and getattr(n.func, "attr", getattr(n.func, "id", None)) == terminal]
    if len(calls) != 1:
        return "Unassessed: call is missing or ambiguous in the slice."
    variable = record["variable"]
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    assignment = parents.get(calls[0])
    if isinstance(assignment, ast.Await):
        assignment = parents.get(assignment)
    if not isinstance(assignment, (ast.Assign, ast.AnnAssign)):
        return "Unassessed: no direct result assignment."
    targets = assignment.targets if isinstance(assignment, ast.Assign) else [assignment.target]
    if not any(isinstance(t, ast.Name) and t.id == variable for t in targets):
        return "Unassessed: slice variable is not the result binding."
    suite = next(s for _, s in ast.iter_fields(parents[assignment])
                 if isinstance(s, list) and assignment in s)
    bindings = {variable: ("model", (f"{variable} [model call {call_line}]",))}
    matched = list(trace_decisions(suite[suite.index(assignment) + 1:], bindings,
                                   lines, set(record["pdg_lines"]), verified=original is not None))
    return "Output decision evidence: " + ("\n".join(map(describe, matched)) or "none")


def read_slices(archive: Path, method: str | None = None,
                variable: str | None = None) -> Iterator[tuple[str, dict]]:
    """Yield the stored code bodies, one per deduplicated slice in a source file."""
    with archive.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                program = json.loads(line)
                source = program.get("source_path") or program["original_file"]
                for record in program["deduplicated_subprograms"]:
                    if method is not None and record["method"] != method:
                        continue
                    if variable is not None and record["variable"] != variable:
                        continue
                    yield source, record
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise ValueError(f"{archive}, line {line_number}: {exc}") from exc


def linked_hits(index, repo, source, record):
    rel_path = source.replace("\\", "/").rsplit(f"/{repo}/", 1)[-1]
    criterion = record["criterion_lines"]
    return [h for h in index.get((rel_path, record["method"], record["variable"]), [])
            if int(h["call_line"]) in record["pdg_lines"]
            and int(h["n_pdg"]) == len(record["pdg_lines"])
            and int(h["n_criterion"]) == len(criterion)
            and h["criterion_first"] == (str(min(criterion)) if criterion else "")
            and h["criterion_last"] == (str(max(criterion)) if criterion else "")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="path to a saved programs.jsonl file")
    parser.add_argument("--method", help="show only slices for this method")
    parser.add_argument("--variable", help="show only slices for this variable")
    parser.add_argument("--hits", type=Path, default=paths.ARTIFACTS_DIR / "slice_call_hits.csv",
                        help="saved call-to-slice index")
    args = parser.parse_args()

    count = 0
    try:
        repo = args.archive.resolve().parent.name
        index = load_hits(args.hits, repo)
        manifest = args.hits.parent / "response_guardrail_slices/2026-11-04-v1/manifest.json"
        for source, record in read_slices(args.archive, args.method, args.variable):
            print(f"{source} | {record['method']} | {record['variable']}")
            print("PDG lines:", ", ".join(map(str, record["pdg_lines"])))
            print(record["code"].rstrip())
            hits = linked_hits(index, repo, source, record)
            if not hits:
                print("Skipped output rules: no linked call.")
            counts = Counter(h["call_id"] for h in hits)
            for hit in hits:
                if counts[hit["call_id"]] > 1:
                    result = "Unassessed: ambiguous slice identity."
                else:
                    try:
                        result = output_result(record, hit, manifest)
                    except SyntaxError:
                        result = "Unassessed: saved Python excerpt does not parse."
                print(f"Slice {hit['slice_id']} | {hit['call_id']} | {result}")
            print()
            count += 1
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Slices read: {count}. Decision forms inspected: assert, if.")


if __name__ == "__main__":
    main()
