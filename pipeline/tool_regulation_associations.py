"""Bounded, source-only review annotations; never exclusions or prevalence counts."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
DEFINITIONS = FUNCTIONS + (ast.ClassDef,)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _validate(repo, rel_path, line, col):
    if not isinstance(repo, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError("invalid repo")
    if any(part in {".", ".."} for part in repo.split("/")):
        raise ValueError("invalid repo")
    if (not isinstance(rel_path, str) or not rel_path
            or any(c in rel_path for c in "\\:")
            or any(ord(c) < 32 or ord(c) == 127 for c in rel_path)
            or any(p in {"", ".", ".."} for p in rel_path.split("/"))):
        raise ValueError("unsafe rel_path")
    if type(line) is not int or line < 1 or type(col) is not int or col < 0:
        raise ValueError("invalid call coordinates")


def _record(repo, rel_path, line, col, saved, digest):
    return dict(repo=repo, rel_path=rel_path, call_line=line, call_col=col,
                source_sha256=digest, source_match="exact", expression=None,
                saved_enclosing_qname=saved, owner=None, owner_context="unresolved",
                owner_comparison="unavailable", invocation_role="unknown",
                reasons=[], evidence=[])


def _index(tree):
    parents, contexts, names, owners = {}, {}, {}, {}

    def visit(node, context="module", owner=None, prefix=()):
        contexts[node], owners[node] = context, owner
        if isinstance(node, DEFINITIONS):
            names[node] = ".".join((*prefix, node.name))
        for field, value in ast.iter_fields(node):
            children = value if isinstance(value, list) else [value]
            for child in children:
                if not isinstance(child, ast.AST):
                    continue
                parents[child] = node
                ctx, own, path = context, owner, prefix
                if isinstance(node, DEFINITIONS):
                    path = (*prefix, node.name)
                    ctx, own = "definition_time", None
                    if field == "body":
                        ctx, own = ("body", node) if isinstance(node, FUNCTIONS) else ("class_body", None)
                elif isinstance(node, ast.Lambda):
                    ctx, own = ("lambda" if field == "body" else "definition_time"), None
                visit(child, ctx, own, path)
    visit(tree)
    return parents, contexts, names, owners


def _bindings(tree):
    result = Counter()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            result[n.id] += 1
        elif isinstance(n, DEFINITIONS):
            result[n.name] += 1
        elif isinstance(n, ast.arg):
            result[n.arg] += 1
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for alias in n.names:
                result[alias.asname or alias.name.split(".")[0]] += 1
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            result.update(n.names)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            result[n.name] += 1
        elif isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name:
            result[n.name] += 1
        elif isinstance(n, ast.MatchMapping) and n.rest:
            result[n.rest] += 1
    return result


def _assignment(node):
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id, node.value
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
        return node.target.id, node.value
    return None, None


def _evidence(kind, node):
    return dict(kind=kind, line=node.lineno, expression=ast.unparse(node))


def _safe_uses(tree, parents, name, *, registry):
    """Permit only bounded reads; reject writes, aliases and escapes conservatively."""
    for n in ast.walk(tree):
        if not isinstance(n, ast.Name) or n.id != name or not isinstance(n.ctx, ast.Load):
            continue
        p = parents.get(n)
        if registry:
            if isinstance(p, ast.comprehension) and p.iter is n:
                continue
            if (isinstance(p, ast.Call) and len(p.args) == 1 and p.args[0] is n
                    and not p.keywords and isinstance(p.func, ast.Attribute)
                    and p.func.attr == "bind_tools"):
                continue
        elif (isinstance(p, ast.Compare) and len(p.ops) == 1
              and isinstance(p.ops[0], (ast.In, ast.NotIn))
              and len(p.comparators) == 1 and p.comparators[0] is n):
            continue
        elif (isinstance(p, ast.Call) and len(p.args) == 1 and p.args[0] is n
              and not p.keywords and isinstance(p.func, ast.Attribute)
              and p.func.attr == "join" and isinstance(p.func.value, ast.Constant)
              and isinstance(p.func.value.value, str)):
            # A literal separator reads the string keys without exposing the map.
            continue
        elif isinstance(p, ast.Subscript) and p.value is n:
            top = p
            while isinstance(parents.get(top), (ast.Attribute, ast.Subscript)):
                top = parents[top]
            if isinstance(getattr(top, "ctx", None), (ast.Store, ast.Del)):
                return False
            # A method call on the map itself is never a supported use.
            if isinstance(parents.get(p), ast.Attribute):
                attr = parents[p]
                if attr.attr not in {"invoke", "ainvoke"}:
                    return False
            continue
        return False
    return True


def _tool_evidence(tree, call, owner, parents):
    if not isinstance(call.func, ast.Attribute) or call.func.attr not in {"invoke", "ainvoke"}:
        return []
    bindings = _bindings(tree)
    imports = {}
    for n in tree.body:
        if isinstance(n, ast.ImportFrom) and n.level == 0 and n.module == "langchain_core.tools":
            for a in n.names:
                alias = a.asname or a.name
                if a.name == "tool" and bindings[alias] == 1:
                    imports[alias] = n
    tools = {}
    for n in tree.body:
        if not isinstance(n, FUNCTIONS) or bindings[n.name] != 1:
            continue
        for decorator in n.decorator_list:
            base = decorator
            if isinstance(decorator, ast.Call):
                if (len(decorator.args) != 1 or decorator.keywords
                        or not isinstance(decorator.args[0], ast.Constant)
                        or not isinstance(decorator.args[0].value, str)):
                    continue
                base = decorator.func
            if isinstance(base, ast.Name) and base.id in imports and len(n.decorator_list) == 1:
                tools[n.name] = [_evidence("verified_import", imports[base.id]),
                                 _evidence("decorated_definition", n)]
    receiver = call.func.value
    if isinstance(receiver, ast.Name):
        return tools.get(receiver.id, [])
    if not (isinstance(receiver, ast.Subscript) and isinstance(receiver.value, ast.Name) and owner):
        return []
    map_name = receiver.value.id
    if bindings[map_name] != 1:
        return []
    for statement in owner.body:
        name, comp = _assignment(statement)
        if name != map_name or (statement.end_lineno, statement.end_col_offset) >= (call.lineno, call.col_offset):
            continue
        if not isinstance(comp, ast.DictComp) or len(comp.generators) != 1:
            continue
        gen = comp.generators[0]
        if (gen.ifs or gen.is_async or not isinstance(gen.target, ast.Name)
                or not isinstance(gen.iter, ast.Name) or not isinstance(comp.value, ast.Name)
                or comp.value.id != gen.target.id or not isinstance(comp.key, ast.Attribute)
                or comp.key.attr != "name" or not isinstance(comp.key.value, ast.Name)
                or comp.key.value.id != gen.target.id):
            continue
        registry = gen.iter.id
        if bindings[registry] != 1 or not _safe_uses(tree, parents, registry, registry=True):
            continue
        for assignment in tree.body:
            reg_name, items = _assignment(assignment)
            if (reg_name != registry or assignment.lineno >= statement.lineno
                    or not isinstance(items, (ast.List, ast.Tuple)) or not items.elts
                    or any(not isinstance(x, ast.Name) or x.id not in tools for x in items.elts)):
                continue
            # Include later statements: loops can carry a mutation into dispatch.
            if _safe_uses(owner, parents, map_name, registry=False):
                evidence = []
                for item in items.elts:
                    for entry in tools[item.id]:
                        if entry not in evidence:
                            evidence.append(entry)
                return evidence + [_evidence("registry_assignment", assignment),
                                   _evidence("map_assignment", statement)]
    return []


def analyze_call(source: bytes, *, repo: str, rel_path: str, call_line: int,
                 call_col: int, saved_enclosing_qname: str = "") -> dict:
    """Inspect a single exact AST call coordinate without executing source."""
    _validate(repo, rel_path, call_line, call_col)
    result = _record(repo, rel_path, call_line, call_col, saved_enclosing_qname, _sha(source))
    try:
        tree = ast.parse(source)
    except (SyntaxError, UnicodeError, ValueError) as exc:
        result.update(source_match="parse_error", reasons=[f"source parse error: {exc}"])
        return result
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and (n.lineno, n.col_offset) == (call_line, call_col)]
    if len(calls) > 1:
        result.update(source_match="call_not_found", reasons=["ambiguous_call_coordinate"])
        return result
    if not calls:
        result.update(source_match="call_not_found", reasons=["no call at exact coordinate"])
        return result
    call = calls[0]
    parents, contexts, names, owners = _index(tree)
    owner = owners[call]
    result.update(expression=ast.unparse(call), owner_context=contexts[call])
    if owner:
        qname = names[owner]
        result["owner"] = dict(qname=qname, line=owner.lineno, end_line=owner.end_lineno)
        if saved_enclosing_qname:
            matches = saved_enclosing_qname == qname or saved_enclosing_qname.endswith("." + qname)
            result["owner_comparison"] = "match" if matches else "mismatch"
    result["evidence"] = _tool_evidence(tree, call, owner, parents)
    if result["evidence"]:
        result["invocation_role"] = "registered_tool_execution"
    else:
        result["reasons"] = ["receiver lacks bounded, unambiguous registered-tool evidence"]
    return result


def _load_frame(data):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    required = {"call_id", "repo", "rel_path", "code_kind", "call_line", "enclosing_qname"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError("frame CSV missing required columns")
    rows, seen = [], set()
    for row in reader:
        if None in row or any(row.get(k) is None for k in required):
            raise ValueError("malformed frame CSV row")
        try:
            prefix, line_text, col_text = row["call_id"].rsplit("::", 2)
            line, col = int(line_text), int(col_text)
            if line != int(row["call_line"]) or (row.get("call_col", "") != "" and col != int(row["call_col"])):
                raise ValueError("coordinate mismatch")
            _validate(row["repo"], row["rel_path"], line, col)
            expected = f'{row["repo"].replace("/", "_")}/{row["rel_path"]}::{line}::{col}'
            if row["call_id"] != expected or prefix != expected.rsplit("::", 2)[0]:
                raise ValueError("call_id mismatch")
            if row["call_id"] in seen or row["code_kind"] not in {"production", "test", "test_support"}:
                raise ValueError("duplicate call_id or invalid code_kind")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"invalid frame row {reader.line_num}: {exc}") from exc
        seen.add(row["call_id"])
        row["_line"], row["_col"] = line, col
        rows.append(row)
    return rows


def _source_path(root, repo, rel_path):
    selected = root / repo.replace("/", "_")
    resolved_repo = selected.resolve()
    path = selected.joinpath(*rel_path.split("/"))
    if not resolved_repo.is_relative_to(root) or not path.resolve().is_relative_to(resolved_repo):
        raise ValueError(f"unsafe source path escapes selected repo: {repo}/{rel_path}")
    return path


def run_audit(frame_csv: Path, repos_dir: Path, output: Path, *, limit_repos: int | None = None) -> dict:
    """Validate the full frame and write three JSON files to a fresh directory."""
    frame_csv, repos_dir, output = Path(frame_csv), Path(repos_dir), Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("output already exists; require a fresh directory")
    if limit_repos is not None and (type(limit_repos) is not int or limit_repos < 1):
        raise ValueError("limit_repos must be a positive integer")
    if not repos_dir.is_dir():
        raise ValueError("repos root must be an existing directory")
    root = repos_dir.resolve()
    frame = frame_csv.read_bytes()
    rows = _load_frame(frame)
    for row in rows:
        _source_path(root, row["repo"], row["rel_path"])
    repos = sorted({r["repo"] for r in rows})
    selected = repos if limit_repos is None else repos[:limit_repos]
    results, sources = [], {}
    for row in rows:
        if row["repo"] not in selected:
            continue
        key = row["repo"], row["rel_path"]
        path = _source_path(root, *key)
        if key not in sources:
            try:
                sources[key] = (path.resolve(), path.read_bytes(), None)
            except OSError as exc:
                sources[key] = (path, None, str(exc))
        _, data, error = sources[key]
        args = dict(repo=key[0], rel_path=key[1], call_line=row["_line"],
                    call_col=row["_col"], saved_enclosing_qname=row["enclosing_qname"])
        if data is None:
            result = _record(*key, row["_line"], row["_col"], row["enclosing_qname"], None)
            result.update(source_match="source_unresolved", reasons=[f"source IO error: {error}"])
        else:
            result = analyze_call(data, **args)
        result.update(call_id=row["call_id"], code_kind=row["code_kind"])
        results.append(result)
    summary = dict(total_calls=len(results), roles=dict(Counter(r["invocation_role"] for r in results)),
                   owner_mismatches=sum(r["owner_comparison"] == "mismatch" for r in results),
                   source_matches=dict(Counter(r["source_match"] for r in results)),
                   selection=dict(limit_repos=limit_repos, selected_repos=selected,
                                  subset=set(selected) != set(repos), full_calls=len(rows)))
    payloads = {"associations.json": results, "summary.json": summary}
    encoded = {name: (json.dumps(value, ensure_ascii=True, indent=2) + "\n").encode("utf-8")
               for name, value in payloads.items()}
    manifest = dict(schema_version=1, frame_sha256=_sha(frame),
                    source_files=[dict(repo=k[0], rel_path=k[1], sha256=_sha(v[1]))
                                  for k, v in sorted(sources.items()) if v[1] is not None],
                    output_sha256={k: _sha(v) for k, v in encoded.items()},
                    limitations=["Bounded static review annotations; unsupported evidence remains unknown.",
                                 "No exclusions, count changes, execution or semantic suitability claims."])
    try:
        if frame_csv.read_bytes() != frame:
            raise ValueError("frame input changed")
        for key, (path, data, _) in sources.items():
            if data is not None and (_source_path(root, *key).resolve() != path.resolve() or path.read_bytes() != data):
                raise ValueError(f"source input changed: {path}")
    except (OSError, ValueError) as exc:
        raise ValueError(f"input changed or disappeared: {exc}") from exc
    encoded["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    output.mkdir(parents=True, exist_ok=False)
    for name, data in encoded.items():
        with (output / name).open("xb") as handle:
            handle.write(data)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frame-csv", "repos-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    def positive(value):
        try:
            number = int(value)
            if number > 0:
                return number
        except ValueError:
            pass
        raise argparse.ArgumentTypeError("must be a positive integer")
    parser.add_argument("--limit-repos", type=positive)
    args = parser.parse_args(argv)
    try:
        summary = run_audit(args.frame_csv, args.repos_dir, args.output, limit_repos=args.limit_repos)
    except (OSError, ValueError, UnicodeError, csv.Error) as exc:
        print(f"audit failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
