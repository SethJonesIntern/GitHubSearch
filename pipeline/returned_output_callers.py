"""One-hop source and slice follow-up for unresolved directly returned framework calls."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from pipeline import paths
from pipeline.input_slice_conditions import FRAME, MANIFEST, ROOT
from pipeline.recover_slice_coverage import output_binding
from pipeline.response_guardrail_slices import _rows, _safe_source
from pipeline.slice_guardrail_detector import describe, source_hashes, trace_decisions

PREVIOUS = FRAME.parent.parent / "2026-12-14-slice-coverage-recovery-v1.json"
DEFS = (ast.FunctionDef, ast.AsyncFunctionDef)
SCOPES = (*DEFS, ast.ClassDef, ast.Lambda, ast.GeneratorExp, ast.ListComp, ast.DictComp, ast.SetComp)


def owner(node, parents):
    while node in parents:
        child, node = node, parents[node]
        if isinstance(node, SCOPES):
            if not isinstance(node, (*DEFS, ast.ClassDef)) or child not in node.body:
                return None
            return node
    return node


def binding_names(node):
    if isinstance(node, (*DEFS, ast.ClassDef, ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
        return [node.name]
    if isinstance(node, ast.MatchMapping):
        return [node.rest]
    if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
        return [node.id]
    if isinstance(node, ast.arg):
        return [node.arg]
    if isinstance(node, ast.alias):
        return [node.asname or node.name.split(".")[0]]
    return []


def analyze_file(source, group):
    tree = ast.parse(source)
    parents = {n: p for p in ast.walk(tree) for n in ast.iter_child_nodes(p)}
    names = defaultdict(list)
    calls = []
    for n in parents:
        for name in binding_names(n):
            names[name].append(n)
        if isinstance(n, ast.Call):
            calls.append(n)
    records, pending = {}, []
    for row in group:
        cid = row["call_id"]
        item = records[cid] = dict(status="no_supported_caller", callers=[])
        matches = [c for c in calls if (c.lineno, c.col_offset) == (int(row["call_line"]), int(row["call_col"]))
                   and getattr(c.func, "attr", getattr(c.func, "id", "")) == row["pattern"].rsplit(".", 1)[-1]]
        if len(matches) != 1:
            item["status"] = "producer_identity_unresolved"
            continue
        call, = matches
        ret = parents[call]
        if isinstance(ret, ast.Await):
            ret = parents[ret]
        fn = owner(call, parents)
        if not isinstance(ret, ast.Return) or not isinstance(fn, DEFS):
            item["status"] = "outside_direct_return_rule"
            continue
        item.update(producer=fn.name, definition=fn.lineno, return_line=ret.lineno)
        scope = parents[fn]
        if fn.decorator_list or not isinstance(scope, (ast.Module, *DEFS, ast.ClassDef)):
            item["status"] = "decorated_or_conditional_definition"
            continue
        if any(isinstance(n, (ast.Yield, ast.YieldFrom)) and owner(n, parents) is fn for n in ast.walk(fn)):
            item["status"] = "generator_producer"
            continue
        alternate_returns = [n.lineno for n in ast.walk(fn) if isinstance(n, ast.Return)
                             and n is not ret and owner(n, parents) is fn]
        item["other_return_lines"] = sorted(alternate_returns)
        for site in calls:
            caller = owner(site, parents)
            if not isinstance(caller, DEFS) or caller is fn:
                continue
            target = site.func
            if isinstance(target, ast.Name) and target.id == fn.name and not isinstance(scope, ast.ClassDef):
                # Require a unique local definition and no competing binding even in other scopes.
                if names[fn.name] != [fn] or names["*"]:
                    continue
                if isinstance(scope, DEFS) and caller is not scope:
                    continue
                if isinstance(scope, DEFS) and site.lineno <= fn.end_lineno:
                    continue
                resolution = "lexical_direct"
            elif (isinstance(scope, ast.ClassDef) and parents[caller] is scope
                  and isinstance(target, ast.Attribute) and target.attr == fn.name
                  and isinstance(target.value, ast.Name) and target.value.id == "self"):
                resolution = "dynamic_self_review"
            else:
                continue
            entry = dict(line=site.lineno, column=site.col_offset, caller=caller.name,
                         caller_definition=caller.lineno, resolution=resolution)
            item["callers"].append(entry)
            if isinstance(fn, ast.AsyncFunctionDef) and not isinstance(parents[site], ast.Await):
                entry["status"] = "await_not_verified"
                continue
            bound = output_binding(site, parents)
            if bound is None:
                entry["status"] = "no_supported_binding"
                continue
            route, variable, body = bound
            entry.update(route=route, variable=variable, slices=[])
            pending.append((cid, entry, body))
        if item["callers"]:
            item["status"] = "caller_leads_only"
    return records, pending


def run():
    previous = json.loads(PREVIOUS.read_text(encoding="utf8"))
    wanted = {cid for cid, v in previous["records"].items()
              if v.get("output", {}).get("source_form") == "returned_to_caller" and v["output"]["status"] == "unresolved"}
    groups = defaultdict(list)
    for r in _rows(FRAME, ["call_id"]):
        if r["call_id"] in wanted:
            groups[r["repo"], r["rel_path"]].append(r)
    verified = source_hashes(MANIFEST)
    records, targets, selected = {}, defaultdict(list), {}
    for (repo, rel), group in groups.items():
        slug = repo.replace("/", "_")
        path = _safe_source(paths.REPOS_DIR, dict(repo_slug=slug, repo=repo, rel_path=rel))
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != verified.get(f"{slug}/{rel}"):
            raise ValueError(f"Source snapshot mismatch: {path}")
        items, pending = analyze_file(source, group)
        records.update(items)
        for cid, entry, body in pending:
            targets[slug, rel, entry["caller"], entry["variable"]].append(
                (cid, entry, body, range(1, len(source.splitlines()) + 1)))
    pairs = defaultdict(list)
    for r in _rows(ROOT / "slice_index.csv", ["slice_id"]):
        key = r["repo"], r["rel_path"], r["method"], r["variable"]
        if key in targets and r["code_kind"] == "production":
            pairs[r["slice_id"]].extend(targets[key])
            selected[r["slice_id"]] = set()
    for r in _rows(ROOT / "slice_pdg_lines.csv.gz", ["slice_id", "line"]):
        if r["slice_id"] in selected:
            selected[r["slice_id"]].add(int(r["line"]))
    for sid, candidates in pairs.items():
        for cid, entry, body, numbering in candidates:
            if entry["line"] not in selected[sid]:
                continue
            name = entry["variable"]
            seed = {name: ("model", (f"{name} [caller line {entry['line']}, producer {cid}]",))}
            flow = trace_decisions(body, seed, numbering, selected[sid], verified=True)
            entry["slices"].append(dict(slice_id=sid, findings=[dict(mark=f["mark"], detail=describe(f)) for f in flow]))
            if entry["resolution"] == "lexical_direct":
                records[cid]["status"] = "caller_slice_assessed"
    assert records.keys() == wanted
    statuses = Counter(r["status"] for r in records.values())
    positives = sum(any(f["mark"] in {"rejection_branch", "output_assertion", "alternate_return"}
                        for e in r["callers"] if e["resolution"] == "lexical_direct"
                        for s in e.get("slices", []) for f in s["findings"])
                    for r in records.values())
    return dict(summary=dict(frame=len(wanted), statuses=dict(statuses), action_candidate_producers=positives),
                records=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    result_path = parser.parse_args().output
    result = run()
    with result_path.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["summary"]))
