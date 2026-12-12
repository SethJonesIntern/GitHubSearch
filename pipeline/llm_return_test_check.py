"""Check two static signals for each saved production-method/test mapping.

Run from the repository root with py -3.14 -B -m pipeline.llm_return_test_check.
The default scope is the 396 repositories retained by the test-code-volume screen.
JSON goes to stdout. Original source and saved Joern tables are read only.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import json
from pathlib import Path

from pipeline import paths
from pipeline.direct_invoker_test_flow import (
    DISPATCH_LIMIT, SourceCache, _definition, _local_walk, _relative, _slug, analyze_saved_test,
)
from pipeline.response_guardrail_slices import (
    HIT_HEADERS, INDEX_HEADERS, _call, _rows, analyze_source, corroborate_slices,
)


EVIDENCE = paths.ARTIFACTS_DIR / "response_guardrail_slices"
MAPPINGS = EVIDENCE / "2026-11-12-two-arm-methodology-v1/mapped_test_edges.csv"
CALLS = EVIDENCE / "2026-11-04-v1/calls.csv"
MANIFEST = EVIDENCE / "2026-11-04-v1/manifest.json"
SCOPE = paths.ARTIFACTS_DIR / "test_code_ratio/2026-12-12-observed-decisions-v1/report.json"
EDGE_FIELDS = ("repo", "test_file", "test_method", "test_line", "test_line_end", "focal_file",
               "focal_line", "focal_line_end", "method_key", "method_qname", "file_rule", "method_rule")
OUTPUT_FIELDS = ("llm_output_returned", "method_return_affects_test_outcome")


def read_definition(cache, edge, side, known_hashes):
    repo, file = edge["repo"], edge[f"{side}_file"]
    slug = _slug(repo)
    rel_path = _relative(file, slug).as_posix()
    status, detail, source = cache.read(repo, file)
    if status != "ok":
        return None, None, detail, False
    digest = cache.hashes[str(cache.root / slug / rel_path)]
    saved_digest = known_hashes.get(f"{slug}/{rel_path}")
    if saved_digest and digest != saved_digest:
        return None, None, "source differs from the frozen snapshot", False
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as exc:
        return None, None, str(exc), False
    node = _definition(tree, int(edge[f"{side}_line"]))
    name = edge["method_qname"].rsplit(".", 1)[-1] if side == "focal" else edge["test_method"]
    if node is None or node.name != name or node.end_lineno != int(edge[f"{side}_line_end"]):
        return None, None, "saved definition name or line range differs from source", False
    return source, node, "", saved_digest is not None


def check_method(cache, edge, calls_by_file, known_hashes):
    source, node, detail, snapshot_verified = read_definition(cache, edge, "focal", known_hashes)
    evidence = {"status": "unresolved", "detail": detail, "returns": [],
                "snapshot_verified": snapshot_verified}
    if node is None:
        return evidence
    local = [child for statement in node.body for child in _local_walk(statement)]
    if any(isinstance(child, (ast.Yield, ast.YieldFrom)) for child in local):
        evidence["detail"] = "generator output is outside the return-value check"
        return evidence
    returns = [child for child in local if isinstance(child, ast.Return)]
    if all(child.value is None or isinstance(child.value, ast.Constant) and child.value.value is None
           for child in returns):
        evidence.update(status="no", detail="method has no value-bearing return")
        return evidence
    terminal = node.body[-1]
    if isinstance(terminal, ast.Return) and isinstance(terminal.value, ast.Constant):
        literal = ast.dump(terminal.value)
        if all(child.value is not None and ast.dump(child.value) == literal for child in returns):
            evidence.update(status="no", detail="method returns the same literal on all return paths")
            return evidence
    positions = {(child.lineno, child.col_offset) for child in local if isinstance(child, ast.Call)}
    key = edge["repo"], _relative(edge["focal_file"], _slug(edge["repo"])).as_posix()
    calls = [call for call in calls_by_file[key] if (call["call_line"], call["call_col"]) in positions]
    results = analyze_source(source, calls, include_return_flow=True)
    for result in results:
        evidence["returns"].extend(route for route in result["routes"]
                                  if route["route_kind"] == "returned_response")
    if evidence["returns"]:
        evidence.update(status="yes", detail="local source flow from a saved LLM call to a return")
    else:
        evidence["detail"] = "no supported local response-to-return flow found"
        evidence["diagnostics"] = sorted({item for result in results for item in result["limitations"]})
    return evidence


def check_test(cache, edge, known_hashes):
    source, node, detail, snapshot_verified = read_definition(cache, edge, "test", known_hashes)
    evidence = {"status": "unresolved", "detail": detail, "checks": [],
                "snapshot_verified": snapshot_verified}
    if node is None:
        return evidence
    result = analyze_saved_test(source, node.lineno, edge["method_qname"], include_call_use=True)
    evidence["diagnostics"] = [detail for detail in result["limitations"] if detail != DISPATCH_LIMIT]
    evidence["checks"] = [dict(check, evidence="saved_focal_mapping_local_return_to_failure_candidate")
                          for check in result["checks"]]
    if result["checks"]:
        evidence.update(status="yes", detail="local method-return flow into a test failure condition")
    elif result.get("call_result_discarded"):
        evidence.update(status="no", detail="the matched invocation discards its return value")
    else:
        evidence["detail"] = result["detail"] or "no supported local return-to-failure flow found"
    return evidence


def add_joern(rows, artifact_dir):
    files = {name: artifact_dir / name for name in
             ("slice_call_hits.csv", "slice_index.csv", "slice_pdg_lines.csv.gz")}
    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        return {"status": "unavailable", "missing_tables": missing}

    returned = {}
    tests = defaultdict(list)
    for row in rows:
        for ret in row["production_evidence"]["returns"]:
            returned[(ret["call_id"], ret["sink_line"])] = ret
        key = _slug(row["repo"]), row["test_file"], row["test_method"]
        tests[key].extend((row["test_line"], check) for check in row["test_evidence"]["checks"])
    call_ids = {call_id for call_id, _ in returned}
    hits = [hit for hit in _rows(files["slice_call_hits.csv"], HIT_HEADERS) if hit["call_id"] in call_ids]
    test_candidates = defaultdict(list)
    if any(tests.values()):
        for item in _rows(files["slice_index.csv"], (*INDEX_HEADERS, "is_duplicate")):
            if item["is_duplicate"] != "0" or item["code_kind"] not in {"test", "test_support"}:
                continue
            key = item["repo"], item["rel_path"], item["method"]
            for definition, check in tests.get(key, ()):
                if item["variable"] in check["variables"] and check["call_line"] != check["check_line"]:
                    test_candidates[int(item["slice_id"])].append((definition, check))

    wanted = {int(hit["slice_id"]) for hit in hits} | test_candidates.keys()
    lines = defaultdict(set)
    if wanted:
        for item in _rows(files["slice_pdg_lines.csv.gz"], ("slice_id", "line")):
            sid = int(item["slice_id"])
            if sid in wanted:
                lines[sid].add(int(item["line"]))
    entries = corroborate_slices(list(returned.values()), hits, lines)
    by_return = {(item["call_id"], item["sink_line"]): item for item in entries}
    for row in rows:
        for ret in row["production_evidence"]["returns"]:
            item = by_return[(ret["call_id"], ret["sink_line"])]
            ret.update(joern_status=item["joern_status"], response_slice_ids=item["response_slice_ids"])
        for check in row["test_evidence"]["checks"]:
            check["joern_slice_ids"] = []
    for sid, candidates in sorted(test_candidates.items()):
        for definition, check in candidates:
            if {definition, check["call_line"], check["check_line"]} <= lines[sid]:
                check["joern_slice_ids"].append(sid)
    return {"status": "checked_saved_line_membership"}


def run(mapping_path, calls_path, manifest_path, scope_path, repos_dir, artifact_dir, selected):
    scope = json.loads(scope_path.read_text(encoding="utf-8"))["repositories"]
    keep = {item["repo"] for item in scope if item["decision"] == "pass"}
    if selected - keep:
        raise ValueError(f"repositories outside the retained scope: {', '.join(sorted(selected - keep))}")
    edges = [edge for edge in _rows(mapping_path, EDGE_FIELDS) if edge["repo"] in (selected or keep)]
    if not edges:
        raise ValueError("no saved method/test mappings for the requested scope")
    known_hashes = {
        name.replace("\\", "/").rsplit("/pipeline/repos/", 1)[-1]: digest
        for name, digest in json.loads(manifest_path.read_text(encoding="utf-8"))["inspected_sources"].items()
    }
    wanted = {(edge["repo"], _relative(edge["focal_file"], _slug(edge["repo"])).as_posix()) for edge in edges}
    calls_by_file = defaultdict(list)
    for call in _rows(calls_path, ("call_id", "repo", "rel_path", "code_kind", "call_line", "call_col", "pattern")):
        key = call["repo"], call["rel_path"]
        if key in wanted and call["code_kind"] == "production":
            calls_by_file[key].append(_call(call))

    cache = SourceCache(repos_dir)
    methods = {}
    rows = []
    for edge in edges:
        key = edge["method_key"]
        if key not in methods:
            methods[key] = check_method(cache, edge, calls_by_file, known_hashes)
        production = methods[key]
        test = check_test(cache, edge, known_hashes)
        rows.append({"repo": edge["repo"], "method_key": key, "method_qname": edge["method_qname"],
                     "test_file": _relative(edge["test_file"], _slug(edge["repo"])).as_posix(),
                     "test_method": edge["test_method"], "test_line": int(edge["test_line"]),
                     "mapping": {"file_rule": edge["file_rule"], "method_rule": edge["method_rule"]},
                     OUTPUT_FIELDS[0]: production["status"], OUTPUT_FIELDS[1]: test["status"],
                     "production_evidence": production, "test_evidence": test})
    joern = add_joern(rows, artifact_dir)
    return {"unit": "saved test-to-method mapping", "rows": len(rows), "joern": joern,
            "summary": {field: dict(Counter(row[field] for row in rows)) for field in OUTPUT_FIELDS},
            "limitations": [
                "Yes is a static local-flow candidate. Dispatch, fixtures, reachability and test execution are unverified.",
                "Two yes values do not establish that the assertion checks the particular response-derived field.",
                "Joern IDs corroborate original line co-membership. They do not recover interprocedural paths.",
                "The screen examines method returns and leaves tests of side effects outside its scope.",
            ], "mappings": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", action="append", default=[], metavar="OWNER/REPO")
    parser.add_argument("--repos-dir", type=Path, default=paths.REPOS_DIR)
    parser.add_argument("--slice-dir", type=Path, default=paths.ARTIFACTS_DIR)
    args = parser.parse_args()
    try:
        result = run(MAPPINGS, CALLS, MANIFEST, SCOPE, args.repos_dir, args.slice_dir, set(args.repo))
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
