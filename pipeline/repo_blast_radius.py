"""Measure repository-level static LLM reach from the saved Stage-5 data.

Run from the GitHubSearch root after the scope decisions are final:

    py -3.14 -B -m pipeline.repo_blast_radius --decisions PATH --output NEW.json

Use the reviewed report.json with repositories[].repo and decision (pass/fail).
--calls defaults to the frozen observed framework call sites, including tests.
Pass a different scoped call-site CSV explicitly if the call-site cuts change.
Keep calls, invokers and graph health from compatible analysis snapshots.
The saved invoker forest retains one parent per caller. Missing rows and
alternative paths can hide downstream reach. Percentages measure detections.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict, deque
from pathlib import Path
from statistics import median


ARTIFACTS = Path("pipeline/artifacts")
CALLS = ARTIFACTS / "response_guardrail_slices/2026-11-04-v1/calls.csv"


def rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(required.split()) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} missing columns {sorted(missing)}")
        yield from reader


def retained_repos(path):
    decisions = {}
    for row in json.loads(path.read_text(encoding="utf-8-sig"))["repositories"]:
        name, decision = row["repo"], row["decision"]
        if not name or name in decisions or decision not in {"pass", "fail"}:
            raise ValueError(f"Invalid or duplicate repository decision: {row}")
        decisions[name] = decision
    retained = {repo for repo, decision in decisions.items() if decision == "pass"}
    if not retained:
        raise ValueError("No retained repositories in decisions")
    return retained


def rate(count, total):
    return {"count": count, "denominator": total,
            "percent": 100 * count / total if total else None}


def downstream_nodes(parents, direct):
    """Follow saved callee-to-caller links at any positive distance."""
    callers = defaultdict(list)
    for caller, callee in parents.items():
        if callee is not None:
            callers[callee].append(caller)
    reached = set()
    queue = deque(direct)
    while queue:
        for caller in callers[queue.popleft()]:
            if caller not in reached:
                reached.add(caller)
                queue.append(caller)
    return reached


def measure(decisions, calls, invokers, health):
    retained = retained_repos(decisions)
    sites = defaultdict(set)
    for row in rows(calls, "repo framework enclosing_qname"):
        if row["repo"] in retained and row["framework"] not in {"openai", "anthropic", ""}:
            sites[row["repo"]].add(row["enclosing_qname"])

    graphs = {}
    for row in rows(health, "repo graph_usable total_functions llm_direct_invokers llm_transitive_invokers"):
        repo = row["repo"]
        if repo in retained:
            if repo in graphs or row["graph_usable"].lower() not in {"true", "false"}:
                raise ValueError(f"Invalid or duplicate graph-health row for {repo}")
            graphs[repo] = row

    parents = defaultdict(dict)
    for row in rows(invokers, "repo kind qname reason"):
        repo, name = row["repo"], row["qname"]
        if repo not in retained:
            continue
        if row["kind"] == "direct":
            parent = None
        elif row["kind"] == "transitive" and row["reason"].startswith("calls "):
            parent = row["reason"][6:].strip()
            if not parent:
                raise ValueError(f"Missing parent for {repo} {name}")
        else:
            raise ValueError(f"Invalid invoker row for {repo} {name}")
        if name in parents[repo] or not name:
            raise ValueError(f"Duplicate or empty invoker identity for {repo} {name}")
        parents[repo][name] = parent

    results = []
    for repo in sorted(retained):
        graph = graphs.get(repo)
        usable = bool(graph and graph["graph_usable"].lower() == "true")
        nodes = parents[repo]
        direct = sites[repo].intersection(nodes)
        downstream = set()
        if usable:
            direct_rows = sum(parent is None for parent in nodes.values())
            if (direct_rows != int(graph["llm_direct_invokers"]) or
                    len(nodes) - direct_rows != int(graph["llm_transitive_invokers"])):
                raise ValueError(f"Invoker inventory disagrees with graph health for {repo}")
            downstream = downstream_nodes(nodes, direct)
        total = int(graph["total_functions"]) if graph else None
        results.append({
            "repo": repo, "any_llm_call_detected": bool(sites[repo]),
            "graph_status": "usable" if usable else ("unusable" if graph else "missing"),
            "downstream_detected": bool(downstream) if usable else None,
            "total_functions": total, "indexed_direct_functions": len(direct),
            "transitive_only_functions": len(downstream - direct) if usable else None,
        })
    usable_rows = [row for row in results if row["graph_status"] == "usable"]
    function_rows = [row for row in usable_rows if row["total_functions"] > 0]
    medians = {}
    for field in ("indexed_direct_functions", "transitive_only_functions"):
        shares = [100 * row[field] / row["total_functions"] for row in function_rows]
        medians[field] = median(shares) if shares else None
    return {
        "any_llm_reach": rate(sum(row["any_llm_call_detected"] for row in results), len(results)),
        "usable_graph_coverage": rate(len(usable_rows), len(results)),
        "downstream_reach": rate(sum(row["downstream_detected"] for row in usable_rows), len(usable_rows)),
        "function_share_median_pct": medians, "repos_in_function_medians": len(function_rows),
        "interpretation": "Static detections in the supplied call inventory and saved single-parent invoker paths.",
        "repositories": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--decisions", required=True, type=Path)
    parser.add_argument("--calls", type=Path, default=CALLS)
    parser.add_argument("--invokers", type=Path, default=ARTIFACTS / "llm_invokers_all.csv")
    parser.add_argument("--health", type=Path, default=ARTIFACTS / "call_graph_health.csv")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    inputs = {key: getattr(args, key) for key in ("decisions", "calls", "invokers", "health")}
    result = measure(**inputs)
    result["inputs"] = {}
    for key, path in inputs.items():
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        result["inputs"][key] = {"path": str(path), "sha256": digest}
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
