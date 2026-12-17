"""Count distinct tracked Python files reached by the saved LLM caller paths.

Run from the repo root with --report pointing to repo_blast_radius's JSON
and --out-dir pointing to a fresh artifact directory.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from pipeline import paths
from pipeline.repo_blast_radius import downstream_nodes, rows
from pipeline.repo_test_ratio import python_blobs, repo_slug


def percent(files, total):
    return 100 * len(files) / total if files is not None and total else None


def run(report_path, out_dir):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    inputs = {}
    for key, entry in report["inputs"].items():
        path = Path(entry["path"])
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"Input differs from the repository run: {path}")
        inputs[key] = path
    cohort = {r["repo"]: r for r in report["repositories"]}
    decisions = json.loads(inputs["decisions"].read_text(encoding="utf-8-sig"))
    revisions = {r["repo"]: r["revision"] for r in decisions["repositories"] if r["decision"] == "pass"}
    if revisions.keys() != cohort.keys():
        raise ValueError("Retained roster differs from repository report")
    sites = defaultdict(set)
    for r in rows(inputs["calls"], "repo rel_path enclosing_qname framework"):
        if r["repo"] in cohort and r["framework"] not in {"openai", "anthropic", ""}:
            sites[r["repo"]].add((r["enclosing_qname"], r["rel_path"]))
    locations = defaultdict(dict)
    parents = defaultdict(dict)
    for r in rows(inputs["invokers"], "repo qname file reason kind"):
        repo = r["repo"]
        if repo in cohort:
            prefix = repo_slug(repo) + "/"
            if not r["file"].startswith(prefix):
                raise ValueError(f"Unexpected file prefix: {r['file']}")
            locations[repo][r["qname"]] = r["file"][len(prefix):]
            parents[repo][r["qname"]] = r["reason"].removeprefix("calls ") if r["kind"] == "transitive" else None

    table, evidence = [], {}
    for repo, old in sorted(cohort.items()):
        revision = revisions[repo]
        tracked = {name for name, _ in python_blobs(paths.REPOS_DIR / repo_slug(repo), revision)}
        total = len(tracked)
        direct = {name for _, name in sites[repo]} & tracked
        seeds = {fn for fn, name in sites[repo] if name in direct and locations[repo].get(fn) == name}
        callers = extra = touched = None
        outside = {name for _, name in sites[repo]} - tracked
        if old["graph_status"] == "usable":
            reached = downstream_nodes(parents[repo], seeds)
            caller_paths = {locations[repo][fn] for fn in reached}
            outside.update(caller_paths - tracked)
            callers = caller_paths & tracked
            extra = callers - direct
            touched = callers | direct
        table.append({
            "repo": repo, "revision": revision, "graph_status": old["graph_status"],
            "tracked_python_files": total, "direct_files": len(direct),
            "direct_pct": percent(direct, total),
            "caller_files": len(callers) if callers is not None else None,
            "caller_pct": percent(callers, total),
            "additional_files_beyond_call_sites": len(extra) if extra is not None else None,
            "additional_pct": percent(extra, total),
            "any_touched_files": len(touched) if touched is not None else None,
            "any_touched_pct": percent(touched, total),
        })
        evidence[repo] = {"direct": sorted(direct),
                          "callers": sorted(callers) if callers is not None else None,
                          "detected_paths_outside_inventory": sorted(outside)}
    measured = [r for r in table if r["caller_pct"] is not None]
    summary = {
        "repository_report": str(report_path), "inputs": report["inputs"],
        "denominator": "Tracked regular .py files at the recorded decision revision, including tests.",
        "caller_pct": "Files containing a caller at positive distance from an eligible call, including same-file callers.",
        "additional_pct": "Caller files without an eligible direct call.",
        "any_touched_pct": "Distinct direct-call or caller files as a percentage of tracked Python files.",
        "limitation": "Saved static caller paths retain one parent per invoker. Blank percentages indicate unavailable measurements.",
        "repositories": len(table), "measured": len(measured),
        "median_percent": {k: median(r[k] for r in measured) if measured else None
                           for k in ("direct_pct", "caller_pct", "additional_pct", "any_touched_pct")},
        "repos_with_additional_files": sum(r["additional_files_beyond_call_sites"] > 0 for r in measured),
    }
    out_dir.mkdir(exist_ok=False, parents=True)
    with (out_dir / "repositories.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    for name, data in (("summary.json", summary), ("file_paths.json", evidence)):
        (out_dir / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    run(args.report, args.out_dir)
