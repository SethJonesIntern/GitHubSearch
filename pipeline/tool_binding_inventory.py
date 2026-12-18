"""Inventory binding syntax before comparing to saved decorated-definition links."""
import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

from pipeline import tool_binding_trace as trace
from pipeline.input_slice_conditions import FRAME, MANIFEST
from pipeline.slice_guardrail_detector import source_hashes
from pipeline.slice_index import code_kind
from pipeline.tool_binding_strategies import BINDING_STRATEGIES
from pipeline.tool_decorators import DECISIONS

BASELINE = FRAME.parent.parent / "2026-12-17-tool-binding-trace-v2.json"


def slot_state(value):
    if isinstance(value, ast.Constant) and value.value is None:
        return "none"
    if isinstance(value, (ast.List, ast.Tuple, ast.Set)):
        if not value.elts:
            return "empty"
        return "unpacking" if all(isinstance(x, ast.Starred) for x in value.elts) else "nonempty"
    if isinstance(value, ast.Dict):
        if not value.keys:
            return "empty"
        return "mapping" if any(value.keys) else "unpacking"
    if isinstance(value, (*trace.FUNCTIONS, ast.Lambda)):
        return "function"
    if isinstance(value, (ast.Call, ast.ListComp, ast.GeneratorExp, ast.IfExp, ast.BinOp, ast.Await)):
        return "computed"
    return "unresolved"


def site_state(slots):
    states = {item["state"] for item in slots.values()}
    if states <= {"empty", "none"}:
        return "explicit_empty_or_none"
    if states & {"nonempty", "function"}:
        return "nonempty_or_function"
    return "other_or_unresolved"


class Inventory(trace.Trace):
    def __init__(self, repo, files, read):
        super().__init__({"candidates": []}, files, read)
        self.unpacked_calls = set()

    def record(self, mod, node, api, slots, owner=None, direct=False, definition=None):
        # Use the very same API matching rules, without resolving a single tool ID.
        key = (mod.path, *trace.span(node))
        if definition is not None:
            slots = {"decorated_function": definition}
        evidence = {}
        for name, expr in slots.items():
            _, value, trail = self.resolve(mod, expr)
            evidence[name] = dict(span=trace.span(expr), syntax=type(expr).__name__,
                                  state=slot_state(value), trace=trail)
        scope = mod.scope(node)
        record = dict(path=mod.path, span=trace.span(node), api=api,
                      code_kind=code_kind(mod.path, getattr(scope, "name", "")),
                      conditional=mod.conditional(node), slots=evidence, state=site_state(evidence))
        if direct:
            record["route"] = "direct"
        elif api in BINDING_STRATEGIES:
            record["route"] = "documented"
        else:
            record["route"] = "inferred"
        self.bindings[key] = record
        if owner is not None:
            other, value, _ = self.resolve(mod, owner)
            if isinstance(value, ast.Call):
                self.owners[other.path, *trace.span(value)].append(key)

    def scan(self, mod, call_points):
        super().scan(mod, call_points)
        for call in mod.calls:
            direct = trace.span(call) in call_points
            key = (mod.path, *trace.span(call))
            if direct and any(kw.arg is None for kw in call.keywords):
                self.unpacked_calls.add(call_points[trace.span(call)])
            if key in self.bindings:
                continue
            slots = {kw.arg: kw.value for kw in call.keywords if kw.arg in trace.SLOTS}
            if not slots:
                continue
            # Preserve otherwise unmatched keyword hits for review, including
            # pass-through helpers and unrelated uses of "functions".
            api = self.api(mod, call.func) or trace.terminal(call.func)
            self.record(mod, call, api, slots, direct=direct)
            if not direct:
                self.bindings[key]["route"] = "keyword_only"

    def link(self, mod, call):
        # Generic keyword hits cannot establish an agent or model binding.
        return [(key, chain) for key, chain in super().link(mod, call)
                if self.bindings[key]["route"] != "keyword_only"]


def scan(repo, calls):
    inv, links = trace.scan_snapshot(repo, calls, Inventory, search_all=True)
    if set(links) != {row["call_id"] for row in calls}:
        raise ValueError(f"Call verification failed in {repo['repo']}")
    keys = sorted(inv.bindings)
    index = {key: i for i, key in enumerate(keys)}
    return dict(repo=repo["repo"], revision=repo["revision"], python_files=inv.python_files,
                screened_files=inv.screened_files, parse_failures=inv.skipped,
                sites=[inv.bindings[key] for key in keys],
                calls=[dict(call_id=cid, unpacked=cid in inv.unpacked_calls,
                            sites=sorted({index[key] for key, _ in hits})) for cid, hits in links.items()])


def compare(results, baseline):
    previous = {r["repo"]: r for r in baseline["repositories"]}
    summary = Counter()
    routes = defaultdict(Counter)
    call_groups = defaultdict(Counter)
    for repo in results:
        old = previous[repo["repo"]]
        if old["revision"] != repo["revision"]:
            raise ValueError("Snapshot mismatch")
        prior = {(b["path"], b["line"], b["col"], b["end_line"], b["end_col"]): b
                 for b in old["bindings"]}
        if not old["definitions"]:
            summary["repositories_without_candidates"] += 1
        summary["python_files"] += repo["python_files"]
        summary["screened_files"] += repo["screened_files"]
        summary["parse_failures"] += len(repo["parse_failures"])
        seen = set()
        for site in repo["sites"]:
            previous_site = prior.pop((site["path"], *site["span"]), None)
            site["prior_definition_link"] = bool(previous_site and previous_site["tools"])
            route = site["route"]
            counts = routes[route]
            counts["sites"] += 1
            counts["production_labelled"] += site["code_kind"] == "production"
            counts[site["state"]] += 1
            counts["prior_definition_link"] += site["prior_definition_link"]
            counts["new_sites"] += previous_site is None
            counts["in_repos_without_candidates"] += not old["definitions"]
            seen.add(route)
        if prior:
            raise ValueError(f"Lost prior sites in {repo['repo']}")
        for route in seen:
            routes[route]["repositories"] += 1
        summary["repositories"] += 1
        summary["repositories_with_bindings"] += bool(seen & {"documented", "inferred"})
        for call in repo["calls"]:
            sites = [repo["sites"][idx] for idx in call["sites"]]
            kinds = {s["route"] for s in sites}
            route = next((k for k in ("direct", "documented", "inferred") if k in kinds), "no_link")
            counts = call_groups[route]
            counts["calls"] += 1
            counts["prior_definition_link"] += any(s["prior_definition_link"] for s in sites)
            counts["unpacked"] += call["unpacked"]
            if sites:
                states = {s["state"] for s in sites}
                if "nonempty_or_function" in states:
                    counts["nonempty_or_function"] += 1
                elif "other_or_unresolved" in states:
                    counts["other_or_unresolved"] += 1
                else:
                    counts["explicit_empty_or_none"] += 1
    return dict(summary=summary, sites=routes, retained_calls=call_groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output
    if output.exists():
        parser.error("Choose a fresh output path")
    repos = [r for r in json.loads(DECISIONS.read_bytes())["repositories"] if r["decision"] == "pass"]
    by_repo = defaultdict(list)
    with FRAME.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            by_repo[row["repo"]].append(row)
    if not by_repo.keys() <= {repo["repo"] for repo in repos}:
        raise ValueError("Retained call frame and decisions disagree")
    inputs = [DECISIONS, FRAME, MANIFEST, BASELINE, Path(__file__), Path(trace.__file__),
              Path(__file__).with_name("tool_binding_strategies.py")]
    hashes = {p.name: trace.digest(p.read_bytes()) for p in inputs}
    with ProcessPoolExecutor(max_workers=4, initializer=trace.init_pool,
                             initargs=(source_hashes(MANIFEST),)) as pool:
        jobs = [pool.submit(scan, repo, by_repo[repo["repo"]]) for repo in repos]
        results = []
        for i, job in enumerate(jobs, 1):
            results.append(job.result())
            if i % 40 == 0:
                print(f"{i}/{len(repos)}", flush=True)
    counts = compare(results, json.loads(BASELINE.read_bytes()))
    report = dict(counts=counts, inputs=hashes, repositories=results)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, separators=(",", ":"))
        stream.write("\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
