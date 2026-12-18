"""Trace decorated definitions through static Python bindings to retained call sites."""
import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import warnings

from pipeline import paths
from pipeline.engines import repo_slug
from pipeline.input_slice_conditions import FRAME, MANIFEST
from pipeline.repo_test_ratio import python_blobs
from pipeline.slice_guardrail_detector import source_hashes
from pipeline.tool_binding_strategies import BINDING_STRATEGIES, tool_arguments
from Applications.keep_frequency import category
from pipeline.tool_binding_strategies import BINDINGS_BY_FRAMEWORK

INVENTORY = FRAME.parent.parent / "2026-12-17-tool-decorators-v2.json"
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
SCOPES = (*FUNCTIONS, ast.ClassDef, ast.Lambda, ast.Module)
BRANCHES = (ast.If, ast.Try, ast.TryStar, ast.Match, ast.For, ast.AsyncFor, ast.While, ast.IfExp)
FACTORIES = {api.rsplit(".", 1)[-1] for api, rule in BINDING_STRATEGIES.items()
             if rule.kind in {"factory", "constructor"}}
SLOTS = {"tools", "functions", "toolsets", "extra_tools", "external_tools", "workbench"}
METHODS = {"bind_tools", "bind_functions", "add_tool", "add_plugin", "add_llm_tools",
           "tool", "tool_plain", "register_for_llm", "with_tools", "register_tool"}
SEARCH_TERMS = sorted(SLOTS | METHODS | FACTORIES)
BINDING_PATTERN = re.compile(rb"\b(?:" + b"|".join(s.encode() for s in SEARCH_TERMS) + rb")\b")
MUTATORS = {"append", "extend", "insert", "clear", "remove", "pop", "update", "discard"}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def terminal(node):
    return getattr(node, "attr", getattr(node, "id", ""))


def point(node):
    return node.lineno, node.col_offset


def span(node):
    # Chained calls can start at the same column, including a binding and its invocation.
    return node.lineno, node.col_offset, node.end_lineno, node.end_col_offset


class Module:
    """Collect lexical writes, including unsupported ones that block a trace."""

    def __init__(self, path, raw):
        self.path = path
        self.tree = ast.parse(raw)
        self.parents = {child: parent for parent in ast.walk(self.tree)
                        for child in ast.iter_child_nodes(parent)}
        self.defs = defaultdict(list)
        self.calls = []
        self.decorators = {}
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call):
                self.calls.append(node)
            if isinstance(node, FUNCTIONS):
                for dec in node.decorator_list:
                    self.decorators[dec] = node
            if isinstance(node, (*FUNCTIONS, ast.ClassDef)):
                self.write(node.name, node, node)
            elif isinstance(node, ast.arg):
                self.write(node.arg, node, None)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for item in node.names:
                    self.write(item.asname or item.name.split(".")[0], node, item)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                parent = self.parents[node]
                value = parent.value if isinstance(parent, (ast.Assign, ast.AnnAssign)) else None
                self.write(node.id, node, value)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in MUTATORS and isinstance(node.func.value, ast.Name):
                    self.write(node.func.value.id, node, None)
            elif isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
                if isinstance(node.value, ast.Name):
                    self.write(node.value.id, node, None)
        for writes in self.defs.values():
            writes.sort(key=lambda pair: point(pair[0]))

    def write(self, name, node, value):
        self.defs[self.scope(node), name].append((node, value))

    def scope(self, node):
        while node in self.parents:
            child = node
            node = self.parents[node]
            if isinstance(node, FUNCTIONS) and child in node.decorator_list:
                continue
            if isinstance(node, SCOPES):
                return node
        return self.tree

    def conditional(self, node):
        while node in self.parents:
            node = self.parents[node]
            if isinstance(node, BRANCHES):
                return True
            if isinstance(node, SCOPES):
                break
        return False

    def lookup(self, name, use):
        scope = self.scope(use)
        while True:
            writes = self.defs.get((scope, name), [])
            if writes:
                if use is self.tree:
                    return writes[0] if len(writes) == 1 else (None, None)
                for node, value in reversed(writes):
                    if point(node) >= point(use):
                        continue
                    if isinstance(node, ast.Name) and self.parents[node] in self.ancestors(use):
                        continue
                    return node, value
                return None, None
            if scope is self.tree:
                return None, None
            scope = self.scope(scope)
            if isinstance(scope, ast.ClassDef):
                scope = self.scope(scope)

    def ancestors(self, node):
        while node in self.parents:
            node = self.parents[node]
            yield node


class Trace:
    def __init__(self, repo, files, read):
        self.files = files
        self.read = read
        self.skipped = {}
        self.load = lru_cache(maxsize=32)(self.parse)
        self.tools = {(f["path"], f["line"]): i for i, f in enumerate(repo["candidates"])}
        self.bindings = {}
        self.owners = defaultdict(list)

    def parse(self, path):
        try:
            raw = self.read(path)
            return Module(path, raw)
        except (SyntaxError, ValueError, RecursionError) as exc:
            self.skipped[path] = str(exc)
            return None

    def imported(self, mod, stmt, alias, tail):
        folder = PurePosixPath(mod.path).parent
        if isinstance(stmt, ast.ImportFrom):
            parts = (stmt.module or "").split(".") if stmt.module else []
            parts += [alias.name, *tail]
            level = stmt.level
        else:
            parts = (alias.name.split(".") if alias.asname else [alias.name.split(".")[0]]) + tail
            level = 0
        if level:
            if level > len(folder.parts) + 1:
                return None, None
            bases = [PurePosixPath(*folder.parts[:len(folder.parts) + 1 - level])]
        else:
            bases = [folder, *folder.parents, PurePosixPath("src")]
        paths_found = set()
        for base in bases:
            stem = base.joinpath(*parts[:-1])
            for name in (str(stem) + ".py", str(stem / "__init__.py")):
                if name in self.files:
                    paths_found.add(name)
        if len(paths_found) == 1:
            return self.load(paths_found.pop()), parts[-1]
        if level or paths_found:
            return None, None
        return None, ".".join(parts)

    def resolve(self, mod, expr, trail=(), depth=0):
        """Follow simple assignments, imports and re-exports to a node or external API."""
        if expr is None or depth > 14:
            return mod, None, trail
        root, tail = expr, []
        while isinstance(root, ast.Attribute):
            tail.insert(0, root.attr)
            root = root.value
        if not isinstance(root, ast.Name):
            return mod, expr, trail
        use = root
        name = root.id
        for _ in range(15 - depth):
            stmt, value = mod.lookup(name, use)
            if value is None:
                return mod, None, trail
            trail += ((mod.path, stmt.lineno, mod.conditional(stmt)),)
            if isinstance(value, ast.alias):
                other, name = self.imported(mod, stmt, value, tail)
                if other is None:
                    return mod, name, trail
                mod, use, tail = other, other.tree, []
                continue
            if tail:
                return mod, None, trail
            if isinstance(value, (ast.Name, ast.Attribute)):
                return self.resolve(mod, value, trail, depth + 1)
            return mod, value, trail
        return mod, None, trail

    def api(self, mod, expr):
        _, api, _ = self.resolve(mod, expr)
        if isinstance(api, str):
            return api
        if isinstance(expr, ast.Attribute):
            other, obj, _ = self.resolve(mod, expr.value)
            if isinstance(obj, ast.Call):
                ctor = obj.func.value if isinstance(obj.func, ast.Subscript) else obj.func
                _, cls, _ = self.resolve(other, ctor)
                if isinstance(cls, str):
                    return f"{cls}.{expr.attr}"
        return None

    def members(self, mod, expr, trail=(), depth=0):
        if depth > 12:
            yield None, trail
            return
        mod, value, trail = self.resolve(mod, expr, trail)
        if isinstance(value, FUNCTIONS):
            yield self.tools.get((mod.path, value.lineno)), trail
        elif isinstance(value, (ast.List, ast.Tuple, ast.Set)):
            for item in value.elts:
                yield from self.members(mod, item, trail, depth + 1)
        elif isinstance(value, ast.Starred):
            yield from self.members(mod, value.value, trail, depth + 1)
        elif isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
            for item in (value.left, value.right):
                yield from self.members(mod, item, trail, depth + 1)
        elif isinstance(value, ast.Call) and self.api(mod, value.func) in {"pydantic_ai.Tool", "pydantic_ai.tools.Tool"}:
            fn = next((kw.value for kw in value.keywords if kw.arg == "function"), None)
            yield from self.members(mod, value.args[0] if value.args else fn, trail, depth + 1)
        else:
            yield None, trail

    def plugin_members(self, mod, expr):
        other, instance, trail = self.resolve(mod, expr)
        if isinstance(instance, ast.Call):
            other, cls, trail = self.resolve(other, instance.func, trail)
            if isinstance(cls, ast.ClassDef):
                for fn in cls.body:
                    if isinstance(fn, FUNCTIONS) and any(
                        terminal(d.func if isinstance(d, ast.Call) else d) == "kernel_function"
                        for d in fn.decorator_list
                    ):
                        yield self.tools.get((other.path, fn.lineno)), trail

    def record(self, mod, node, api, slots, owner=None, direct=False, definition=None):
        key = (mod.path, *span(node))
        links = {}
        dynamic = []
        empty = []
        for slot, expr in slots.items():
            if slot == "plugin":
                members = list(self.plugin_members(mod, expr)) or [(None, ())]
            else:
                members = list(self.members(mod, expr))
            if not members:
                empty.append(slot)
            for index, trail in members:
                if index is None:
                    dynamic.append(slot)
                else:
                    links[index] = dict(slot=slot, trace=trail)
        if definition is not None:
            index = self.tools.get((mod.path, definition.lineno))
            if index is not None:
                links[index] = dict(slot="decorated_function", trace=[])
        if not links and not slots:
            return
        family = category(api.split(".")[0]) if "." in api else None
        record = dict(path=mod.path, line=node.lineno, col=node.col_offset, api=api,
                      framework=family if family in BINDINGS_BY_FRAMEWORK else None,
                      end_line=node.end_lineno, end_col=node.end_col_offset, empty_slots=empty,
                      route="call_argument" if direct else "binding",
                      documented=api in BINDING_STRATEGIES, conditional=mod.conditional(node),
                      tools=links, unresolved_slots=sorted(set(dynamic)))
        if isinstance(node, ast.Call):
            record["dynamic_slots"] = sorted({slot for slot in dynamic if isinstance(
                self.resolve(mod, slots[slot])[1], (ast.Call, ast.IfExp, ast.ListComp, ast.GeneratorExp)
            ) and slot != "plugin"})
            record["restrictions"] = {kw.arg: ast.unparse(kw.value)[:120] for kw in node.keywords
                                      if kw.arg in {"tool_choice", "function_call", "prepare", "is_enabled"}}
        self.bindings[key] = record
        if owner is not None:
            other, value, trail = self.resolve(mod, owner)
            if isinstance(value, ast.Call):
                self.owners[other.path, *span(value)].append(key)
                record["owner_trace"] = trail
            else:
                record["unresolved_owner"] = True

    def scan(self, mod, call_points):
        for dec, fn in mod.decorators.items():
            target = dec.func if isinstance(dec, ast.Call) else dec
            if not isinstance(target, ast.Attribute) or target.attr not in {"tool", "tool_plain", "register_for_llm"}:
                continue
            api = self.api(mod, target)
            if api in BINDING_STRATEGIES and BINDING_STRATEGIES[api].kind == "decorator":
                self.record(mod, dec, api, {}, target.value, definition=fn)
        for call in mod.calls:
            if call in mod.decorators:
                continue
            func = call.func.value if isinstance(call.func, ast.Subscript) else call.func
            name = terminal(func)
            direct = span(call) in call_points
            explicit = {kw.arg: kw.value for kw in call.keywords if kw.arg in SLOTS}
            if not explicit and name not in METHODS and name not in FACTORIES:
                continue
            api = self.api(mod, func)
            owner = None
            if direct:
                slots = explicit
            elif api in BINDING_STRATEGIES:
                rule = BINDING_STRATEGIES[api]
                slots = tool_arguments(api, call)
                if rule.configured_object == "receiver" and isinstance(func, ast.Attribute):
                    owner = func.value
                    if rule.kind == "decorator" and call.args:
                        slots = {"function": call.args[0]}
            elif isinstance(func, ast.Attribute) and name in {"bind_tools", "bind_functions", "add_tool", "with_tools", "register_tool"}:
                slots = explicit
                if call.args:
                    slots = {"argument_0": call.args[0]}
                if name in {"register_tool", "add_tool"}:
                    owner = func.value
            elif name in FACTORIES or name in {"bind", "as_agent"}:
                slots = explicit
            else:
                continue
            if slots:
                self.record(mod, call, api or name, slots, owner, direct)

    def configured(self, mod, expr, depth=0):
        if depth > 10:
            return
        other, value, trail = self.resolve(mod, expr)
        if isinstance(value, ast.BinOp) and isinstance(value.op, ast.BitOr):
            for part in (value.left, value.right):
                for key, chain in self.configured(other, part, depth + 1):
                    yield key, trail + chain
        elif isinstance(value, ast.Call):
            key = (other.path, *span(value))
            if key in self.bindings:
                yield key, trail
            for registration in self.owners.get(key, []):
                if registration[0] == mod.path and registration[1:3] < point(expr):
                    yield registration, trail

    def link(self, mod, call):
        direct = (mod.path, *span(call))
        if any(kw.arg in SLOTS for kw in call.keywords):
            return [(direct, ())] if direct in self.bindings else []
        if not isinstance(call.func, ast.Attribute):
            return []
        receiver = call.func.value
        if terminal(receiver) == "Runner" or self.api(mod, receiver) == "agents.Runner":
            receiver = next((kw.value for kw in call.keywords if kw.arg == "starting_agent"),
                            call.args[0] if call.args else None)
        return list(self.configured(mod, receiver))


def init_pool(manifest_hashes):
    global hashes
    hashes = manifest_hashes
    warnings.simplefilter("ignore", SyntaxWarning)


def scan_snapshot(repo, calls, analyzer, *, search_all=False):
    root = paths.REPOS_DIR / repo_slug(repo["repo"])
    files = dict(python_blobs(root, repo["revision"]))
    by_path = defaultdict(list)
    for row in calls:
        by_path[row["rel_path"]].append(row)
    # Look for explicit binding forms even outside the saved invocation files.
    # Read known definition files as well, including keyword-free decorators.
    selected = set(by_path) | {fn["path"] for fn in repo.get("candidates", [])}
    if search_all or repo.get("candidates"):
        patterns = [arg for term in SEARCH_TERMS for arg in ("-e", term)]
        proc = subprocess.run(["git", "-C", str(root), "grep", "--no-textconv", "-l", "-z",
                               "-F", *patterns, repo["revision"], "--", "*.py"], capture_output=True)
        if proc.returncode not in (0, 1):
            raise RuntimeError(proc.stderr)
        selected.update(os.fsdecode(item.split(b":", 1)[1]) for item in proc.stdout.split(b"\0") if item)
    result = {}
    with subprocess.Popen(["git", "-C", str(root), "cat-file", "--batch"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as batch:
        @lru_cache(maxsize=2)
        def read(path):
            oid = files[path]
            batch.stdin.write(oid + b"\n")
            batch.stdin.flush()
            header = batch.stdout.readline().split()
            if len(header) != 3 or header[:2] != [oid, b"blob"]:
                raise ValueError(f"Invalid blob for {path}")
            data = batch.stdout.read(int(header[2]))
            if batch.stdout.read(1) != b"\n":
                raise ValueError(f"Incomplete blob for {path}")
            return data

        trace = analyzer(repo, files, read)
        trace.python_files = len(files)
        trace.screened_files = 0
        verified = defaultdict(dict)
        try:
            for path in sorted(selected & files.keys()):
                if path not in by_path and not BINDING_PATTERN.search(read(path)):
                    continue
                trace.screened_files += 1
                mod = trace.load(path)
                if mod is None:
                    continue
                if path in by_path:
                    raw = read(path)
                    expected = hashes.get(f"{repo_slug(repo['repo'])}/{path}")
                    normalized = raw.replace(b"\r\n", b"\n")
                    if expected in {digest(raw), digest(normalized), digest(normalized.replace(b"\n", b"\r\n"))}:
                        for row in by_path[path]:
                            loc = int(row["call_line"]), int(row["call_col"])
                            candidates = [n for n in mod.calls if point(n) == loc and
                                          terminal(n.func) == row["pattern"].split(".")[-1]]
                            if len(candidates) == 1:
                                verified[path][span(candidates[0])] = row["call_id"]
                trace.scan(mod, verified.get(path, {}))
            for path, sites in verified.items():
                mod = trace.load(path)
                for call in mod.calls:
                    cid = sites.get(span(call))
                    if cid and cid not in result:
                        result[cid] = trace.link(mod, call)
        finally:
            batch.stdin.close()
            trace.load.cache_clear()
    if batch.returncode:
        raise RuntimeError(f"Git batch failed in {root}")
    return trace, result


def scan_repository(repo, calls):
    trace, result = scan_snapshot(repo, calls, Trace)
    return summarize(repo, calls, trace, result)

def summarize(repo, calls, trace, result):
    keys = sorted(trace.bindings)
    numbers = {key: i for i, key in enumerate(keys)}
    bindings = [trace.bindings[k] for k in keys]
    statuses = ["no_binding_found"] * len(repo["candidates"])
    exposed = set()
    for binding in bindings:
        for index in binding["tools"]:
            statuses[index] = "binding_only"
    sites = []
    for row in calls:
        cid = row["call_id"]
        evidence = []
        for key, chain in result.get(cid, []):
            binding = trace.bindings[key]
            evidence.append(dict(binding=numbers[key], receiver_trace=chain))
            for index in binding["tools"]:
                statuses[index] = "call_link"
                exposed.add((cid, index))
        sites.append(dict(call_id=cid, method=row["enclosing_qname"], framework=row["framework"],
                          verified=cid in result,
                          bindings=evidence))
    definitions = [
        dict(path=fn["path"], line=fn["line"], qname=fn["qname"], code_kind=fn["code_kind"],
             status=status, dictionary=any(d["dictionary"] for d in fn["decorators"]))
        for fn, status in zip(repo["candidates"], statuses, strict=True)
    ]
    return dict(repo=repo["repo"], revision=repo["revision"], definitions=definitions,
                bindings=bindings, calls=sites, parse_failures=trace.skipped,
                distinct_call_tool_pairs=len(exposed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output path")
    repos = json.loads(INVENTORY.read_bytes())["repositories"]
    by_repo = defaultdict(list)
    with FRAME.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            by_repo[row["repo"]].append(row)
    if not by_repo.keys() <= {repo["repo"] for repo in repos}:
        raise ValueError("Missing repositories in decorator inventory")
    hashes = source_hashes(MANIFEST)
    results = []
    with warnings.catch_warnings(), ProcessPoolExecutor(max_workers=4, initializer=init_pool, initargs=(hashes,)) as pool:
        warnings.simplefilter("ignore", SyntaxWarning)
        jobs = [pool.submit(scan_repository, repo, by_repo[repo["repo"]]) for repo in repos]
        for i, job in enumerate(jobs, 1):
            results.append(job.result())
            if i % 40 == 0:
                print(f"{i}/{len(repos)} repositories", flush=True)
    counts = Counter(fn["status"] for repo in results for fn in repo["definitions"])
    for repo in results:
        counts["call_tool_pairs"] += repo["distinct_call_tool_pairs"]
        counts["parse_failures"] += len(repo["parse_failures"])
        counts["bindings_with_definitions"] += sum(bool(b["tools"]) for b in repo["bindings"])
        counts["unresolved_collections"] += sum(bool(b["unresolved_slots"]) for b in repo["bindings"])
        for call in repo["calls"]:
            counts["verified_calls"] += call["verified"]
            counts["linked_calls"] += any(repo["bindings"][e["binding"]]["tools"] for e in call["bindings"])
    report = dict(counts=counts, evidence_format={
        "definitions": "Repository-local list in decorator inventory order. A link is a static candidate.",
        "bindings": "Each tools key indexes definitions. Documented indicates an API dictionary match.",
        "calls": "Each binding index references this repository's bindings. Empty or unresolved slots may remain.",
        "trace": "Each step is [repository-relative path, original line, conditional flag].",
    }, inputs={p.name: digest(p.read_bytes()) for p in
                  (INVENTORY, FRAME, MANIFEST, Path(__file__), Path(__file__).with_name("tool_binding_strategies.py"))},
                  repositories=results)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, separators=(",", ":"))
        stream.write("\n")
    print(dict(counts))


if __name__ == "__main__":
    main()
