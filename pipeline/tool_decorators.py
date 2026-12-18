"""Inventory candidate tool declarations in frozen retained Python sources."""
import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tokenize
import warnings

from pipeline import paths
from pipeline.engines import repo_slug
from pipeline.repo_test_ratio import python_blobs
from pipeline.slice_index import code_kind

DECISIONS = paths.ARTIFACTS_DIR / "test_code_ratio/2026-12-12-observed-decisions-v1/report.json"
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
BASE_DECORATOR_NAMES = frozenset((
    "tool", "Tool", "langchain_tool", "structured_tool", "StructuredTool",
    "BaseTool", "function_tool", "FunctionTool",
))
# A spelling is a discovery rule; the module names document known origins.
# Same-named local decorators still require source review.
DECLARATION_DECORATORS = {
    "kernel_function": ("semantic_kernel.functions", "semantic_kernel.functions.kernel_function_decorator"),
    "ai_function": ("agent_framework",),
    "tool_plain": ("pydantic_ai.Agent",),
    # This spelling is a declaration lead even when it configures display metadata.
    "register_tool": (),
}
DICTIONARY_NAMES = BASE_DECORATOR_NAMES.union(DECLARATION_DECORATORS)


def declarations(source, path):
    encoding, _ = tokenize.detect_encoding(io.BytesIO(source).readline)
    tree = ast.parse(source.decode(encoding))
    # Same-file imports supply review leads even when lexical resolution is ambiguous.
    aliases = defaultdict(set)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for item in node.names:
                if (item.asname and "tool" in item.name.lower()) or item.name in DECLARATION_DECORATORS:
                    module = node.module + "." if node.module else ""
                    aliases[item.asname or item.name].add("." * node.level + module + item.name)

    def visit(node, parents):
        if isinstance(node, SCOPES):
            parents = (*parents, node.name)
            if not isinstance(node, ast.ClassDef):
                matches = []
                for decorator in node.decorator_list:
                    target = decorator.func if isinstance(decorator, ast.Call) else decorator
                    name = getattr(target, "id", None) or getattr(target, "attr", "")
                    imported = sorted(aliases.get(name, ())) if isinstance(target, ast.Name) else []
                    if "tool" in name.lower() or name in DECLARATION_DECORATORS or imported:
                        matches.append(dict(line=decorator.lineno, callable=ast.unparse(target),
                                            name=name, keyword="tool" in name.lower(),
                                            dictionary=name in DICTIONARY_NAMES,
                                            possible_imports=imported))
                if matches:
                    qname = ".".join(parents)
                    yield dict(path=path, qname=qname, line=node.lineno, end=node.end_lineno,
                               code_kind=code_kind(path, qname), decorators=matches)
        for child in ast.iter_child_nodes(node):
            yield from visit(child, parents)

    return list(visit(tree, ()))


def scan_repo(row):
    repo, revision = row["repo"], row["revision"]
    root = paths.REPOS_DIR / repo_slug(repo)
    if not revision or not (root / ".git").exists():
        raise ValueError(f"Missing frozen snapshot for {repo}")
    entries = python_blobs(root, revision)
    terms = ["tool", *(name for name in DECLARATION_DECORATORS if "tool" not in name)]
    patterns = [arg for term in terms for arg in ("-e", term)]
    result = subprocess.run(
        ["git", "-C", str(root), "grep", "--no-textconv", "-F", "-i", "-l", "-z",
         *patterns, revision, "--", "*.py"], capture_output=True,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(f"{repo}: {os.fsdecode(result.stderr)}")
    files = {os.fsdecode(record.split(b":", 1)[1]) for record in result.stdout.split(b"\0") if record}
    candidates, skipped = [], []
    with subprocess.Popen(["git", "-C", str(root), "cat-file", "--batch"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as batch:
        try:
            for path, oid in entries:
                if path not in files:
                    continue
                batch.stdin.write(oid + b"\n")
                batch.stdin.flush()
                header = batch.stdout.readline().split()
                if len(header) != 3 or header[:2] != [oid, b"blob"]:
                    raise ValueError(f"Invalid Git blob for {repo}/{path}")
                data = batch.stdout.read(int(header[2]))
                if batch.stdout.read(1) != b"\n":
                    raise ValueError(f"Incomplete Git blob for {repo}/{path}")
                try:
                    candidates.extend(declarations(data, path))
                except (SyntaxError, ValueError, UnicodeError, RecursionError) as exc:
                    skipped.append(dict(path=path, reason=str(exc)))
        finally:
            batch.stdin.close()
    if batch.returncode:
        raise RuntimeError(f"Git blob reader failed for {repo}")
    return dict(repo=repo, revision=revision, python_files=len(entries),
                keyword_files=sum(path in files for path, _ in entries),
                skipped=skipped, candidates=candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output path")
    raw = DECISIONS.read_bytes()
    retained = [row for row in json.loads(raw)["repositories"] if row["decision"] == "pass"]
    with warnings.catch_warnings(), ThreadPoolExecutor(max_workers=5) as pool:
        warnings.simplefilter("ignore", SyntaxWarning)
        repos = list(pool.map(scan_repo, retained))
    counts = Counter()
    for repo in repos:
        counts["repositories"] += 1
        counts["parse_skips"] += len(repo["skipped"])
        counts["candidate_repositories"] += bool(repo["candidates"])
        for fn in repo["candidates"]:
            keyword = any(d["keyword"] for d in fn["decorators"])
            dictionary = any(d["dictionary"] for d in fn["decorators"])
            counts["keyword_definitions"] += keyword
            counts["dictionary_definitions"] += dictionary
            counts["keyword_only_definitions"] += keyword and not dictionary
            if not (keyword or dictionary):
                counts["alias_only_leads"] += 1
    report = dict(decisions_sha256=hashlib.sha256(raw).hexdigest(), counts=counts, repositories=repos)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, separators=(",", ":"))
        output.write("\n")
    print(dict(counts))


if __name__ == "__main__":
    main()
