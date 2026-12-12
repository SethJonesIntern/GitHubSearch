"""Screen repositories for test Python LOC strictly above 25% of production LOC.

By default, screen the study's observed applications at their local clone HEADs.
Pass repository names to check a subset, or --local PATH to check any Git clone.
Print JSON to stdout. This command does not update the population or audit sheet.
"""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json
import os
from pathlib import Path
import subprocess
import tokenize

from pipeline import paths
from pipeline.engines import repo_slug
from pipeline.slice_index import file_kind


NON_CODE_TOKENS = {
    tokenize.COMMENT, tokenize.ENCODING, tokenize.ENDMARKER, tokenize.INDENT,
    tokenize.DEDENT, tokenize.NEWLINE, tokenize.NL,
}


def code_lines(source: bytes) -> int:
    """Count physical lines with Python tokens, including nonblank string lines."""
    encoding, _ = tokenize.detect_encoding(io.BytesIO(source).readline)
    rows = set()
    with io.TextIOWrapper(io.BytesIO(source), encoding=encoding) as stream:
        lines = stream.readlines()
        stream.seek(0)
        for token in tokenize.generate_tokens(stream.readline):
            if token.type == tokenize.ERRORTOKEN and token.string.strip():
                raise ValueError(f"invalid token on line {token.start[0]}")
            if token.type not in NON_CODE_TOKENS:
                last_row = token.end[0] - (token.end[1] == 0)
                for row in range(token.start[0], last_row + 1):
                    if lines[row - 1].strip():
                        rows.add(row)
    return len(rows)


def git(root: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True,
    ).stdout


def python_blobs(root: Path, revision: str) -> list[tuple[str, bytes]]:
    entries = []
    for record in git(root, "ls-tree", "-rz", revision).split(b"\0"):
        if not record:
            continue
        metadata, raw_path = record.split(b"\t", 1)
        mode, _, oid = metadata.split()
        if mode in {b"100644", b"100755"} and raw_path.endswith(b".py"):
            entries.append((os.fsdecode(raw_path), oid))
    return entries


def check_repo(name: str, root: Path) -> dict:
    result = {"repo": name, "revision": None, "status": "unresolved",
              "test_loc": None, "production_loc": None, "test_to_production": None}
    try:
        git_root = Path(os.fsdecode(git(root, "rev-parse", "--show-toplevel").rstrip(b"\r\n")))
        if git_root.resolve() != root.resolve():
            raise ValueError("expected the root of a Git checkout")
        revision = git(root, "rev-parse", "--verify", "HEAD").strip().decode("ascii")
        result["revision"] = revision
        entries = python_blobs(root, revision)
        counts = Counter()
        with subprocess.Popen(
            ["git", "-C", str(root), "cat-file", "--batch"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        ) as batch:
            try:
                for rel_path, oid in entries:
                    batch.stdin.write(oid + b"\n")
                    batch.stdin.flush()
                    header = batch.stdout.readline().split()
                    if len(header) != 3 or header[:2] != [oid, b"blob"]:
                        raise ValueError(f"cannot read committed blob for {rel_path}")
                    size = int(header[2])
                    source = batch.stdout.read(size)
                    if len(source) != size or batch.stdout.read(1) != b"\n":
                        raise ValueError(f"incomplete committed blob for {rel_path}")
                    try:
                        counts[file_kind(rel_path)] += code_lines(source)
                    except (SyntaxError, UnicodeError, ValueError, tokenize.TokenError) as exc:
                        raise ValueError(f"{rel_path}: {exc}") from exc
            finally:
                batch.stdin.close()
                batch.stdout.close()
        if batch.returncode:
            raise ValueError(f"git cat-file exited with code {batch.returncode}")
    except subprocess.CalledProcessError as exc:
        result["reason"] = exc.stderr.decode(errors="replace").strip()
        return result
    except (OSError, ValueError) as exc:
        result["reason"] = str(exc)
        return result

    test_loc = counts["test"] + counts["test_support"]
    production_loc = counts["production"]
    result.update(test_loc=test_loc, production_loc=production_loc)
    if production_loc:
        result.update(test_to_production=test_loc / production_loc,
                      status="pass" if 4 * test_loc > production_loc else "fail")
    else:
        result["reason"] = "no production Python LOC"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repos", nargs="*", metavar="OWNER/REPO", help="observed apps to screen")
    parser.add_argument("--repos-dir", type=Path, default=paths.REPOS_DIR)
    parser.add_argument("--local", type=Path, action="append", metavar="PATH",
                        help="screen a local Git checkout instead of the study population")
    args = parser.parse_args()
    if args.local:
        if args.repos:
            parser.error("use --local or observed application names")
        repos = [(str(root.resolve()), root.resolve()) for root in args.local]
    else:
        from Applications.make_figures import POP

        unknown = set(args.repos) - POP
        if unknown:
            parser.error(f"applications outside the observed population: {', '.join(sorted(unknown))}")
        repos = [(name, args.repos_dir / repo_slug(name)) for name in sorted(set(args.repos) or POP)]

    results = [check_repo(name, root) for name, root in repos]
    totals = Counter(result["status"] for result in results)
    print(json.dumps({
        "criterion": "test_loc / production_loc > 0.25",
        "scope": "tracked regular .py files at local Git HEAD",
        "summary": {status: totals[status] for status in ("pass", "fail", "unresolved")},
        "repositories": results,
    }, indent=2))


if __name__ == "__main__":
    main()
