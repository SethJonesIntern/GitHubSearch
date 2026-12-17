"""Report pre-call action matches and the subset with an explicit payload link."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from pipeline import paths
from pipeline.input_slice_conditions import FRAME, MANIFEST
from pipeline.response_guardrail_slices import _rows, _safe_source
from pipeline.slice_guardrail_detector import source_hashes

BASE = FRAME.parent.parent
SCREEN = BASE / "2026-12-14-input-slice-decisions-v1.json"
RECOVERY = BASE / "2026-12-14-slice-coverage-recovery-v1.json"
ACTIONS = {"early_exit", "conditional_reassignment"}
PAYLOAD = {"prompt", "prompts", "messages", "message", "input", "inputs", "query", "question",
           "user_message", "user_input", "user_prompt", "system_prompt", "text", "content", "task"}
POSITIONAL = {"invoke", "ainvoke", "stream", "astream", "run", "arun", "generate", "agenerate",
              "kickoff", "kickoff_async", "batch", "abatch"}


def carried(expr, name):
    """Recognize value-preserving packaging, without inferring arbitrary function semantics."""
    if isinstance(expr, ast.Name):
        return expr.id == name
    if isinstance(expr, (ast.Tuple, ast.List)):
        return any(carried(e, name) for e in expr.elts)
    if isinstance(expr, ast.Dict):
        return any(isinstance(k, ast.Constant) and k.value in PAYLOAD and carried(v, name)
                   for k, v in zip(expr.keys, expr.values))
    if isinstance(expr, ast.JoinedStr):
        return any(isinstance(e, ast.FormattedValue) and carried(e.value, name) for e in expr.values)
    return False


def slots(call, name, terminal):
    result = [kw.arg for kw in call.keywords if kw.arg in PAYLOAD and carried(kw.value, name)]
    if terminal in POSITIONAL and call.args and carried(call.args[0], name):
        if (isinstance(call.args[0], ast.Dict) or name in PAYLOAD
                or name.endswith(("_prompt", "_query", "_messages", "_question", "_text"))):
            result.append("positional_0")
    return result


def payload_match(call, terminal, root, event, assignments):
    if root["role"] != "argument":
        return []
    labels = slots(call, root["variable"], terminal)
    if not labels:
        return []
    for link in event["path"]:
        matches = assignments.get((link["assignment"], link["variable"]), [])
        if len(matches) != 1 or not carried(matches[0], link["upstream"]):
            return []
    return labels


def report():
    frame = list(_rows(FRAME, ["call_id", "repo", "rel_path"]))
    found = defaultdict(list)
    screen = json.loads(SCREEN.read_bytes())
    recovery = json.loads(RECOVERY.read_bytes())
    for cid, roots in screen["findings"].items():
        for root in roots:
            for event in root["evidence"]:
                if event["kind"] in ACTIONS:
                    found[cid].append(("slice_screen", root, event))
    for cid, old in recovery["records"].items():
        for root in old.get("input", {}).get("roots", []):
            for event in root["evidence"]:
                if event["kind"] in ACTIONS:
                    role = "receiver" if all(s.startswith("receiver") for s in root["slots"]) else "argument"
                    found[cid].append(("binding_recovery", {**root, "role": role}, event))
    ids = {r["call_id"] for r in frame}
    if len(ids) != len(frame) or not found.keys() <= ids:
        raise ValueError("Call inventory and evidence IDs disagree")
    by_file = defaultdict(list)
    for row in frame:
        if row["call_id"] in found:
            by_file[row["repo"], row["rel_path"]].append(row)
    matches = defaultdict(list)
    hashes = source_hashes(MANIFEST)
    for (repo, rel), rows in by_file.items():
        slug = repo.replace("/", "_")
        path = _safe_source(paths.REPOS_DIR, dict(repo_slug=slug, repo=repo, rel_path=rel))
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != hashes.get(f"{slug}/{rel}"):
            raise ValueError(f"Source mismatch: {path}")
        calls, assignments = defaultdict(list), defaultdict(list)
        for n in ast.walk(ast.parse(source)):
            if isinstance(n, ast.Call):
                calls[n.lineno, n.col_offset, getattr(n.func, "attr", getattr(n.func, "id", ""))].append(n)
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                assignments[n.lineno, n.targets[0].id].append(n.value)
        for row in rows:
            cid = row["call_id"]
            terminal = row["pattern"].rsplit(".", 1)[-1]
            call, = calls[int(row["call_line"]), int(row["call_col"]), terminal]
            for run, root, event in found[cid]:
                payload = payload_match(call, terminal, root, event, assignments)
                matches[cid].append(dict(run=run, root_variable=root["variable"], root_slice=root["slice_id"],
                                         role=root["role"], payload_slots=payload, **event))
    rows = []
    categories = Counter()
    for row in frame:
        cid = row["call_id"]
        evidence = matches.get(cid, [])
        hits = [e for e in evidence if e["payload_slots"]]
        categories.update(sorted({e["kind"] for e in hits}))
        rows.append(dict(call_id=cid, label="Found" if hits else "Not Found", broad_action_match=bool(evidence),
                         evidence=evidence))
    return dict(counts=dict(Counter(r["label"] for r in rows)), broad_action_sites=len(found),
                sites_by_payload_action=dict(categories), calls=rows,
                sha256={str(p.relative_to(paths.REPO_ROOT).as_posix()): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (FRAME, SCREEN, RECOVERY, MANIFEST)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    target = parser.parse_args().output
    result = report()
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result["counts"], result["sites_by_payload_action"])
