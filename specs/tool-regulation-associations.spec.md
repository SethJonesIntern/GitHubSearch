# Bounded tool-regulation association sidecar

## Scope and ownership

Add one stdlib-only module, `pipeline/tool_regulation_associations.py`, and one
synthetic unittest module, `pipeline/test_tool_regulation_associations.py`.
Coder owns only the implementation; blind tester owns only the test module.
Root owns docs/CI/Git and execution. No dependency on unmerged PR #21, corpus-wide
run, registry/detector edit, CSV write, data reclassification, or prevalence claim.
The sidecar supplies review annotations, never automatic exclusions. Unknown is
not evidence of an LLM call or absence of a tool. Target about 350 implementation
lines and 20 useful tests; prefer bounded supported syntax over general analysis.

## Public API

```python
def analyze_call(source: bytes, *, repo: str, rel_path: str,
                 call_line: int, call_col: int,
                 saved_enclosing_qname: str = "") -> dict: ...
def run_audit(frame_csv: Path, repos_dir: Path, output: Path, *,
              limit_repos: int | None = None) -> dict: ...
def main(argv: list[str] | None = None) -> int: ...
```

`analyze_call` parses bytes as Python source, without importing or executing it.
It matches an `ast.Call` by exact 1-based line and 0-based UTF-8 byte column;
no substring/nearest-line/expression relocation fallback. Syntax/encoding errors
return an unresolved record, not exceptions. Invalid coordinates/repo/path inputs
raise ValueError. Ignore calls wholly outside the matched coordinate.
If multiple ast.Call nodes share the exact coordinate (for example chained
`factory().invoke(x)`), do not choose arbitrarily: return source_match=call_not_found,
reason `ambiguous_call_coordinate`, owner=null, owner_context=unresolved and role
unknown, with expression=null.

Every returned record has:

```json
{"repo":"owner/repo","rel_path":"app.py","call_line":3,"call_col":4,
 "source_sha256":"RAW_BYTE_SHA256","source_match":"exact",
 "expression":"AST_UNPARSE_OF_MATCHED_CALL","saved_enclosing_qname":"...",
 "owner":null,"owner_context":"module","owner_comparison":"unavailable",
 "invocation_role":"unknown","reasons":[],"evidence":[]}
```

source_match is exact/call_not_found/parse_error. Unmatched/parse-error records
have expression=null, owner=null, role unknown and a reason. Evidence items have
`kind`, `line`, `expression`. Exact source matches alone do not establish an LLM.

## AST ownership

For a matched call within a function body, owner is
`{"qname":"Class.outer.inner","line":DEF_LINE,"end_line":END_LINE}`.
qname is lexical class/function names joined with dots, with no file/repo prefix.
Async functions behave identically; nested function body calls belong only to the
innermost function, including nested callbacks. Distinct definitions with the same
qname remain distinguishable by line/end_line. Calls in any decorator, parameter
default, signature annotation, class base/decorator, class body or lambda body have
owner=null, even if lexically inside an outer function: this conservative audit
does not assign definition/setup expressions to a production method body.
Calls in comprehensions in an ordinary method body retain that method owner.
owner_context explicitly records body/definition_time/class_body/lambda/module;
unmatched/parse-error/missing-source records use unresolved. Traverse AST
ancestry rather than line ranges, including same-line signatures and lambdas.

owner_comparison is match/mismatch/unavailable. Compare a nonempty saved name to
the computed lexical qname by exact equality OR suffix `.` + qname (saved frames
often have module/repo prefixes). No owner or empty saved name means unavailable.
Mismatch flags review only. Never rewrite the saved enclosing_qname.

## Bounded registered-tool dispatch identification

Only emit invocation_role=`registered_tool_execution` for `.invoke`/`.ainvoke`
on one of these source-proven receivers:

1. A module-level function decorated by a verified module-level
   `from langchain_core.tools import tool` import (including `as` alias).
   Decorator may be `@tool` or `@tool("explicit_name")`. Unknown/local decorators
   with the same spelling do not qualify. Decorated async functions qualify.
2. A subscript of a local map constructed before the matched call as
   `{item.name: item for item in TOOLS}`, where TOOLS is a module-level literal
   list/tuple containing only such decorated function names. Generator target
   spelling and collection/map names are arbitrary. No comprehension filters,
   extra generators, spreads, factory calls, mixed/dynamic items or empty lists.

This deliberately recognizes the inspected `tools[tool_name].invoke(call["args"])`
case, without treating `llm.invoke`, model.bind_tools(...).invoke, similarly named
maps, an unverified @tool, or a mixed registry as known tool execution.

Imports, decorated names and registries require unambiguous single bindings;
reject redefinitions, assignments/deletions or function-parameter shadows. A map
assignment must be an unconditional top-level statement in the owning function
before the call (the call may be inside its loop/conditional). Reject map
rebinding/deletion, indexed/attribute mutation, mutator method calls, or passing
the map as an argument before dispatch. Conservatively reject any explicit
registry reassignment/deletion/indexed mutation/mutator anywhere in source.
Readonly map uses also include the RHS of a simple single `in`/`not in`
membership comparison (`tool_name not in tools`), with exactly one operator and
one comparator. Chained comparisons and other map comparisons remain unsupported.
The sole readonly map-argument exception is a literal string's `.join(map)`
with that map as its only positional argument and no keywords, such as
`", ".join(tools)` in the inspected unknown-name corrective branch. Arbitrary
functions or nonliteral receivers named join remain escapes and yield unknown.
Reject map mutations anywhere in the owning function, including those textually
after dispatch: a loop may carry the changed map into its next iteration. This
conservative whole-function rule requires no control-flow proof.
Reject arbitrary registry escape to calls; the specific registration expression
`.bind_tools(TOOLS)` may be retained as a bounded syntactic registration use.
Aliases, class fields, closure resolution, imported registries and cross-file
tracking are unsupported and return unknown. Do not infer runtime immutability
or semantic tool suitability from this static construction evidence.

Positive evidence includes the verified import, decorated definition, registry
assignment and map assignment as applicable, with source line and unparsed text.
All other matched calls have role unknown and an explanatory reason, never role
`llm` or an automatic filter decision.

## Fresh JSON-only runner

CLI: `python -B -m pipeline.tool_regulation_associations --frame-csv CSV
--repos-dir DIR --output NEW_DIR [--limit-repos N]`.
All three paths are required; limit is a positive integer, default all rows.
Defaults do not launch the historical pipeline. Require an existing repos root.
Reject any existing output (including symlinks) before reading inputs; fresh
directory creation uses exclusive semantics only after successful input loading.
Fatal input/IO errors print readable stderr and main returns 1; argparse errors
raise SystemExit(2); success returns 0 and prints a compact JSON summary.

Frame CSV is UTF-8 with optional BOM and requires call_id,repo,rel_path,code_kind,
call_line,enclosing_qname. Preserve kinds exactly (production/test/test_support).
call_id is `<repo_slug>/<rel_path>::<line>::<column>`; slug replaces `/` with `_`.
Optional call_col must agree with the ID. Require nonempty unique IDs, exact
ID/path/repo/line consistency, line>=1, column>=0, known kind and safe paths:
repo must be exactly two nonempty [A-Za-z0-9_.-]+ segments, neither . nor ..;
rel_path is relative POSIX, with no empty/dot/dotdot components, backslash,
colon, control characters or leading slash. Reject source symlinks escaping the
resolved repos root; represent unreadable/missing files as source_unresolved rows.
Do not follow source outside its selected repo root. Do not modify any input.

Validate the full frame before selecting first N ascending repo names; retain all
rows for selected repos. Empty valid frame is supported. Output only
`associations.json` (array with original call_id/code_kind added to each API
record), `summary.json`, `manifest.json`. Missing source records have
source_match=source_unresolved, source_sha256=null, expression=null, owner=null,
owner_comparison=unavailable, role unknown and an IO reason.

Summary has total_calls, roles (nonzero role->count), owner_mismatches,
source_matches (nonzero state->count), and selection:
`{"limit_repos":null,"selected_repos":[],"subset":false,"full_calls":0}`.
subset compares selected versus full repo sets. No percentages or guardrail labels.
Manifest has schema_version=1, frame_sha256, source_files (repo,rel_path,sha256
for each successfully read distinct source), output_sha256 for the two outputs,
and limitations explaining bounded static review/no count changes. Recheck frame
and successfully read source hashes before writing; changed/missing inputs fail
with a readable error mentioning changed. Existing/historical artifacts stay intact.

## Verification

About 20 focused synthetic tests should cover exact coordinate matching (including
multiple calls on one line), nested and async ownership, setup/lambda/class
boundaries, saved-name comparison, verified import/decorator aliases, registered
map dispatch, llm/mixed/shadowed/mutated/rebound map counterexamples, fresh-output
refusal, unsafe/mismatching/duplicate frame IDs, missing/parse-error source,
subset/empty inputs and byte/hash preservation. No application/model/tool is run.
Root additionally inspects the original two source counterexamples read-only, with
a tiny fresh JSON sidecar outside tracked data, and runs relevant existing checks.
