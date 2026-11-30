# Tool analysis as an opt-in pipeline stage

## Boundary and ownership

Integrate the existing source-only tool audit into the main-based pipeline. Preserve
the canonical `Applications.make_figures.POP/CALLS` scope, code-kind frame, existing
AST association behavior and historical artifacts. No application/model execution,
CSV writes, invocation-registry changes, data regeneration or new prevalence claims.
The next research examination is tool-choice and tool-return regulation; implementing
that examination or assigning guardrail labels is outside this change.

- Coder: `pipeline/tool_availability_audit.py`, `pipeline/run.py`,
  `pipeline/paths.py`, `pipeline/verify_tool_availability_audit.mjs` only.
- Blind tester: new `pipeline/test_tool_pipeline_integration.py` and
  `pipeline/test_verify_tool_availability_audit.mjs` only.
- Root: documentation, CI, Git/PR work, checks and fresh diagnostic outputs.
  Do not expand AGENTS.md/CLAUDE.md or commit the local 128 MB calls output.

## Python public API and frame input

Use stdlib for the new loading/integration logic; canonical population loading may
lazily use the existing analysis dependencies. Importing the module must not read data.

```python
def load_canonical_calls() -> tuple[list[dict], list[Path]]: ...
def load_call_frame(frame_csv: Path, canonical_calls: list[dict]) -> list[dict]: ...
def run_audit(output: Path, *, frame_csv: Path | None = None,
              repos_dir: Path | None = None,
              limit_repos: int | None = None) -> dict: ...
def main(argv: list[str] | None = None) -> int: ...
```

`load_canonical_calls` lazily imports the authoritative figure population and returns
its call records plus the actual existing input paths it consumed: raw calls, audit
sheet, batch progress, figure/analyze/cuts/registry code. No new scope implementation.
Tests may patch this function to return synthetic records and fixture input paths;
`run_audit` must not independently import the canonical population behind that patch.
The existing `Analyzer(repo_root)`, `Analyzer.load(path)`, `Source.calls` and
`Analyzer.analyze_call(source, ast_call)` interfaces remain unchanged.

Canonical rows require `call_id,repo,file,framework,pattern,call_line,call_col,
call_source`; `file` is `<repo_slug>/<repo-relative path>`. Extra fields are retained.
`repo` is exactly `owner/name`; repo_slug is repo.replace('/', '_') (one underscore,
not two). For example `owner/alpha`, `owner_alpha/app.py`, line 1, column 0 yield
`call_id="owner_alpha/app.py::1::0"`. Require that exact file::line::column identity;
line >= 1 and column >= 0. Optional frame repo_slug must agree. Owner/name and path
segments cannot be empty, `.` or `..`; reject backslashes, NUL, drive/absolute paths
and path traversal. rel_path is nonempty POSIX relative source path.
Frame CSV (UTF-8, optional BOM) requires `call_id,repo,rel_path,code_kind,framework,
pattern,call_line`. This accepts both tracked `slice_calls_by_call.csv` and the older
dated calls.csv without requiring a Joern run. Optional `call_col` must agree when
present; otherwise use the canonical column. Preserve frame code_kind exactly, with
allowed values `production`, `test`, `test_support`; do not reclassify source files.

`load_call_frame` returns canonical rows enriched with frame `rel_path`, `code_kind`
and normalized integer `call_line`/`call_col`. Require exact full call-ID/repo sets,
framework/pattern/line/column agreement and canonical file/rel_path agreement.
Reject duplicate canonical/frame IDs, conflicting identities, invalid coordinates,
unknown kinds, missing headers and unsafe rel_path/repo values with `ValueError`.
Errors must name the offending field or contain `frame` for set mismatch. Preserve
raw CSV bytes. No dated snapshot path is a default or an implicit dependency.
If a new analysis changes the canonical inventory, a stale saved frame must fail
these checks; do not silently join, regenerate or reinterpret the frame.

Add `TOOL_CALL_FRAME_CSV = ARTIFACTS_DIR / "slice_calls_by_call.csv"` and
`TOOL_ARTIFACTS_DIR = ARTIFACTS_DIR / "tool_parameters"` to pipeline.paths.
Defaults resolve from pipeline.paths at call time. `repos_dir` defaults to REPOS_DIR.
It must exist as a directory; otherwise fail with an actionable `FileNotFoundError`
mentioning `repos` before writing output. Individual absent/unparseable source files
remain source_unresolved records; they must not be called evidence of absent tools.

`run_audit` refuses any existing output path before loading frames or corpus data
(`FileExistsError`, message contains `exists`). Validate limit_repos > 0, otherwise
`ValueError` mentioning `limit`. Load/validate the complete frame before selecting
the first N repositories by ascending repo name; preserve all calls of each selected
repo. None selects all. Empty valid frames produce zero counts, not division errors.
Retain exact AST call matching, explicit relocation labels, association evidence and
all existing analysis statuses; no scope/status meanings change in this integration.
Hash actual inputs before analysis and recheck before writing; changed inputs fail
with `ValueError` containing `changed`. Only create the fresh output after analysis.

## CLI and output contract

`python -B -m pipeline.tool_availability_audit --output NEW_DIR
[--frame-csv CSV] [--repos-dir DIR] [--limit-repos N]` calls run_audit and returns 0
on success. Parser errors use SystemExit(2). Fatal input/IO/identity errors give a
readable stderr message and main returns 1 (including existing-output errors);
run_audit's direct API still raises the exceptions above. Do not silently regenerate
inputs or overwrite old output. The module entry point exits with main's return code.

Keep JSON filenames and existing call/configuration/association/tool-item schemas:
`calls.json` (array), `summary.json` (object), `tools.json` (array), `sources.json`
(array), `manifest.json` (object). Sources retain `repo,rel_path,status` and SHA256
for parsed files. Calls retain `call_id,repo,rel_path,code_kind,framework,call_line,
status,configurations`; source match/hash and object_association remain as before.
Tool inventory rows retain `kind,label,call_sites,production_calls,repos,example`.
`repos` is an array of distinct repository-name strings in ascending order, for
example `["owner/alpha", "owner/beta"]`; it is never an integer repository count.
`call_sites` and `production_calls` are integer counts. Preserve this historical
schema in positive fixtures and verifier checks, including inventory tampering cases.
Concrete fixture schema (additional provenance fields are permitted): a tool item
is `{"kind":"Name","label":"search","file":"app.py"}`; a configuration is
`{"route":"construction","parameter":"tools","collection":{"state":"nonempty",
"items":[ITEM],"reasons":[],"trace":[]},"trace":[],"configured_tool_choice":[]}`.
Collection state is one of nonempty/empty/none/unresolved. Empty/none use items=[];
unresolved may use items=[] and e.g. reasons=["dynamic_collection"]. The positive
fixture's example is `{"call_id":ID, ...ITEM}`. Inventory counts deduplicate each
(kind,label) per call. A source record is `{"repo":"owner/alpha","rel_path":"app.py",
"status":"parsed","sha256":SHA256_OF_RAW_SOURCE_BYTES}`; a missing source instead
has status="FileNotFoundError" and no sha256. Source failure statuses are retained.

Summary retains `all_calls`, `by_code_kind`, `source_matches` and limitations.
Each stats object retains `denominator_calls,denominator_repos,statuses,
identified_nonempty_calls,identified_nonempty_pct,identified_nonempty_repos,
status_repos,nonempty_or_unresolved_configuration_calls,
identified_list_size_distribution,positive_routes,positive_by_repo`.
Counts are distinct sites/repos; missing status keys mean zero. Add `selection`:
`{"subset": bool, "limit_repos": int|null, "selected_repos": [sorted names],
"full_call_count": int, "full_repo_count": int}`. Subset is true only when the
selected repo set differs from the full set, not merely when N was supplied.
statuses/status_repos/positive_routes/positive_by_repo are string->integer maps.
positive_routes counts a route at most once per positive call; positive_by_repo
counts positive calls per repo. identified_list_size_distribution maps JSON string
sizes to call counts, summing item entries over each positive call's configurations.
Each call has source_match; summary.source_matches is a string->integer counter of
those values (e.g. {"exact":1}). The verifier checks that counter as well.

Manifest schema_version is 2. Retain `inputs_sha256` and `outputs_sha256` maps.
Hash the actual frame, canonical loader inputs, audit and object-association modules;
no dates or hardcoded original-source manifest dependencies. Hash outputs except
manifest itself. Add `selection` identical to summary, `frame_csv` (input path),
and `repos_dir` (source root). Paths inside repository root use relative POSIX paths;
explicit external inputs/roots use absolute paths. These are source expressions and
file identities; do not resolve environment values or execute application imports.
The frame_csv path must have a matching entry in inputs_sha256. by_code_kind keys
are exactly the kinds present in calls.json (empty frame -> empty by_code_kind).

## Pipeline runner

Register `tools` after existing stages with command
`[PY, "-m", "pipeline.tool_availability_audit"]`, visibly labelled opt-in.
Preserve current default five-stage order: frameworks, applications,
framework_frequency, analysis, eval_frequency. Default execution and --from any
existing stage exclude tools. `--from tools` selects tools only. Explicit --stages
selection includes tools in registry order, without running unwanted stages.

Add `--tool-output PATH`, `--tool-frame-csv CSV`, `--tool-repos-dir DIR`; forward
only to tools as `--output`, `--frame-csv`, `--repos-dir` respectively. If tools is
selected, require tool-output before ANY subprocess, even --dry-run. `--list`
requires no output and starts nothing. `--smoke` adds `--limit-repos 2` for tools.
When analysis and tools are explicitly co-selected, add --keep-clones to analysis
so this read-only postprocessing retains its source inputs. Do not change the
behavior of analysis alone, slicing options or unrelated stages. Keep optional
`python -m pipeline run ...` and direct `python -m pipeline ...` entry behavior.
Make runner `main(argv: list[str] | None = None) -> None` accept explicit argv for
synthetic tests. Keep subprocess cwd=REPO_ROOT and existing failure-stop semantics.
--stages keeps argparse nargs='+' syntax. Missing/invalid runner flags raise
SystemExit(2); a failed subprocess keeps SystemExit with the existing readable
"Stage ... failed" message, which yields shell exit 1. Successful runner returns None.

## Independent Node verifier

Export without executing a CLI on import:

```javascript
export function verifyAudit(inputDir, {
  repoRoot = REPOSITORY_ROOT, reposDir = null, baselineManifest = null
} = {}) { /* returns fresh JSON-safe validation object; no writes */ }
export function main(argv = process.argv.slice(2)) { /* returns 0 success */ }
```

Use Node builtins only. CLI is `node pipeline/verify_tool_availability_audit.mjs
INPUT_DIR NEW_OUTPUT_DIR [--repo-root DIR] [--repos-dir DIR]
[--baseline-manifest FILE]`. On failure print an actionable error and exit nonzero.
verifyAudit throws Error for invalid data; main catches failures, prints stderr and
returns 1. The executable entry point uses main's return code; imports run no CLI.
Existing output refusal precedes validation (`exists` in message), and successful
CLI alone creates NEW_OUTPUT_DIR/validation.json. verifyAudit never creates output.
Unknown/missing flags fail; optional baseline is never loaded unless supplied.

For schema 2 require all five files and all four JSON output hash entries. Reject
unsafe output names (anything other than a plain basename), malformed SHA256 maps,
relative input paths escaping repoRoot, unsafe source repo/rel_path, and source
symlinks escaping the resolved repos root. Absolute manifest input paths are allowed
for explicitly external inputs and are read-only. Resolve relative inputs/frame/root
against repoRoot; reposDir option overrides manifest repos_dir. Verify every listed
input/output hash and every parsed source hash; missing files fail, not count as
negative evidence. The default root is derived from the verifier module location,
not process.cwd. An optional baseline contains inspected_sources path->hash entries;
compare matching normalized original paths, report matches/additional files, and
reject mismatches. Missing baseline metadata is not a default-run failure.
For portability, baseline paths containing `/repos/` match by the remaining
`<repo_slug>/<rel_path>` suffix; otherwise compare normalized absolute paths.

Parse frame CSV with quoted commas, doubled quotes, CRLF/LF, multiline quoted fields
and optional BOM; reject malformed quoting/duplicate headers/missing required fields.
Validate duplicate IDs and exact selected call ID/repo/path/kind/framework/line sets
against the frame and manifest selection; canonical full counts must match the full
frame. Require full selection when limit is null; when supplied, require first N
sorted frame repos. Verify summary.selection equals manifest.selection.

Recompute all_calls/by_code_kind call and repo denominators, nonzero status counts,
identified nonempty counts/percentages/repos, status repo counts, list-size
distribution and route/repo positive counts. Treat zero-omitted status keys as zero
but reject extraneous nonzero keys. Compare percentages within 1e-9; zero denominators
produce zero. Recompute tools.json label/kind counts, distinct repos and production
counts from positive calls, matching exactly; test helpers may use empty tools only
when no positive item exists. Reject duplicate inventory keys or unexplained items.
Count classifications must agree with configuration states: nonempty without any
unresolved -> identified_nonempty_collection; unresolved -> configured_collection_unresolved;
only empty/none configurations -> explicit_empty_or_none; source_unresolved and
no_identified_configuration require empty configurations. Never infer execution.

For pre-versioned historical manifests, retain hash/count/source validation without
a dated dependency; frame checks are marked unavailable unless frame_csv metadata
is present. Do not claim a legacy frame was checked. Existing historical files are
not rewritten. Version 2 requires complete metadata, so missing it is an error.

Return at least `verified:true,unique_calls,counts,linked_configuration_calls,
linked_configuration_repos,linked_configuration_pct,nonempty_collection_repos,
nonempty_collection_repo_pct,current_source_hashes_rechecked,source_failures,
frame_verified,subset,baseline_checked` plus audit manifest hash and interpretation.
No baseline gives baseline_checked=false; legacy without frame gives
frame_verified=false. Preserve old match/additional fields when baseline is supplied.
counts is a status->integer map; source_failures is an integer number of non-parsed
source records. With a supplied baseline, match/additional counters are named
original_source_hash_matches and additional_dependency_sources, respectively, and
baseline_manifest_sha256 records its bytes. Without a baseline these fields may be
omitted; do not claim source-baseline comparison occurred.

## Synthetic verification and non-goals

Python tests use patched load_canonical_calls and temporary CSV/source trees; no
pandas, corpus or LFS requirement for CI. Cover frame mismatches/duplicates/kinds,
default path selection, old-frame override, source missing states, fresh-output
refusal before reads, subset/empty frames and metadata/manifests. Runner tests patch
subprocess.run and assert opt-in/default/from/list/dry/smoke/argument forwarding.
Node fixtures independently construct small complete outputs/manifests/sources and
frame CSV; cover valid full/subset/empty results and adversarial hash/count/frame,
inventory/path/source changes, legacy behavior, optional baseline and no-overwrite.
Do not alter existing tests or use real models/clones. Root updates docs/CI to run
the new synthetic suites and documents source-preservation prerequisites. No gzip,
artifact bundling, tool taxonomy, guardrail analysis or full-corpus rerun is required.
