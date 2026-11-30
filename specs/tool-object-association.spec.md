# Backward object-construction and argument traces

## Purpose and boundary

Given a saved framework invocation, expose a source-backed backward trace to the
object construction and inspect its arguments. Example: `Runner.run(alias, q)`
-> `alias = agent` -> `agent = typing.cast(T, Agent(tools=[search]))` -> constructor
argument `tools=[search]`. An argument inspection describes source configuration;
it is not a runtime correctness guardrail, proof a model request occurred, or
proof a tool was selected/executed. Preserve the frozen scope, CSV bytes and all
historical artifacts. Do not change `Wrapper/FrameworkDict.py` or headline rates.

First delivery supports receiver calls, verified OpenAI Agents SDK runner agent
arguments, verified `typing.cast`, scoped aliases/attributes, and bounded simple
local/imported factory returns. Preserve existing constructor/binding behavior.
Decorator registration, arbitrary context managers, Crew/task composition,
framework defaults, MCP tool enumeration and exhaustive points-to analysis are
follow-on work. Unknown external tools must not erase a recovered construction.

## File ownership

- Planner: this specification only.
- Coder: new `pipeline/tool_object_association.py` and modifications to
  `pipeline/tool_availability_audit.py` only. No test-file ownership.
- Blind tester: new `pipeline/test_tool_object_association.py` only. Existing
  `pipeline/test_tool_availability_audit.py` and parameter tests remain unchanged.
- Root: orchestration, checks and any fresh diagnostic evidence. No repairs to
  implementation/tests in the main thread. No AGENTS.md/CLAUDE.md expansion.

## Public API

The new module has no import-time corpus reads, application imports or execution.
Use stdlib only and postpone annotations to avoid an import cycle.

```python
def trace_invocation(
    analyzer: "Analyzer", source: "Source", call: ast.Call
) -> dict: ...
```

`Analyzer`/`Source` are the existing types from `tool_availability_audit`.
`source` is the exact parsed source containing `call`; tests may construct it
through `Analyzer.load` with temporary source fixtures. Their existing fixture
setup contract (annotations supplied here for clarity, not new runtime behavior):

```python
from pipeline.tool_availability_audit import Analyzer, Source

class Analyzer:
    def __init__(self, repo_root: str | Path) -> None: ...
    def load(self, path: str | Path) -> Source | None: ...
    def analyze_call(self, src: Source, node: ast.Call) -> dict: ...

class Source:
    tree: ast.Module
    calls: list[ast.Call]
    path: Path
    repo_root: Path
    hash: str
```

Create a temporary directory as `repo_root`, write fixture files below it, create
`Analyzer(repo_root)`, then call `analyzer.load(absolute_fixture_path)`.
`load` reads/parses the file without importing/executing it and returns `None`
for missing/unparseable/outside-root paths. `source.tree` is the parsed module;
`source.calls` contains its `ast.Call` nodes, including nested scopes. Select the
intended call by its original `lineno`/`col_offset`, or by normalized expression
`ast.unparse(node)` when unique. Pass that exact AST node and its owning Source
to `trace_invocation`, or to `analyzer.analyze_call` for integration tests.
`source.path`/`repo_root` are Path objects and `source.hash` is the lowercase
SHA-256 of the original bytes. Tests need no internal binding/resolution APIs.

Return a fresh, JSON-safe dictionary, deterministically ordered, without mutating
ASTs or prior results:

```text
{
  "status": "resolved" | "unresolved" | "unsupported",
  "framework_status": "identified" | "unresolved",
  "framework": "agents" | "pydantic_ai" | null,
  "invocation": Evidence,
  "target_role": "receiver" | "runner_argument" | null,
  "target_expression": string | null,
  "construction": Evidence | null,
  "constructor_expression": string | null,
  "constructor_arguments": [Argument, ...],
  "configuration_steps": [ConfigurationStep, ...],
  "trace": [Evidence, ...],
  "reasons": [string, ...],
  "configurations": [existing_configuration_record, ...]
}
```

`status` describes construction resolution, independently of framework identity
and argument contents. `resolved` means one syntactic constructor was reached
without an ambiguous binding/unsupported edge. Bare `Agent(tools=[x])` may be
resolved while `framework_status` is unresolved. A qualified known SDK Agent with
`tools=dynamic` is resolved and framework-identified while its collection is
unresolved. An Agent with only `mcp_servers=[server]` is also a resolved framework
object: inspect that raw argument but do not invent the server's tools.
`constructor_expression` is normalized callee text (for example `Agent` or
`sdk.Agent`); `construction.expression` is the complete constructor call.
An unknown receiver expression gives `status="unresolved"`; a call without a
supported target role gives `status="unsupported"`. All fields above still
exist, with null construction and empty argument/configuration lists as needed.
SDK runner identity alone does not identify the framework of an unresolved agent
argument; framework identity is established from that object's construction.

`Evidence` contains `file` (repo-relative POSIX path), `line`, `col`, `end_line`,
`end_col` (original AST coordinates), `role`, `expression` (normalized AST text),
and `source_sha256` (original bytes). Roles include `invocation`, `target`,
`binding`, `cast`, `factory_call`, `factory_return`, `construction`,
`configuration`, and `argument`. `trace` runs backward from invocation to
construction, retains the intervening source edges, and does not multiply an
identical edge. Constructor and argument records must preserve original-source
locations, even when a factory argument's inspected value comes from its caller.

`Argument` has exactly these required fields (additional evidence is permitted):

```text
{
  "position": integer | null,
  "keyword": string | null,
  "expression": string,
  "evidence": Evidence,
  "inspection": "tool_collection" | "source_only",
  "value_state": "nonempty" | "empty" | "none" | "unresolved" | "not_inspected",
  "items": [existing_tool_item_record, ...],
  "reasons": [string, ...],
  "trace": [Evidence, ...]
}
```

Record every constructor positional and keyword argument. Normal positional
arguments have a zero-based `position` and null keyword; keyword arguments have
null position and their keyword. Use `keyword="*"`/`"**"` and null position for
argument unpacking. The existing tool-key set defines recognized tool keywords.
Inspect recognized tool arguments using the bounded collection resolver; all
other arguments are `source_only`, `not_inspected`, with empty items/reasons/trace.
For explicit resolvable `**{"tools": ...}`, retain the source-only unpack argument
and additionally expose an inspected argument with keyword `tools` and evidence
for its original value. Unsupported unpacking stays visible as source-only.
Literal empty/None is not proof of absent framework defaults.

`ConfigurationStep` is `{"kind": "binding", "evidence": Evidence,
"arguments": [Argument, ...]}` for supported `bind_tools`, `bind_functions` or
explicit `bind(tools=.../functions=...)` along the trace. For the positional
collection in the first two methods use `inspection="tool_collection"` while
retaining its real position. Continue to the underlying constructor rather than
mistaking `bind_tools` itself for that constructor. A later explicit binding's
tool configuration supersedes earlier configuration for the returned object;
the constructor's original arguments nevertheless remain available for inspection.
The existing `configurations` shape and collection states are retained for audit
integration; include the corresponding new, source-backed route/evidence.

## Resolution rules

1. Receiver calls use `call.func.value`, as before. Runner calls use the first
   positional argument or the explicit `starting_agent=` keyword, not `Runner`.
   If both are supplied, the first positional argument is starred, or the agent
   can only arrive through unresolved `**kwargs`, return unresolved with a reason
   and no inferred construction/configuration.
2. Runner role selection is driven by a declarative adapter table in the new
   module. It recognizes verified import paths `agents.Runner` and
   `agents.run.Runner`, with `run`, `run_sync`, `run_streamed` methods, including
   `from agents import Runner as R` and `import agents as sdk`. Do not activate
   merely because the terminal method is `run` or an object is named `Runner`.
   A local class/function, parameter or later reassignment shadows the import.
   Function-local shadows obey Python lexical scope, not latest textual token.
   A repository-local `agents.py`/`agents/__init__.py` that would shadow the
   external SDK makes that import unresolved for this adapter.
3. Resolve assignments and aliases with lexical scope and object binding identity.
   Do not carry a former object's constructor through a reassignment, conflate
   distinct instances stored in different fields, or resolve a shadowing function
   parameter against an outer name. Existing single stable `__init__` fields may
   be traced, but competing writes remain unresolved. Module-level runtime
   rebinding remains conservative. A conditional definition can be resolved only
   when an earlier definition dominates the later use in the same supported arm;
   unsupported branch/loop/exception merges remain unresolved.
4. Unwrap exactly two-argument `typing.cast(T, value)` after verifying its import
   identity, including `from typing import cast as c` and `import typing as t`.
   The second argument preserves identity; the type expression is not executed
   or used as evidence of the object's actual framework. Local/shadowed `cast`
   or a wrapper with the same name does not preserve identity automatically.
5. A supported syntactic constructor is a name in the existing `BUILDERS` set,
   or its import alias. This establishes construction syntax only. Identify the
   framework only for a non-shadowed `Agent` import from `agents`, `agents.agent`,
   `pydantic_ai`, or `pydantic_ai.agent`, subject to the local-module-shadow rule.
   Imported aliases/module qualification must work. No framework is identified
   from a bare constructor name, a type annotation, file-level co-occurrence,
   model string or tool name. Other existing builders remain syntactically
   traceable with framework unresolved in this bounded release.
6. Follow a local/imported factory only when the exact function resolves, has one
   unconditional return and no unsupported ambiguity. Bind supplied positional/
   keyword parameters to their actual source expressions; retain factory call
   and return edges. Do not merge different factory invocation contexts. Cycles,
   depth limits, unsupported defaults/variadic argument binding or multiple return
   branches must terminate as unresolved rather than silently selecting a return.
7. Mutation/escape uncertainty affecting a collection changes that argument's
   inspected state; it does not by itself erase a known constructor/framework.
   Possible receiver identity replacement or ambiguous object binding does prevent
   resolved construction. Preserve all relevant reasons and never convert an
   unresolved collection into empty. Every result remains a static association,
   not proof of all execution paths or runtime efficacy.

## Existing audit integration

Keep the exact existing `Analyzer.analyze_call(self, src, node)` signature and
existing required fields/status meanings. Attach the result of `trace_invocation`
under a new `object_association` field. Explicit invocation tool arguments retain
the existing precedence and configuration behavior. Otherwise use the newly
resolved configurations for supported runner/cast paths; do not discard legacy
receiver constructor/binding support or alter existing synthetic-test behavior.
The existing post-configuration mutation checks still apply to effective tool
configurations. Do not turn an unsupported Runner-like call into a positive via
a name-only fallback. A resolved object without a recognized tool argument must
not be labelled as having nonempty tools merely because its framework is known.

The existing CLI already merges `analyze_call` results into fresh `calls.json`;
the new association must travel there without any input/frame/schema rewrites.
Add `pipeline/tool_object_association.py` to the CLI input-hash manifest because
it now affects analysis. Existing refusal to overwrite an output directory,
source identity checks, source hashes and raw-data preservation continue to apply.
Do not automatically regenerate the full corpus or present a new prevalence rate.

## Required synthetic verification

Use temporary, application-free source fixtures and public APIs. Cover:

- positional and `starting_agent=` runner forms, runner import aliases/module
  qualification, genuine Agent import aliases, and receiver invocation;
- known constructor with dynamic tools versus known framework without tools/MCP
  only, and bare constructor with framework unresolved;
- actual verified cast wrapper and cast aliases, plus local/shadowed cast;
- exact backward source edges/coordinates/hashes and inspection of constructor
  arguments (`tools` known, dynamic, empty/None, non-tool source-only, explicit
  dictionary unpack), without executing fixture imports or functions;
- scoped aliases, parameter shadows, reassignment, two distinct objects,
  conditional ambiguity, stable/competing initializer fields;
- simple local/imported factory return with argument substitution and separate
  contexts; cycle/multiple-return cases terminate unresolved;
- construction behind a supported tool binding, preserving original constructor
  arguments while recording effective binding configuration;
- SDK Runner/Agent and typing names shadowed by local bindings or local modules;
- prior Analyzer tests remain valid, integration emits object_association, and
  repeated calls produce equal JSON-safe trace results without mutating prior data.

No new human precision/recall estimate, semantic tool taxonomy, scope correction,
guardrail label or runtime execution result is established by these tests.
