# Tool-list availability at saved framework calls

Keep the existing observed `make_figures.POP/CALLS` frame and raw CSVs unchanged.
The unit is a static call site; also aggregate distinct repositories and preserve
production/test/test-support labels. This is not runtime execution measurement.

Resolve tool collection parameters and receiver configuration through source AST
assignments, aliases, supported bindings, constructors and factory calls. Preserve
the exact source path, line and source hash of each edge. Match calls by both
location and normalized expression; permit unique expression relocation, label it,
and retain ambiguous/missing calls as unresolved. Never infer an association from
file/repository co-occurrence. Imported local configuration can be followed on
demand without running applications. Bound recursion and keep unknowns explicit.

Count identified nonempty tool collections, configured but unresolved collections,
explicit empty/None and no identified tool configuration separately. Branches,
unknown mutation, overridden configuration, imported/dynamic state, wrapper
parameters and failed source matches must not become proven tool absence.
Distinguish bindings/constructor configuration from direct invocation arguments;
explicit call-time tool collections override receiver collections. Tool choice is
recorded separately: list availability does not imply selection or execution.

Tool identifiers retain declaration/reference/factory identity and source evidence;
do not present schema-only output types, anonymous variables or repeated names in
different repositories as globally unique executable tools. Rank labels separately
for production and tests, and report concentration/duplicate-code limitations.

Outputs are JSON in a fresh required versioned directory, with input/output hashes,
per-call evidence, source inventory, tool inventory and summary. No overwritten
artifacts, no CSV writes, no model calls, Joern, graph regeneration or code execution
from the application corpus. Synthetic tests cover linkage, shadowing, overrides,
empty/dynamic lists, mutations, branch uncertainty and source identity recovery.
