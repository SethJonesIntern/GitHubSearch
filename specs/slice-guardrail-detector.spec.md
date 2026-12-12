# Slice-first runtime guardrail detector, version 1

## Entry points

- `inspect_call(call_id: str, artifacts_dir: Path, repos_dir: Path) -> dict` in `pipeline/slice_guardrail_detector.py`.
- `py -3.14 -B -m pipeline.slice_guardrail_detector --call-id ID [--artifacts-dir PATH] [--repos-dir PATH]` uses the standard pipeline directories by default. Print one deterministic, indented JSON report on stdout. Read files only. Report invalid IDs, missing required files and malformed evidence clearly.

## Evidence

Resolve the exact ID from the saved production call inventory (`slice_calls_by_call.csv`), and its rows from `slice_call_hits.csv`. Read that repo's `slices/<slug>/programs.jsonl` and original clone. Resolve a program by repo-relative path, and a hit by method, variable, call membership and saved metadata; abstain on ambiguity. Use original `pdg_lines` from `slice_map` (or the canonical records for older archives), never displayed scaffolding. Match the original AST call by line, byte column and terminal name. Original clone and saved archive are assumed to be from the same snapshot; report mismatches found during resolution. Receiver-only hits do not establish an input/output check.

## Two bounded rules

- **Input presence.** Begin with an argument slice and a variable actually used in the selected call's arguments (allow nested argument construction). Support a direct value or one preceding, PDG-selected local assignment constructing the argument from a named value or attribute such as `self.topic`. Follow that specific value to an earlier `if value is None: raise ...` on the path to the call. The original guard must block the call on that path. Exclude unrelated branches, nested functions, and intervening reassignments. Preserve original condition and raise locations; classify as `source_followup` when the condition lies outside the slice.
- **Output type.** Begin with a binding slice. Require a local variable assigned the selected call result (possibly awaited), then a PDG-selected original `assert isinstance(result[.field...], Type)` on that value within the same method. Abstain on conflicting assignments, an unrelated execution path, or an unrelated operand. Failure is `AssertionError`, conditional on Python assertions being enabled.

## Output and acceptance

Include `call_id`, `status`, and `findings`. Each finding includes `direction` (input or output), `slice_id` (integer), `variable` (saved slice variable), `checked_value`, `property`, `failure_action`, `evidence_origin` (`slice` or `source_followup`), and sorted unique `evidence_lines` (original line numbers covering call, check, and consequence). Keep distinct slices identifiable. Status distinguishes no linked slices or unresolved evidence from successfully inspecting eligible slices. Empty findings mean neither bounded rule matched, subject to reported limitations.

For IBM Granite's `researcher.py::329::29` expect input slice 1730107 (`prompt`, `self.research_topic`, lines 321–322 and 329, source follow-up) and output slice 1730108 (`response`, `response.output_structured`, line 334 and call line 329, in slice). Preserve the historical detector and all existing study artifacts. No corpus rates are produced.
