# Runtime output checks

## Current slice-based rule (2026-12-12)

Start with a saved Joern slice for the LLM response binding. The original source
must connect the response or a tracked derived value to a test in production
code and its runtime consequence. Count three detected forms.

| Form | What the evidence must show |
|---|---|
| Rejection branch | A response-dependent condition selects an explicit rejection path. The saved detector recognizes a branch-local `raise`. |
| Assert | A production `assert` checks the response or a response-derived value and raises if the check fails with assertions enabled. |
| Change in return value | A response check changes what the method returns. The saved `alternate_return` rule recognizes a response-derived return on one path and a replacement on the other. Conditional transformations that keep both returns response-derived can escape this rule. |

Use Joern-selected original lines for the condition. Follow up in original
source for a consequence omitted from the excerpt. A condition with no recognized
consequence stays a review lead. Count each call site or each method once in its
respective analysis, even if it has several findings. Test assertions belong to
the separate response-testing analysis.

The retained-scope candidate results and evidence are in
`pipeline/artifacts/test_code_ratio/2026-12-12-slice-runtime-guardrail-candidates-v1/summary.json`.

## Historical output-check criteria

The earlier detector looked for three explicit ways an application checks a generated result.

| Check | Example |
|---|---|
| Assertion | S02 asserts that the structured response has the expected research-plan type before returning its questions. |
| Rejection branch | The application detects a parsing error on a generated result and raises before returning it. |
| Schema validation | A validator checks required fields and types. A failure prevents the application from accepting the invalid result. |

For each candidate, identify the producer call, the checked property, and the failure action before acceptance or use. Rejection, retry, correction, replacement, and escalation for review can qualify. A warning followed by ordinary use of the same result supplies no evidence of intervention.

Record execution-status fallbacks explicitly. In S04, an unsuccessful adapter call produces an error message in place of the usual text. The property checked is execution success. Its inclusion in a correctness rate depends on the stated counting rule.

Count each eligible production method once for runtime output guardrails. The historical 86 of 7,642 methods (1.13%) is a preliminary identified rate. Test-suite checks have their own count.
