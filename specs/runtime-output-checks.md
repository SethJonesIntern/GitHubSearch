# Runtime output checks

The earlier detector looked for three explicit ways an application checks a generated result.

| Check | Example |
|---|---|
| Assertion | S02 asserts that the structured response has the expected research-plan type before returning its questions. |
| Rejection branch | The application detects a parsing error on a generated result and raises before returning it. |
| Schema validation | A validator checks required fields and types. A failure prevents the application from accepting the invalid result. |

For each candidate, identify the producer call, the checked property, and the failure action before acceptance or use. Rejection, retry, correction, replacement, and escalation for review can qualify. A warning followed by ordinary use of the same result supplies no evidence of intervention.

Record execution-status fallbacks explicitly. In S04, an unsuccessful adapter call produces an error message in place of the usual text. The property checked is execution success. Its inclusion in a correctness rate depends on the stated counting rule.

Count each eligible production method once for runtime output guardrails. The historical 86 of 7,642 methods (1.13%) is a preliminary identified rate. Test-suite checks have their own count.
