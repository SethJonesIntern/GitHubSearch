# Runtime input checks

Record what the application checks or changes before a detected framework LLM call. These are working criteria grounded in the human calibration. The three rows answer different cases a reviewer may encounter.

| Input behavior | Example | How to record it |
|---|---|---|
| Required input | S02 raises when the research topic is missing. That same topic goes into the prompt. | Count a presence check when failure blocks the call or leads to a correction before the call. |
| Input must satisfy a rule | For example, the application rejects a supplied value outside an allowed set before putting it into the prompt. | Proposed rule. Record the constraint, the value it applies to, and how failure prevents the invalid value from being sent. |
| Missing or unsuitable input is changed | S05 replaces missing prompt parameters with an empty dictionary before formatting messages. | Record the default or transformation. Count it as a correctness guardrail only when the evidence shows the rule it enforces and how the replacement satisfies that rule. The S05 default remains a recorded input behavior with its guardrail status open. |

For each finding, cite the input value, the check or change, and the path from that value to the call. Record the failure action. In S05, the separate check that the dialog is initialized concerns application readiness. The input label refers to the prompt parameters on line 133.

Count each eligible production method once for input guardrails, even when it checks several inputs. Keep unresolved cases visible. Input guardrail prevalence has yet to be measured.
