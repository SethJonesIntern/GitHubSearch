# Runtime input checks

## Call-site detector (2026-12-14)

**Question.** Does a recognizable pre-call check on model-bound input block the
call on one path or change the value sent to the call?
The unit is one retained production-labelled framework call site. Label it
**Found** if at least one action and payload link below match, otherwise
**Not Found**. The frozen framework and production labels apply throughout.

1. Start at an indexed call argument or receiver. Check the call location against
   hash-verified Python source. Walk backward through earlier statements in the
   same suite and enclosing `if` paths. The condition must be a Joern-selected
   original line for the tracked variable. The source can supply an omitted
   action line. Keep duplicate slice entries' variable identities. The base
   screen follows up to four local assignment links; unsupported writes stop a trace.
2. Count a stop when a preceding conditional takes an explicit early
   `return` or `raise` on one arm. Count an input change when a one-arm
   conditional reassigns the tracked value before the call.
   Save the predicate, action and slice IDs. A condition that
   merely encloses the invocation does not earn an action match.
3. Require the tracked value to reach a recognizable **payload slot**. Accept
   named arguments such as `input`, `prompt` and `messages`, or the first
   positional argument of a listed invocation API when its name or dictionary
   key identifies a payload. Follow simple names, lists, tuples, recognized
   dictionary values and f-string substitutions. Verify each intermediate
   assignment in source. The exact slot, API and suffix lists are in
   `pipeline/input_detector_labels.py`. This is a syntactic proxy for payload
   identity. A general receiver or opaque helper alone does not qualify.
4. Count each call ID once across the base and recovery runs. The JSON keeps
   the broad action evidence even when the final payload rule does not match.
   Method comparisons use the innermost enclosing method in the separate
   retained complete-case frame, counting each method once.

**Results.** 265 of 5,837 sites match a stop or change before checking the payload
link. Of these, 29 also match the payload rule (22 stops and seven changes). The
binary call-site result is 29 Found and 5,808 Not Found. Of the 29, 27 call
sites belong to 26 of the 4,517 complete-case methods. Qualifying syntax can
also reflect formatting, caching or routing. Unconditional cleaners, helper
implementations, receiver-held payloads and unrecognized argument names can
escape this screen. These are detector labels pending human validation.

**Reproduce.** Run `py -3.14 -B -m pipeline.input_detector_labels --output NEW.json`
from the repository root. It consumes the retained call inventory, the frozen
slice decisions and recovery results, and verified source files. The saved
export is `pipeline/artifacts/test_code_ratio/2026-12-14-input-detector-labels-v2.json`.

## Calibration guidance for source review

Record what the application checks or changes before a detected framework LLM call. These are working criteria grounded in the human calibration. The three rows answer different cases a reviewer may encounter.

| Input behavior | Example | How to record it |
|---|---|---|
| Required input | S02 raises when the research topic is missing. That same topic goes into the prompt. | Count a presence check when failure blocks the call or leads to a correction before the call. |
| Input must satisfy a rule | For example, the application rejects a supplied value outside an allowed set before putting it into the prompt. | Proposed rule. Record the constraint, the value it applies to, and how failure prevents the invalid value from being sent. |
| Missing or unsuitable input is changed | S05 replaces missing prompt parameters with an empty dictionary before formatting messages. | Record the default or transformation. Count it as a correctness guardrail only when the evidence shows the rule it enforces and how the replacement satisfies that rule. The S05 default remains a recorded input behavior with its guardrail status open. |

For each finding, cite the input value, the check or change, and the path from that value to the call. Record the failure action. In S05, the separate check that the dialog is initialized concerns application readiness. The input label refers to the prompt parameters on line 133.

During later validation, record the checked property and consequence independently
of the frozen detector label. Multiple checks in one method count once in a
method-level comparison.
