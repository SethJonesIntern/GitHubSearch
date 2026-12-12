import ast
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pipeline.slice_guardrail_detector import output_result, trace_decisions


def decisions(source, selected=None, *, verified=False):
    tree = ast.parse(source)
    lines = range(1, len(source.splitlines()) + 1)
    return list(trace_decisions(tree.body, {"result": ("model", ("result [model call]",))},
                                lines, set(lines if selected is None else selected), verified=verified))


class DecisionPathsTest(unittest.TestCase):
    def test_alias_and_shared_return(self):
        rows = decisions("answer = result.content\nif not acceptable(answer):\n"
                         "    answer = previous_answer\nreturn answer")
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["mark"], "alternate_return")
        self.assertIn("answer = result.content [1]", row["value_paths"][0])
        self.assertEqual((row["when_true"][0], row["when_false"][0]), ("other", "model"))
        self.assertIn("previous_answer", row["when_true"][2])

    def test_inverted_guard(self):
        row, = decisions("if acceptable(result):\n    return result\nreturn None")
        self.assertEqual(row["mark"], "alternate_return")
        self.assertEqual((row["when_true"][0], row["when_false"][0]), ("model", "other"))

    def test_logging_only_and_omitted_action(self):
        row, = decisions("if result.invalid:\n    log(result)\nreturn result")
        self.assertEqual(row["mark"], "output_check")
        self.assertEqual(row["when_true"], row["when_false"])
        row, = decisions("if result.invalid:\n    return None\nreturn result", {1, 3})
        self.assertEqual(row["mark"], "output_check")
        self.assertEqual(row["when_true"][0], "unknown")

    def test_overwritten_alias_and_unrelated_variable(self):
        self.assertEqual(decisions("answer = result.content\nanswer = cache\nassert valid(answer)"), [])
        self.assertEqual(decisions("if debug:\n    raise BadResult(result)"), [])

    def test_branches_rejoin_on_computed_local(self):
        source = ("if result.available:\n    entry = result.field\nelse:\n"
                  "    entry = convert(result)\nconsume(entry)")
        row, = decisions(source, {1, 2, 4}, verified=True)
        self.assertEqual(row["mark"], "output_check")
        self.assertEqual(row["when_false"][2], "entry = convert(result)")
        self.assertIn("entry into the next statement [5, source follow-up]", row["join"])
        for changed in (source.replace("consume(entry)", "entry = 0"), source.replace("convert(result)", "0")):
            self.assertFalse(decisions(changed)[0]["join"])
        self.assertFalse(decisions(source, {1, 2, 4})[0]["join"])


class OutputAssertionTest(unittest.TestCase):
    def test_assertion_checks_the_returned_value(self):
        for condition, expected in [
            ("isinstance(result.content, str)", True),
            ("result is not None", True),
            ("result.score >= minimum", True),
            ("'answer' in result", True),
            ("validate(result)", True),
            ("config.ready, result", False),
            ("isinstance(config, dict)", False),
        ]:
            with self.subTest(condition=condition):
                record = dict(method="generate", variable="result", standalone_lines=[1, 2],
                              pdg_lines=[1, 2], code=f"result = model.run()\nassert {condition}")
                hit = dict(role="binding", call_line="1", pattern=".run")
                self.assertEqual("output_assertion" in output_result(record, hit), expected)


class RejectionBranchTest(unittest.TestCase):
    def test_verified_source_recovers_original_lines_and_respects_slice_membership(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "a_b" / "f.py"
            source.parent.mkdir()
            source.write_bytes(b"def f():\n    x = agent.run()\n    if x.failed:\n        raise ValueError()\n")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"inspected_sources": {
                "/pipeline/repos/a_b/f.py": hashlib.sha256(source.read_bytes()).hexdigest()}}))
            record = dict(variable="x", code="pass", standalone_lines=[1, 2], pdg_lines=[2, 3, 4])
            hit = dict(role="binding", call_line="2", call_id="a_b/f.py::2::8", pattern=".run",
                       repo="a_b", call_repo="a/b", rel_path="f.py")
            with patch("pipeline.slice_guardrail_detector.paths.REPOS_DIR", root):
                self.assertIn("rejection_branch (condition 3, action 4)", output_result(record, hit, manifest))
                recovered = output_result(dict(record, pdg_lines=[2, 3]), hit, manifest)
                self.assertIn("rejection_branch", recovered)
                self.assertIn("raise ValueError() [4, source follow-up]", recovered)
                self.assertNotIn("rejection_branch", output_result(dict(record, pdg_lines=[2, 4]), hit, manifest))
                source.write_bytes(source.read_bytes() + b"# changed\n")
                self.assertIn("differs from the saved snapshot", output_result(record, hit, manifest))

    def test_multiple_predicates_for_the_same_behavior(self):
        for condition in ("not result.tool_calls", "result is None", "result['score'] < threshold",
                          "not passes_schema(result)", "result.get('unexpected_field')"):
            with self.subTest(condition=condition):
                row, = decisions(f"if {condition}: raise BadOutput()")
                self.assertEqual(row["mark"], "rejection_branch")
        row, = decisions("if result.valid: use(result)\nelse: raise BadOutput()")
        self.assertEqual(row["mark"], "rejection_branch")
        for condition in ("debug", "debug or result.invalid", "True or result.invalid"):
            self.assertEqual(decisions(f"if {condition}: raise BadOutput(result)"), [])

    def test_saved_slice_pattern(self):
        # OpenGradient's slice retained only the first line of the function header.
        for action, selected, role, expected in [
            ("raise ValueError()", [218, 221, 222], "binding", True),
            ("log.warning('parse failed')", [218, 221, 222], "binding", False),
            ("raise ValueError()", [218, 221], "binding", False),
            ("raise ValueError()", [218, 221, 222], "argument", False),
        ]:
            with self.subTest(action=action, selected=selected, role=role):
                record = {
                    "method": "generate",
                    "variable": "result",
                    "standalone_lines": [183, 218, 221, 222],
                    "pdg_lines": selected,
                    "code": (
                        "def generate(\n"
                        "    result = structured.invoke(messages)\n"
                        '    if isinstance(result, dict) and result.get("parsing_error"):\n'
                        f"        {action}\n"
                    ),
                }
                hit = {"role": role, "call_line": "218", "pattern": ".invoke"}
                self.assertEqual("rejection_branch" in output_result(record, hit), expected)
