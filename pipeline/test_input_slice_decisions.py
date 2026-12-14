import ast
from textwrap import dedent
import unittest

from pipeline.input_slice_decisions import trace


def examine(body, name, selected, extra=None):
    tree = ast.parse(dedent(body).strip())
    parents = {child: p for p in ast.walk(tree) for child in ast.iter_child_nodes(p)}
    call = next(n for n in parents if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "invoke")
    lines = {name: set(selected), **(extra or {})}
    return trace(call, name, name, parents, {k: [k] for k in lines}, lines)


class SliceDecisionTests(unittest.TestCase):
    def test_source_followup(self):
        body = """
            def run(text):
                if not text:
                    return
                model.invoke(text)
        """
        self.assertEqual(examine(body, "text", [4]), [])
        event, = examine(body, "text", [2, 4])
        self.assertEqual(event["kind"], "early_exit")
        self.assertFalse(event["actions"][0]["on_slice"])

    def test_conditional_reassignment(self):
        event, = examine("""
            def run(text):
                if sensitive(text):
                    text = redact(text)
                model.invoke(text)
        """, "text", [2, 4])
        self.assertEqual(event["kind"], "conditional_reassignment")

    def test_receiver_construction(self):
        evidence = examine("""
            def run(text):
                assert text
                task = Task(text)
                crew = Crew(task)
                crew.invoke()
        """, "crew", [4, 5], {"task": {3, 4}, "text": {2, 3}})
        self.assertEqual([e["kind"] for e in evidence], ["assignment_link", "assignment_link", "assertion"])
        self.assertEqual(evidence[-1]["variable"], "text")

    def test_overwrite(self):
        self.assertEqual(examine("""
            def run(text):
                assert text
                text = "fixed"
                model.invoke(text)
        """, "text", [2, 3, 4]), [])

    def test_conditional_execution(self):
        event, = examine("""
            def run(text):
                if text:
                    model.invoke(text)
        """, "text", [2, 3])
        self.assertEqual(event["kind"], "conditionally_reached")
