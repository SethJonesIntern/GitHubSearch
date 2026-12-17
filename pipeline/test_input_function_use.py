import ast
from textwrap import dedent
import unittest

from pipeline.input_function_use import inputs, inspect_slot


def inspect(body):
    tree = ast.parse(dedent(body))
    parents = {child: p for p in ast.walk(tree) for child in ast.iter_child_nodes(p)}
    point, = [n for n in parents if isinstance(n, ast.Call) and ast.unparse(n.func) == "model.invoke"]
    return {e["kind"] for _, expr in inputs(point, "invoke") for e in inspect_slot(expr, point, parents)}


class FunctionUseTests(unittest.TestCase):
    def test_packaging_and_alias(self):
        self.assertEqual(inspect("""
            msg = build(raw)
            prompt = [msg]
            model.invoke({"messages": prompt})
        """), {"result_feeds_input"})

    def test_method_check_before_invocation(self):
        self.assertEqual(inspect("""
            if not text.strip():
                raise ValueError()
            model.invoke(text)
        """), {"earlier_use"})

    def test_overwrite(self):
        self.assertFalse(inspect("""
            log(text)
            text = "new"
            model.invoke(text)
        """))

    def test_metadata_excluded(self):
        self.assertFalse(inspect('model.invoke({"input": text, "config": config()}, config=setup())'))

    def test_both(self):
        self.assertEqual(inspect("""
            text = make_prompt()
            audit(text)
            model.invoke(text)
        """), {"earlier_use", "result_feeds_input"})
