import ast
import unittest
from textwrap import dedent

from pipeline.returned_output_callers import analyze_file


def screen(text):
    source = dedent(text).strip().encode()
    call, = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)
             and ast.unparse(n.func) == "model.invoke"]
    records, pending = analyze_file(source, [dict(call_id="site", call_line=call.lineno,
                                                 call_col=call.col_offset, pattern=".invoke")])
    return records["site"], pending


class ReturnedCallerTests(unittest.TestCase):
    def test_direct_return_and_caller_result(self):
        item, pending = screen("""
            def generate():
                return model.invoke([])
            def consumer():
                result = generate()
                assert result
        """)
        self.assertEqual(item["callers"][0]["resolution"], "lexical_direct")
        self.assertEqual(pending[0][1]["variable"], "result")
        self.assertIsInstance(pending[0][2][0], ast.Assert)

    def test_competing_binding(self):
        item, pending = screen("""
            def generate():
                return model.invoke([])
            def consumer(generate):
                result = generate()
        """)
        self.assertEqual(item["callers"], [])
        self.assertFalse(pending)

    def test_dynamic_dispatch_stays_a_lead(self):
        item, _ = screen("""
            class Workflow:
                def generate(self):
                    return model.invoke([])
                def consumer(self):
                    result = self.generate()
        """)
        self.assertEqual(item["callers"][0]["resolution"], "dynamic_self_review")

    def test_unawaited_coroutine(self):
        item, pending = screen("""
            async def generate():
                return await model.invoke([])
            def consumer():
                result = generate()
        """)
        self.assertEqual(item["callers"][0]["status"], "await_not_verified")
        self.assertFalse(pending)

    def test_nested_producer_called_by_parent(self):
        item, pending = screen("""
            def consumer():
                def generate():
                    return model.invoke([])
                result = generate()
        """)
        self.assertEqual(item["callers"][0]["resolution"], "lexical_direct")
        self.assertTrue(pending)
