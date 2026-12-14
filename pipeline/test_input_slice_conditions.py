import ast
import unittest
from textwrap import dedent

from pipeline.input_slice_conditions import predicates


class InputConditionTests(unittest.TestCase):
    def screen(self, source, selected=None):
        tree = ast.parse(dedent(source).strip())
        parents = {n: p for p in ast.walk(tree) for n in ast.iter_child_nodes(p)}
        call = next(n for n in parents if isinstance(n, ast.Call) and ast.unparse(n.func) == "model.invoke")
        return [(r["line"], r["relation"]) for r in predicates(call, parents, "prompt",
                                                               selected if selected is not None else set(range(20)))]

    def test_prior_and_enclosing(self):
        self.assertEqual(self.screen("""
            def f(prompt):
                if not prompt:
                    return
                if blocked(prompt):
                    log()
                else:
                    assert len(prompt) < 100
                    model.invoke(prompt)
        """), [(7, "preceding_assert"), (4, "enclosing_false_arm"), (2, "preceding_if")])

    def test_overwritten_value(self):
        self.assertEqual(self.screen("""
            def f(prompt):
                assert prompt
                prompt = other()
                model.invoke(prompt)
        """), [])

    def test_other_arm_later_and_unselected(self):
        self.assertEqual(self.screen("""
            def f(prompt):
                assert prompt
                if flag:
                    assert prompt
                else:
                    model.invoke(prompt)
                assert prompt
        """, {3, 4, 5, 6, 7}), [])

    def test_call_in_predicate_does_not_validate_its_own_argument(self):
        self.assertEqual(self.screen("""
            def f(prompt):
                if model.invoke(prompt):
                    return
        """), [])


if __name__ == "__main__":
    unittest.main()
