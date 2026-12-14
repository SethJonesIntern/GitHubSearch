import ast
import unittest

from pipeline.recover_slice_coverage import input_slots, output_binding


class RecoveryTests(unittest.TestCase):
    def binding(self, code):
        tree = ast.parse(code)
        parents = {n: p for p in ast.walk(tree) for n in ast.iter_child_nodes(p)}
        call = next(n for n in parents if isinstance(n, ast.Call) and ast.unparse(n.func) == "model.run")
        return output_binding(call, parents)

    def test_for_item_ends_at_loop_boundary(self):
        route, name, body = self.binding("for part in model.run():\n assert part\nassert other")
        self.assertEqual((route, name, len(body)), ("iteration_item", "part", 1))

    def test_projected_result(self):
        route, name, body = self.binding("text = model.run().content\nassert text")
        self.assertEqual((route, name, len(body)), ("assigned_projection", "text", 1))

    def test_opaque_wrapper_and_direct_return(self):
        self.assertIsNone(self.binding("text = transform(model.run())"))
        self.assertIsNone(self.binding("def f():\n return model.run()"))

    def test_comprehension_does_not_capture_iteration_local(self):
        call = ast.parse("model.run([item for item in batch])", mode="eval").body
        self.assertFalse(input_slots(call, "item"))
        self.assertEqual(input_slots(call, "batch"), ["positional_0:comprehension_iterable"])

    def test_receiver_constructor_input(self):
        call = ast.parse("Crew(task).run()", mode="eval").body
        self.assertEqual(input_slots(call, "task"), ["receiver_construction_argument"])
        self.assertFalse(input_slots(call, "Crew"))
