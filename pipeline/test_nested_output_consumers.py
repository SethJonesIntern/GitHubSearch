import ast
from collections import defaultdict
import unittest

from pipeline.nested_output_consumers import binding_names, wrapped_binding


def inspect(code):
    tree = ast.parse(code)
    parents = {n: p for p in ast.walk(tree) for n in ast.iter_child_nodes(p)}
    bindings = defaultdict(list)
    for n in parents:
        for name in binding_names(n):
            bindings[name].append(n)
    call, = [n for n in parents if isinstance(n, ast.Call) and ast.unparse(n.func) == "model.invoke"]
    return wrapped_binding(call, parents, tree, bindings)


class NestedOutputTests(unittest.TestCase):
    def test_awaited_wait_for(self):
        wrappers, bound = inspect("import asyncio as a\nasync def f():\n r = await a.wait_for(model.invoke(), 3)\n assert r")
        self.assertEqual(wrappers, ["asyncio.wait_for"])
        self.assertEqual(bound[:2], ("assigned_result", "r"))

    def test_awaitable_handle(self):
        self.assertEqual(inspect("import asyncio\ndef f():\n r = asyncio.wait_for(model.invoke(), 3)"), ([], None))

    def test_cast_value_slot(self):
        wrappers, bound = inspect("from typing import cast as c\ndef f():\n r = c(str, val=model.invoke())")
        self.assertEqual(wrappers, ["typing.cast"])
        self.assertEqual(bound[1], "r")
        self.assertEqual(inspect("from typing import cast\ndef f():\n r = cast(model.invoke(), x)"), ([], None))

    def test_shadowed_wrapper(self):
        self.assertEqual(inspect("import asyncio\ndef f(asyncio):\n r = asyncio.run(model.invoke())"), ([], None))

    def test_opaque_wrapper(self):
        self.assertEqual(inspect("def f():\n r = consume(model.invoke())"), ([], None))

    def test_asyncio_run(self):
        wrappers, bound = inspect("import asyncio\ndef f():\n r = asyncio.run(model.invoke())")
        self.assertEqual(wrappers, ["asyncio.run"])
        self.assertEqual(bound[1], "r")
