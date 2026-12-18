import unittest

from pipeline.tool_binding_inventory import Inventory, compare
from pipeline.tool_binding_trace import span, terminal


class BindingInventoryTests(unittest.TestCase):
    def scan(self, source):
        inv = Inventory({}, {"main.py"}, lambda path: source)
        mod = inv.load("main.py")
        calls = [call for call in mod.calls if terminal(call.func) == "invoke"]
        inv.scan(mod, {span(call): str(i) for i, call in enumerate(calls)})
        return inv, [[inv.bindings[key] for key, _ in inv.link(mod, call)] for call in calls]

    def test_undecorated_and_unresolved(self):
        _, hits = self.scan("""
from langchain_openai import ChatOpenAI
def lookup(): pass
model = ChatOpenAI()
model.bind_tools([lookup]).invoke(prompt)
model.invoke(prompt, tools=registry.get_tools())
model.invoke(prompt, tools=[])
model.invoke(prompt, tools=None)
""")
        self.assertEqual([h[0]["route"] for h in hits], ["documented", "direct", "direct", "direct"])
        self.assertEqual([h[0]["state"] for h in hits], [
            "nonempty_or_function", "other_or_unresolved", "explicit_empty_or_none", "explicit_empty_or_none",
        ])

    def test_helper_and_unpacking_are_not_positive_bindings(self):
        inv, hits = self.scan("""
helper(functions=[f]).invoke(prompt)
model.invoke(prompt, **options)
model.bind_tools([*unknown]).invoke(prompt)
""")
        self.assertEqual(hits[:2], [[], []])
        self.assertEqual(inv.unpacked_calls, {"1"})
        self.assertEqual(hits[2][0]["state"], "other_or_unresolved")
        self.assertIn("keyword_only", {b["route"] for b in inv.bindings.values()})

    def test_no_dictionary_or_definition_required(self):
        inv, _ = self.scan("model.bind_tools([search])")
        repo = dict(repo="example", revision="rev", calls=[], sites=list(inv.bindings.values()),
                    python_files=1, screened_files=1, parse_failures={})
        old = dict(repo="example", revision="rev", definitions=[], bindings=[])
        stats = compare([repo], {"repositories": [old]})
        self.assertEqual(stats["sites"]["inferred"]["in_repos_without_candidates"], 1)
        self.assertEqual(stats["sites"]["inferred"]["prior_definition_link"], 0)
