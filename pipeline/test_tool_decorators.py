import unittest

from pipeline.tool_decorators import declarations


class DecoratorInventoryTests(unittest.TestCase):
    def test_tool_plain_is_an_exact_dictionary_name(self):
        source = b"""@research_agent.tool_plain
@custom_tool_plain()
def search(): pass
"""
        row, = declarations(source, "agent.py")
        self.assertEqual([(d["keyword"], d["dictionary"]) for d in row["decorators"]],
                         [(True, True), (True, False)])

    def test_keyword_free_names_and_alias(self):
        source = b"""from agent_framework import ai_function as expose
@sk.kernel_function(name='Multiply')
@ai_function
def multiply(): pass
@expose
def search(): pass
@local_ai_function
def helper(): pass
"""
        multiply, search = declarations(source, "plugins.py")
        self.assertEqual([d["name"] for d in multiply["decorators"]], ["kernel_function", "ai_function"])
        self.assertEqual(search["decorators"][0]["possible_imports"], ["agent_framework.ai_function"])

    def test_nested_async_and_stacked_decorators_count_once(self):
        source = b"""class Server:
    @mcp.tool(name='lookup')
    @TOOL_metadata
    async def lookup(self): pass
"""
        row, = declarations(source, "server.py")
        self.assertEqual((row["qname"], row["line"]), ("Server.lookup", 4))
        self.assertEqual([d["callable"] for d in row["decorators"]], ["mcp.tool", "TOOL_metadata"])

    def test_argument_and_module_text_do_not_trigger(self):
        source = b"""@functools.wraps(fn)
@registry.register('tool')
def helper(): pass
"""
        self.assertEqual(declarations(source, "example.py"), [])

    def test_possible_alias_is_separate_even_if_shadowed(self):
        source = b"""from langchain_core.tools import tool as expose
def suite(expose):
    @expose
    def lookup(): pass
"""
        row, = declarations(source, "example.py")
        match, = row["decorators"]
        self.assertEqual(row["qname"], "suite.lookup")
        self.assertFalse(match["keyword"])
        self.assertEqual(match["possible_imports"], ["langchain_core.tools.tool"])
