import ast
import unittest

from pipeline.tool_binding_trace import Trace, span


class BindingTraceTests(unittest.TestCase):
    def trace(self, source, extra=None):
        files = {"main.py": source, **(extra or {})}
        definitions = [{"path": path, "line": node.lineno}
                       for path, text in files.items() for node in ast.walk(ast.parse(text))
                       if isinstance(node, ast.FunctionDef) and node.decorator_list]
        trace = Trace({"candidates": definitions}, files, files.get)
        module = trace.load("main.py")
        calls = sorted((node for node in module.calls if isinstance(node.func, ast.Attribute)
                        and node.func.attr in {"invoke", "run"}), key=lambda node: node.lineno)
        trace.scan(module, {span(node) for node in calls})
        return [[(trace.bindings[key]["api"], set(trace.bindings[key]["tools"]))
                 for key, _ in trace.link(module, call)] for call in calls]

    def test_chain_with_reexports_and_shadowing(self):
        extra = {"src/pkg/__init__.py": "from .functions import find as lookup, read",
                 "src/pkg/functions.py": "@tool\ndef find(): pass\n@tool\ndef read(): pass"}
        links = self.trace("""
from pkg import lookup as search, read
from langchain_openai import ChatOpenAI
model = ChatOpenAI()
tools = [search, read]
chain = prompt | model.bind_tools(tools)
chain.invoke(question)
model.invoke(question)
chain = other
chain.invoke(question)
""", extra)
        self.assertEqual(links, [[("langchain_openai.ChatOpenAI.bind_tools", {0, 1})], [], []])

    def test_registration_order_and_receiver_identity(self):
        links = self.trace("""
from pydantic_ai import Agent
first = Agent()
second = Agent()
first.run(q)
@first.tool_plain
def lookup(): pass
second.run(q)
first.run(q)
""")
        self.assertEqual(links, [[], [], [("pydantic_ai.Agent.tool_plain", {0})]])

    def test_direct_arguments_and_empty_override(self):
        links = self.trace("""
from agents import Agent, Runner
@function_tool
def search(): pass
agent = Agent(tools=[search])
Runner.run(agent, q)
model.invoke(q, tools=[search])
agent.run(q, tools=[])
""")
        self.assertEqual(links, [[("agents.Agent", {0})], [("invoke", {0})], [("agents.Agent.run", set())]])

    def test_unknown_collections_and_parameters(self):
        links = self.trace("""
@tool
def lookup(): pass
def ask(lookup):
    model.bind_tools([lookup]).invoke(q)
names = [lookup]
names.clear()
model.bind_tools(names).invoke(q)
""")
        self.assertEqual(links, [[("bind_tools", set())], [("bind_tools", set())]])

    def test_plugin_members(self):
        links = self.trace("""
from semantic_kernel import Kernel
class Math:
    @kernel_function
    def multiply(self): pass
    def helper(self): pass
kernel = Kernel()
kernel.add_plugin(Math())
kernel.invoke(q)
""")
        self.assertEqual(links, [[("semantic_kernel.Kernel.add_plugin", {0})]])

    def test_chained_binding_and_direct_argument_keep_distinct_spans(self):
        links = self.trace("""
@tool
def first(): pass
@tool
def second(): pass
model.bind_tools([first]).invoke(q, tools=[second])
model.bind_tools([first]).invoke(q)
""")
        self.assertEqual(links, [[("invoke", {1})], [("bind_tools", {0})]])

    def test_dynamic_and_partial_collections(self):
        source = """@tool
def find(): pass
model.bind_tools(registry.get_tools())
model.bind_tools([find, missing])
"""
        trace = Trace({"candidates": [{"path": "main.py", "line": 2}]},
                      {"main.py"}, lambda path: source)
        trace.scan(trace.load("main.py"), set())
        dynamic, partial = trace.bindings.values()
        self.assertEqual(dynamic["dynamic_slots"], ["argument_0"])
        self.assertEqual(set(partial["tools"]), {0})
        self.assertEqual(partial["unresolved_slots"], ["argument_0"])
