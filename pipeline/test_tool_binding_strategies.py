import ast
import csv
import unittest
from pathlib import Path

from Applications.keep_frequency import category
from pipeline.tool_binding_strategies import (
    BINDINGS_BY_FRAMEWORK, BINDING_STRATEGIES, FRAMEWORKS_WITHOUT_BINDING_RULE,
    decorator_binding, tool_arguments,
)


def slots(api, expression):
    call = ast.parse(expression, mode="eval").body
    return {name: ast.unparse(node) for name, node in tool_arguments(api, call).items()}


class BindingStrategyTests(unittest.TestCase):
    def test_study_scope_is_accounted_for(self):
        frame = (Path(__file__).parent / "artifacts/test_code_ratio"
                 / "2026-12-12-retained-statistics-v1/production_calls.csv")
        with frame.open(encoding="utf-8-sig", newline="") as stream:
            observed = {category(row["framework"]) for row in csv.DictReader(stream)}
        self.assertEqual(len(observed), 18)
        self.assertEqual(set(BINDINGS_BY_FRAMEWORK), observed)
        self.assertEqual({fw for fw, rules in BINDINGS_BY_FRAMEWORK.items() if not rules},
                         set(FRAMEWORKS_WITHOUT_BINDING_RULE))

    def test_nonstandard_tool_slots(self):
        self.assertEqual(slots("swarm.Agent", "Agent(functions=[search])"), {"functions": "[search]"})
        self.assertEqual(slots("swarm.Agent", "Agent(tools=[search])"), {})
        self.assertEqual(slots("semantic_kernel.Kernel.add_plugin", "kernel.add_plugin(plugin, 'math')"),
                         {"plugin": "plugin"})
        self.assertEqual(BINDING_STRATEGIES["semantic_kernel.Kernel.add_plugin"].configured_object, "receiver")
        self.assertEqual(slots("dspy.ReAct", "ReAct(signature, [search])"), {"tools": "[search]"})
        self.assertEqual(slots("dspy.ReAct", "ReAct(*unknown, [search])"), {})

    def test_variadic_registration_and_distinct_collections(self):
        self.assertEqual(slots("astrbot.core.star.context.Context.add_llm_tools",
                               "ctx.add_llm_tools(search, *others)"),
                         {"args[0]": "search", "args[1]": "*others"})
        self.assertEqual(slots("camel.agents.ChatAgent", "ChatAgent(tools=local, external_tools=remote)"),
                         {"tools": "local", "external_tools": "remote"})

    def test_exact_identity_and_decorator_receiver(self):
        self.assertEqual(slots("other.Agent", "Agent(tools=[search])"), {})
        self.assertEqual(slots("langchain_anthropic.ChatAnthropic.bind_tools", "model.bind_tools([])"),
                         {"tools": "[]"})
        self.assertEqual(slots("other.Model.bind_tools", "model.bind_tools([])"), {})
        fn = ast.parse('@agent.register_for_llm(name="lookup")\ndef search(): pass').body[0]
        receiver, target = decorator_binding("autogen.ConversableAgent.register_for_llm",
                                             fn.decorator_list[0], fn)
        self.assertEqual(receiver.id, "agent")
        self.assertIs(target, fn)
