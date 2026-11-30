"""Blind contract tests for specs/tool-object-association.spec.md.

Fixtures are parsed, never imported or executed. Only temporary synthetic source
files are used; no saved corpus artifacts are needed.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import itertools
import json
from pathlib import Path
import tempfile
import textwrap
import unittest

from pipeline.tool_availability_audit import Analyzer
from pipeline.tool_object_association import trace_invocation


class ObjectAssociationContractTests(unittest.TestCase):
    def fixture(self, code, *, files=None, call_text=None):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        contents = {"app.py": textwrap.dedent(code).lstrip("\n")}
        contents.update(files or {})
        for name, content in contents.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode("utf-8"))
        analyzer = Analyzer(root)
        source = analyzer.load(root / "app.py")
        calls = [node for node in ast.walk(source.tree) if isinstance(node, ast.Call)]
        if call_text is None:
            call = max(calls, key=lambda node: (node.lineno, node.col_offset))
        else:
            call = next(node for node in calls if ast.unparse(node) == call_text)
        return analyzer, source, call, contents["app.py"].encode("utf-8")

    def trace(self, code, **kwargs):
        analyzer, source, call, _ = self.fixture(code, **kwargs)
        return trace_invocation(analyzer, source, call)

    def public_associations(self, code, **kwargs):
        """Check each public entry point with an independent fixture/cache."""
        for endpoint in ("trace_invocation", "analyze_call"):
            analyzer, source, call, _ = self.fixture(code, **kwargs)
            if endpoint == "trace_invocation":
                association = trace_invocation(analyzer, source, call)
            else:
                record = analyzer.analyze_call(source, call)
                self.assertIn("object_association", record)
                association = record["object_association"]
            yield endpoint, association

    def argument(self, result, keyword):
        return next(arg for arg in result["constructor_arguments"]
                    if arg["keyword"] == keyword)

    def assert_resolved(self, result, framework="agents"):
        self.assertEqual(result["status"], "resolved")
        self.assertEqual(result["framework"], framework)
        self.assertEqual(result["framework_status"],
                         "identified" if framework else "unresolved")
        self.assertIsNotNone(result["construction"])

    def assert_no_construction(self, result):
        self.assertEqual(result["status"], "unresolved")
        self.assertIsNone(result["construction"])
        self.assertIsNone(result["constructor_expression"])
        self.assertEqual(result["constructor_arguments"], [])
        self.assertEqual(result["configurations"], [])
        self.assertTrue(result["reasons"])

    def test_receiver_uses_object_construction(self):
        result = self.trace("from agents import Agent\na = Agent(tools=[])\na.run('q')\n")
        self.assert_resolved(result)
        self.assertEqual(result["target_role"], "receiver")
        self.assertEqual(result["target_expression"], "a")
        self.assertEqual(result["constructor_expression"], "Agent")
        self.assertEqual(self.argument(result, "tools")["value_state"], "empty")

    def test_runner_adapters_support_verified_imports_and_methods(self):
        imports = [
            ("from agents import Runner, Agent", "Runner", "Agent"),
            ("from agents.run import Runner as R\nfrom agents.agent import Agent as A", "R", "A"),
            ("import agents as sdk", "sdk.Runner", "sdk.Agent"),
            ("import agents.run\nfrom agents import Agent", "agents.run.Runner", "Agent"),
        ]
        for (imports_text, runner, constructor), method, keyword in itertools.product(
                imports, ("run", "run_sync", "run_streamed"), (False, True)):
            with self.subTest(imports=imports_text, method=method, keyword=keyword):
                args = "starting_agent=a, input='q'" if keyword else "a, 'q'"
                result = self.trace(f"{imports_text}\na = {constructor}(tools=[])\n{runner}.{method}({args})\n")
                self.assert_resolved(result)
                self.assertEqual(result["target_role"], "runner_argument")
                self.assertEqual(result["target_expression"], "a")
                self.assertEqual(result["constructor_expression"], constructor)

    def test_runner_rejects_ambiguous_or_missing_argument(self):
        for args in ("a, starting_agent=a", "*values", "**kwargs"):
            with self.subTest(args=args):
                result = self.trace(f"from agents import Agent, Runner\na = Agent(tools=[])\nRunner.run({args})\n")
                self.assert_no_construction(result)
                self.assertIsNone(result["framework"])
                self.assertEqual(result["framework_status"], "unresolved")

    def test_sdk_runner_does_not_identify_unknown_agent(self):
        result = self.trace("from agents import Runner\nRunner.run(unknown, 'q')\n")
        self.assert_no_construction(result)
        self.assertIsNone(result["framework"])

    def test_unverified_runner_name_does_not_select_agent_argument(self):
        result = self.trace("from agents import Agent\na = Agent(tools=[])\nRunner.run(a, 'q')\n")
        self.assertNotEqual(result["status"], "resolved")
        self.assertIsNone(result["construction"])
        self.assertIsNone(result["framework"])
        self.assertEqual(result["configurations"], [])

    def test_plain_function_call_has_no_supported_target(self):
        result = self.trace("from agents import Agent\na = Agent(tools=[])\ninvoke(a)\n")
        self.assertEqual(result["status"], "unsupported")
        self.assertIsNone(result["target_role"])
        self.assertIsNone(result["construction"])
        self.assertEqual(result["constructor_arguments"], [])

    def test_dynamic_collection_keeps_constructor_and_framework(self):
        result = self.trace("from agents import Agent\na = Agent(tools=dynamic)\na.run('q')\n")
        self.assert_resolved(result)
        argument = self.argument(result, "tools")
        self.assertEqual(argument["inspection"], "tool_collection")
        self.assertEqual(argument["value_state"], "unresolved")
        self.assertTrue(argument["reasons"])

    def test_no_tools_and_mcp_only_do_not_invent_tool_items(self):
        for args in ("", "mcp_servers=[server]"):
            with self.subTest(args=args):
                result = self.trace(f"from agents import Agent\na = Agent({args})\na.run('q')\n")
                self.assert_resolved(result)
                self.assertFalse(any(arg["inspection"] == "tool_collection" and arg["items"]
                                     for arg in result["constructor_arguments"]))
                if args:
                    self.assertEqual(self.argument(result, "mcp_servers")["expression"], "[server]")

    def test_bare_constructor_and_annotation_do_not_identify_framework(self):
        result = self.trace("from agents import Runner\na: Agent = Agent(tools=[])\nRunner.run(a, 'q')\n")
        self.assert_resolved(result, None)

    def test_agent_framework_identity_comes_from_verified_import(self):
        for module, expected in (("agents", "agents"), ("agents.agent", "agents"),
                                 ("pydantic_ai", "pydantic_ai"), ("pydantic_ai.agent", "pydantic_ai")):
            with self.subTest(module=module):
                result = self.trace(f"from {module} import Agent as A\na = A(tools=[])\na.run('q')\n")
                self.assert_resolved(result, expected)

    def test_verified_cast_aliases_preserve_object_identity(self):
        for imports, wrapper in (("import typing", "typing.cast"),
                                 ("import typing as t", "t.cast"),
                                 ("from typing import cast as c", "c")):
            with self.subTest(wrapper=wrapper):
                result = self.trace(f"from agents import Agent\n{imports}\na = {wrapper}(T, Agent(tools=[]))\na.run('q')\n")
                self.assert_resolved(result)
                self.assertIn("cast", [edge["role"] for edge in result["trace"]])

    def test_local_cast_wrapper_is_not_assumed_to_preserve_identity(self):
        result = self.trace("""
            from agents import Agent
            def cast(kind, value):
                return unknown
            a = cast(T, Agent(tools=[]))
            a.run('q')
        """)
        self.assert_no_construction(result)

    def test_cast_requires_exactly_two_arguments(self):
        for args in ("Agent(tools=[])", "T, Agent(tools=[]), extra"):
            with self.subTest(args=args):
                result = self.trace(f"from agents import Agent\nfrom typing import cast\na = cast({args})\na.run('q')\n")
                self.assert_no_construction(result)

    def test_all_constructor_arguments_are_preserved_and_non_tools_are_source_only(self):
        result = self.trace("from agents import Agent\na = Agent('name', *extras, tools=[], model='m', **options)\na.run('q')\n")
        self.assert_resolved(result)
        args = result["constructor_arguments"]
        self.assertEqual([(a["position"], a["keyword"]) for a in args],
                         [(0, None), (None, "*"), (None, "tools"),
                          (None, "model"), (None, "**")])
        self.assertEqual(args[0]["expression"], "'name'")
        self.assertEqual(self.argument(result, "model")["expression"], "'m'")
        for arg in args:
            if arg["keyword"] == "tools":
                continue
            self.assertEqual(arg["inspection"], "source_only")
            self.assertEqual(arg["value_state"], "not_inspected")
            self.assertEqual(arg["items"], [])
            self.assertEqual(arg["reasons"], [])
            self.assertEqual(arg["trace"], [])

    def test_tool_literals_keep_distinct_collection_states(self):
        for expression, state in (("[]", "empty"), ("None", "none"), ("[search]", "nonempty")):
            with self.subTest(expression=expression):
                result = self.trace(f"from agents import Agent\ndef search(): pass\na = Agent(tools={expression})\na.run('q')\n")
                self.assert_resolved(result)
                arg = self.argument(result, "tools")
                self.assertEqual(arg["value_state"], state)
                self.assertEqual(len(arg["items"]), 1 if state == "nonempty" else 0)

    def test_explicit_dictionary_unpack_exposes_original_value(self):
        result = self.trace("from agents import Agent\na = Agent(**{'tools': []})\na.run('q')\n")
        self.assert_resolved(result)
        unpack = self.argument(result, "**")
        self.assertEqual(unpack["inspection"], "source_only")
        tools = self.argument(result, "tools")
        self.assertEqual(tools["expression"], "[]")
        self.assertEqual(tools["inspection"], "tool_collection")
        self.assertEqual(tools["value_state"], "empty")
        self.assertEqual((tools["evidence"]["line"], tools["evidence"]["col"],
                          tools["evidence"]["end_line"], tools["evidence"]["end_col"]), (2, 22, 2, 24))

    def test_mutation_of_keyword_dictionary_before_expansion_keeps_tools_uncertain(self):
        code = """
            from agents import Agent
            options = {'tools': []}
            options.update(tools=unknown)
            a = Agent(**options)
            a.run('q')
        """
        for endpoint, result in self.public_associations(code):
            with self.subTest(endpoint=endpoint):
                self.assert_resolved(result)
                self.assertEqual(self.argument(result, "**")["inspection"], "source_only")
                tools = self.argument(result, "tools")
                self.assertEqual(tools["inspection"], "tool_collection")
                self.assertEqual(tools["value_state"], "unresolved")
                self.assertTrue(tools["reasons"])

    def test_escape_of_keyword_dictionary_before_expansion_keeps_tools_uncertain(self):
        code = """
            from agents import Agent
            options = {'tools': []}
            external(options)
            a = Agent(**options)
            a.run('q')
        """
        for endpoint, result in self.public_associations(code):
            with self.subTest(endpoint=endpoint):
                self.assert_resolved(result)
                tools = self.argument(result, "tools")
                self.assertEqual(tools["inspection"], "tool_collection")
                self.assertEqual(tools["value_state"], "unresolved")
                self.assertTrue(tools["reasons"])

    def test_trace_retains_backward_edges_original_coordinates_and_hash(self):
        analyzer, source, call, raw = self.fixture("from agents import Agent\na = Agent(tools=[])\nalias = a\nalias.run('q')\n")
        result = trace_invocation(analyzer, source, call)
        self.assert_resolved(result)
        self.assertEqual(result["invocation"], {
            "file": "app.py", "line": 4, "col": 0, "end_line": 4, "end_col": 14,
            "role": "invocation", "expression": "alias.run('q')",
            "source_sha256": hashlib.sha256(raw).hexdigest(),
        })
        construction = result["construction"]
        self.assertEqual((construction["line"], construction["col"], construction["end_line"], construction["end_col"]), (2, 4, 2, 19))
        self.assertEqual(construction["expression"], "Agent(tools=[])")
        roles = [edge["role"] for edge in result["trace"]]
        self.assertEqual(roles[0], "invocation")
        self.assertEqual(roles[-1], "construction")
        self.assertIn("target", roles)
        self.assertIn("binding", roles)
        for edge in result["trace"]:
            self.assertEqual(edge["file"], "app.py")
            self.assertEqual(edge["source_sha256"], hashlib.sha256(raw).hexdigest())
        encoded = [json.dumps(edge, sort_keys=True) for edge in result["trace"]]
        self.assertEqual(len(encoded), len(set(encoded)))

    def test_function_parameter_shadows_outer_object(self):
        result = self.trace("from agents import Agent\na = Agent(tools=[])\ndef f(a):\n    a.run('q')\n")
        self.assert_no_construction(result)

    def test_reassignment_does_not_reuse_former_constructor(self):
        result = self.trace("from agents import Agent\na = Agent(tools=[])\na = unknown\na.run('q')\n")
        self.assert_no_construction(result)

    def test_two_instances_keep_distinct_configurations(self):
        code = "from agents import Agent\nfirst = Agent(tools=[])\nsecond = Agent(tools=None)\nfirst.run('q')\nsecond.run('q')\n"
        first = self.trace(code, call_text="first.run('q')")
        second = self.trace(code, call_text="second.run('q')")
        self.assert_resolved(first)
        self.assert_resolved(second)
        self.assertEqual(self.argument(first, "tools")["value_state"], "empty")
        self.assertEqual(self.argument(second, "tools")["value_state"], "none")
        self.assertEqual(first["construction"]["line"], 2)
        self.assertEqual(second["construction"]["line"], 3)

    def test_conditional_merge_is_unresolved(self):
        result = self.trace("from agents import Agent\nif condition:\n    a = Agent(tools=[])\nelse:\n    a = Agent(tools=None)\na.run('q')\n")
        self.assert_no_construction(result)

    def test_loop_and_exception_merges_do_not_select_a_constructor(self):
        bodies = [
            "for item in values:\n    a = Agent(tools=[])\na.run('q')\n",
            "try:\n    a = Agent(tools=[])\nexcept Exception:\n    a = Agent(tools=None)\na.run('q')\n",
        ]
        for body in bodies:
            with self.subTest(body=body):
                self.assert_no_construction(self.trace("from agents import Agent\n" + body))

    def test_dominating_definition_inside_same_conditional_arm_resolves(self):
        result = self.trace("from agents import Agent\nif condition:\n    a = Agent(tools=[])\n    a.run('q')\n")
        self.assert_resolved(result)

    def test_stable_initializer_field_resolves(self):
        result = self.trace("from agents import Agent\nclass Service:\n    def __init__(self):\n        self.agent = Agent(tools=[])\n    def ask(self):\n        self.agent.run('q')\n")
        self.assert_resolved(result)
        self.assertEqual(result["target_expression"], "self.agent")

    def test_competing_field_write_prevents_resolved_constructor(self):
        result = self.trace("from agents import Agent\nclass Service:\n    def __init__(self):\n        self.agent = Agent(tools=[])\n    def replace(self, replacement):\n        self.agent = replacement\n    def ask(self):\n        self.agent.run('q')\n")
        self.assert_no_construction(result)

    def test_replacing_attribute_base_invalidates_its_former_field_constructor(self):
        result = self.trace("""
            from agents import Agent
            def ask(holder, replacement):
                holder.agent = Agent(tools=[])
                holder = replacement
                holder.agent.run('q')
        """, call_text="holder.agent.run('q')")
        self.assert_no_construction(result)

    def test_same_line_attribute_base_replacement_invalidates_old_field(self):
        result = self.trace("from agents import Agent\ndef ask(holder, replacement):\n    holder.agent = Agent(tools=[])\n    holder = replacement; holder.agent.run('q')\n",
                            call_text="holder.agent.run('q')")
        self.assert_no_construction(result)

    def test_replacing_any_nested_attribute_ancestor_invalidates_old_field(self):
        for ancestor in ("holder", "holder.connection", "holder.connection.client"):
            code = (
                "from agents import Agent\n"
                "def ask(holder, replacement):\n"
                "    holder.connection.client.agent = Agent(tools=[])\n"
                f"    {ancestor} = replacement\n"
                "    holder.connection.client.agent.run('q')\n"
            )
            for endpoint, result in self.public_associations(
                    code, call_text="holder.connection.client.agent.run('q')"):
                with self.subTest(ancestor=ancestor, endpoint=endpoint):
                    self.assert_no_construction(result)

    def test_same_line_nested_attribute_ancestor_replacement_invalidates_old_field(self):
        code = (
            "from agents import Agent\n"
            "def ask(holder, replacement):\n"
            "    holder.connection.client.agent = Agent(tools=[])\n"
            "    holder.connection = replacement; holder.connection.client.agent.run('q')\n"
        )
        for endpoint, result in self.public_associations(
                code, call_text="holder.connection.client.agent.run('q')"):
            with self.subTest(endpoint=endpoint):
                self.assert_no_construction(result)

    def test_distinct_initializer_fields_are_not_conflated(self):
        result = self.trace("from agents import Agent\nclass Service:\n    def __init__(self):\n        self.first = Agent(tools=[])\n        self.second = Agent(tools=None)\n    def ask(self):\n        self.second.run('q')\n")
        self.assert_resolved(result)
        self.assertEqual(self.argument(result, "tools")["value_state"], "none")

    def test_local_factory_substitutes_arguments_and_preserves_source_evidence(self):
        code = "from agents import Agent\ndef make(tools):\n    return Agent(tools=tools)\na = make([])\na.run('q')\n"
        result = self.trace(code)
        self.assert_resolved(result)
        arg = self.argument(result, "tools")
        self.assertEqual(arg["expression"], "tools")
        self.assertEqual(arg["value_state"], "empty")
        self.assertEqual((arg["evidence"]["line"], arg["evidence"]["col"], arg["evidence"]["end_col"]), (3, 23, 28))
        roles = [edge["role"] for edge in result["trace"]]
        self.assertIn("factory_call", roles)
        self.assertIn("factory_return", roles)

    def test_imported_factory_uses_its_original_file_evidence(self):
        factory = "from agents import Agent\ndef make(tools):\n    return Agent(tools=tools)\n"
        result = self.trace("from helpers import make\na = make(tools=[])\na.run('q')\n", files={"helpers.py": factory})
        self.assert_resolved(result)
        self.assertEqual(result["construction"]["file"], "helpers.py")
        self.assertEqual(result["construction"]["source_sha256"], hashlib.sha256(factory.encode()).hexdigest())
        self.assertEqual(self.argument(result, "tools")["value_state"], "empty")

    def test_factory_invocation_contexts_are_separate(self):
        code = "from agents import Agent\ndef make(tools):\n    return Agent(tools=tools)\na = make([])\nb = make(None)\na.run('q')\nb.run('q')\n"
        for name, expected in (("a", "empty"), ("b", "none")):
            with self.subTest(name=name):
                result = self.trace(code, call_text=f"{name}.run('q')")
                self.assert_resolved(result)
                self.assertEqual(self.argument(result, "tools")["value_state"], expected)

    def test_factory_formal_reassignment_supersedes_callers_collection(self):
        result = self.trace("""
            from agents import Agent
            def make(tools):
                tools = None
                return Agent(tools=tools)
            a = make([])
            a.run('q')
        """)
        self.assert_resolved(result)
        self.assertEqual(self.argument(result, "tools")["value_state"], "none")

    def test_factory_formal_reassignment_to_unknown_does_not_reuse_actual(self):
        result = self.trace("""
            from agents import Agent
            def make(tools):
                tools = unknown
                return Agent(tools=tools)
            a = make([])
            a.run('q')
        """)
        self.assert_resolved(result)
        self.assertEqual(self.argument(result, "tools")["value_state"], "unresolved")
        self.assertTrue(self.argument(result, "tools")["reasons"])

    def test_factory_reassigned_object_formal_does_not_reuse_actual_constructor(self):
        result = self.trace("""
            from agents import Agent
            def choose(agent):
                agent = unknown
                return agent
            a = choose(Agent(tools=[]))
            a.run('q')
        """)
        self.assert_no_construction(result)

    def test_factory_actual_collection_keeps_prior_mutation_uncertainty(self):
        result = self.trace("""
            from agents import Agent
            def make(tools):
                return Agent(tools=tools)
            actual = []
            actual.append(unknown)
            a = make(actual)
            a.run('q')
        """)
        self.assert_resolved(result)
        argument = self.argument(result, "tools")
        self.assertEqual(argument["value_state"], "unresolved")
        self.assertTrue(argument["reasons"])

    def test_factory_actual_collection_keeps_prior_escape_uncertainty(self):
        result = self.trace("""
            from agents import Agent
            def make(tools):
                return Agent(tools=tools)
            actual = []
            external(actual)
            a = make(tools=actual)
            a.run('q')
        """)
        self.assert_resolved(result)
        argument = self.argument(result, "tools")
        self.assertEqual(argument["value_state"], "unresolved")
        self.assertTrue(argument["reasons"])

    def test_factory_formal_mutation_before_construction_keeps_uncertainty(self):
        result = self.trace("""
            from agents import Agent
            def make(tools):
                tools.append(unknown)
                return Agent(tools=tools)
            a = make([])
            a.run('q')
        """)
        self.assert_resolved(result)
        argument = self.argument(result, "tools")
        self.assertEqual(argument["value_state"], "unresolved")
        self.assertTrue(argument["reasons"])

    def test_factory_formal_mutation_after_construction_keeps_known_object_and_uncertain_tools(self):
        code = """
            from agents import Agent
            def make(tools):
                agent = Agent(tools=tools)
                tools.append(unknown)
                return agent
            a = make([])
            a.run('q')
        """
        for endpoint, result in self.public_associations(code):
            with self.subTest(endpoint=endpoint):
                self.assert_resolved(result)
                tools = self.argument(result, "tools")
                self.assertEqual(tools["value_state"], "unresolved")
                self.assertTrue(tools["reasons"])

    def test_same_line_object_reassignment_before_use_invalidates_old_constructor(self):
        result = self.trace("from agents import Agent\ndef f():\n    a = Agent(tools=[]); a = unknown; a.run('q')\n",
                            call_text="a.run('q')")
        self.assert_no_construction(result)

    def test_same_line_binding_after_use_does_not_replace_prior_constructor(self):
        result = self.trace("from agents import Agent\ndef f():\n    a = Agent(tools=[]); a.run('q'); a = unknown\n",
                            call_text="a.run('q')")
        self.assert_resolved(result)
        self.assertEqual(self.argument(result, "tools")["value_state"], "empty")

    def test_same_line_factory_formal_reassignment_precedes_return(self):
        result = self.trace("from agents import Agent\ndef make(tools):\n    tools = None; return Agent(tools=tools)\na = make([])\na.run('q')\n")
        self.assert_resolved(result)
        self.assertEqual(self.argument(result, "tools")["value_state"], "none")

    def test_same_line_mutation_before_factory_call_keeps_uncertainty(self):
        result = self.trace("from agents import Agent\ndef make(tools):\n    return Agent(tools=tools)\nactual = []; actual.append(unknown); a = make(actual)\na.run('q')\n")
        self.assert_resolved(result)
        self.assertEqual(self.argument(result, "tools")["value_state"], "unresolved")

    def test_same_line_mutation_between_construction_and_invocation_keeps_tools_uncertain(self):
        code = (
            "from agents import Agent\n"
            "def ask():\n"
            "    tools = []\n"
            "    a = Agent(tools=tools); tools.append(unknown); a.run('q')\n"
        )
        for endpoint, result in self.public_associations(code, call_text="a.run('q')"):
            with self.subTest(endpoint=endpoint):
                self.assert_resolved(result)
                tools = self.argument(result, "tools")
                self.assertEqual(tools["value_state"], "unresolved")
                self.assertTrue(tools["reasons"])

    def test_recursive_or_multiple_return_factory_is_unresolved(self):
        factories = ["def make():\n    return make()\n",
                     "def make():\n    if condition:\n        return Agent(tools=[])\n    return Agent(tools=None)\n",
                     "def make(tools=[]):\n    return Agent(tools=tools)\n",
                     "def make(*args):\n    return Agent(tools=args)\n"]
        for factory in factories:
            with self.subTest(factory=factory):
                result = self.trace("from agents import Agent\n" + factory + "a = make()\na.run('q')\n")
                self.assert_no_construction(result)

    def test_binding_preserves_constructor_arguments_and_records_binding(self):
        for method in ("bind_tools", "bind_functions"):
            with self.subTest(method=method):
                result = self.trace(f"from agents import Agent\na = Agent(tools=None)\nb = a.{method}([])\nb.run('q')\n")
                self.assert_resolved(result)
                self.assertEqual(self.argument(result, "tools")["value_state"], "none")
                self.assertEqual(len(result["configuration_steps"]), 1)
                step = result["configuration_steps"][0]
                self.assertEqual(step["kind"], "binding")
                self.assertEqual(step["evidence"]["expression"], f"a.{method}([])")
                arg = step["arguments"][0]
                self.assertEqual(arg["position"], 0)
                self.assertIsNone(arg["keyword"])
                self.assertEqual(arg["inspection"], "tool_collection")
                self.assertEqual(arg["value_state"], "empty")

    def test_explicit_bind_keyword_is_recorded(self):
        result = self.trace("from agents import Agent\na = Agent(tools=None).bind(tools=[])\na.run('q')\n")
        self.assert_resolved(result)
        step = result["configuration_steps"][0]
        self.assertEqual(step["kind"], "binding")
        self.assertEqual(step["arguments"][0]["keyword"], "tools")
        self.assertEqual(step["arguments"][0]["value_state"], "empty")

    def test_collection_mutation_keeps_known_construction(self):
        result = self.trace("from agents import Agent\ntools = []\ntools.append(unknown)\na = Agent(tools=tools)\na.run('q')\n")
        self.assert_resolved(result)
        arg = self.argument(result, "tools")
        self.assertEqual(arg["value_state"], "unresolved")
        self.assertTrue(arg["reasons"])

    def test_collection_escape_keeps_known_construction(self):
        result = self.trace("from agents import Agent\ntools = []\nexternal(tools)\na = Agent(tools=tools)\na.run('q')\n")
        self.assert_resolved(result)
        self.assertEqual(self.argument(result, "tools")["value_state"], "unresolved")

    def test_runner_import_shadowing_never_activates_runner_adapter(self):
        bodies = ["Runner = other\nRunner.run(a, 'q')\n",
                  "def f(Runner):\n    Runner.run(a, 'q')\n",
                  "def f():\n    Runner.run(a, 'q')\n    Runner = other\n",
                  "class Runner: pass\nRunner.run(a, 'q')\n",
                  "def Runner(): pass\nRunner.run(a, 'q')\n"]
        for body in bodies:
            with self.subTest(body=body):
                result = self.trace("from agents import Agent, Runner\na = Agent(tools=[])\n" + body,
                                    call_text="Runner.run(a, 'q')")
                self.assertNotEqual(result["status"], "resolved")
                self.assertNotEqual(result["target_role"], "runner_argument")
                self.assertIsNone(result["framework"])

    def test_except_alias_shadows_imported_runner_in_handler(self):
        result = self.trace("""
            from agents import Agent, Runner
            a = Agent(tools=[])
            try:
                pass
            except Exception as Runner:
                Runner.run(a, 'q')
        """, call_text="Runner.run(a, 'q')")
        self.assertNotEqual(result["status"], "resolved")
        self.assertNotEqual(result["target_role"], "runner_argument")
        self.assertIsNone(result["framework"])

    def test_except_alias_shadows_imported_agent_in_handler(self):
        result = self.trace("""
            from agents import Agent
            try:
                pass
            except Exception as Agent:
                a = Agent(tools=[])
                a.run('q')
        """, call_text="a.run('q')")
        self.assertEqual(result["framework_status"], "unresolved")
        self.assertIsNone(result["framework"])

    def test_except_alias_shadows_imported_cast_in_handler(self):
        result = self.trace("""
            from agents import Agent
            from typing import cast
            try:
                pass
            except Exception as cast:
                a = cast(T, Agent(tools=[]))
                a.run('q')
        """, call_text="a.run('q')")
        self.assert_no_construction(result)

    def test_except_alias_shadows_typing_module_in_handler(self):
        result = self.trace("""
            from agents import Agent
            import typing
            try:
                pass
            except Exception as typing:
                a = typing.cast(T, Agent(tools=[]))
                a.run('q')
        """, call_text="a.run('q')")
        self.assert_no_construction(result)

    def test_agent_parameter_shadow_does_not_identify_external_framework(self):
        result = self.trace("from agents import Agent\ndef f(Agent):\n    a = Agent(tools=[])\n    a.run('q')\n")
        self.assertEqual(result["framework_status"], "unresolved")
        self.assertIsNone(result["framework"])

    def test_agent_import_reassignment_does_not_identify_external_framework(self):
        result = self.trace("from agents import Agent\nAgent = unknown\na = Agent(tools=[])\na.run('q')\n")
        self.assertEqual(result["framework_status"], "unresolved")
        self.assertIsNone(result["framework"])

    def test_cast_parameter_shadow_does_not_preserve_identity(self):
        result = self.trace("from agents import Agent\nfrom typing import cast\ndef f(cast):\n    a = cast(T, Agent(tools=[]))\n    a.run('q')\n")
        self.assert_no_construction(result)

    def test_later_local_cast_binding_obeys_python_lexical_scope(self):
        result = self.trace("from agents import Agent\nfrom typing import cast\ndef f():\n    a = cast(T, Agent(tools=[]))\n    a.run('q')\n    cast = other\n", call_text="a.run('q')")
        self.assert_no_construction(result)

    def test_repository_module_shadow_blocks_external_identity(self):
        for name in ("agents.py", "agents/__init__.py"):
            with self.subTest(name=name):
                result = self.trace("from agents import Agent, Runner\na = Agent(tools=[])\nRunner.run(a, 'q')\n", files={name: "# local SDK collision\n"})
                self.assertIsNone(result["framework"])
                self.assertNotEqual(result["target_role"], "runner_argument")

    def test_repository_typing_shadow_does_not_unwrap_cast(self):
        result = self.trace("from agents import Agent\nimport typing\na = typing.cast(T, Agent(tools=[]))\na.run('q')\n", files={"typing.py": "# local typing collision\n"})
        self.assert_no_construction(result)

    def test_repository_pydantic_module_shadow_blocks_external_identity(self):
        result = self.trace("from pydantic_ai import Agent\na = Agent(tools=[])\na.run('q')\n", files={"pydantic_ai.py": "# local framework collision\n"})
        self.assertEqual(result["framework_status"], "unresolved")
        self.assertIsNone(result["framework"])

    def test_analyze_call_attaches_association(self):
        analyzer, source, call, _ = self.fixture("from agents import Agent, Runner\na = Agent(tools=[])\nRunner.run(a, 'q')\n")
        result = analyzer.analyze_call(source, call)
        self.assertIn("object_association", result)
        self.assert_resolved(result["object_association"])
        self.assertEqual(result["object_association"]["target_role"], "runner_argument")

    def test_results_are_json_safe_deterministic_fresh_and_do_not_mutate_ast(self):
        for aliases in (0, 1, 4):
            with self.subTest(aliases=aliases):
                code = "from agents import Agent\na0 = Agent(tools=[])\n"
                code += "".join(f"a{i} = a{i-1}\n" for i in range(1, aliases + 1))
                code += f"a{aliases}.run('q')\n"
                analyzer, source, call, _ = self.fixture(code)
                original_ast = ast.dump(source.tree, include_attributes=True)
                first = trace_invocation(analyzer, source, call)
                self.assert_resolved(first)
                saved = copy.deepcopy(first)
                second = trace_invocation(analyzer, source, call)
                self.assertEqual(first, second)
                self.assertEqual(first, saved)
                self.assertEqual(json.loads(json.dumps(first)), first)
                self.assertEqual(ast.dump(source.tree, include_attributes=True), original_ast)
                second["reasons"].append("caller mutation")
                second["constructor_arguments"][0]["items"].append({"caller": "mutation"})
                self.assertEqual(first, saved)


if __name__ == "__main__":
    unittest.main()
