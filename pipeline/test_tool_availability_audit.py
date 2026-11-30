import ast
from pathlib import Path
import tempfile
import unittest

from pipeline.tool_availability_audit import Analyzer, Source, text


class ToolAvailabilityTests(unittest.TestCase):
    def analyze(self, code, expression):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'app.py'
            path.write_text(code, encoding='utf-8')
            analyzer = Analyzer(root)
            src = analyzer.load(path)
            node = next(n for n in src.calls if text(n) == expression)
            return analyzer.analyze_call(src, node)

    def test_bound_receiver_and_alias(self):
        result = self.analyze('m = LLM()\nbound = m.bind_tools([search])\nalias = bound\nalias.invoke("x")', 'alias.invoke(\'x\')')
        self.assertEqual(result['status'], 'identified_nonempty_collection')
        self.assertEqual(result['configurations'][0]['collection']['items'][0]['label'], 'search')

    def test_constructor_and_empty_override(self):
        result = self.analyze('a = Agent(tools=[search])\na.run("x", tools=[])', "a.run('x', tools=[])")
        self.assertEqual(result['status'], 'explicit_empty_or_none')
        self.assertEqual(result['configurations'][0]['route'], 'invocation_argument')

    def test_dynamic_and_none(self):
        self.assertEqual(self.analyze('a.run("x", tools=dynamic)', "a.run('x', tools=dynamic)")['status'],
                         'configured_collection_unresolved')
        self.assertEqual(self.analyze('a.run("x", tools=None)', "a.run('x', tools=None)")['status'],
                         'explicit_empty_or_none')

    def test_branch_is_unresolved(self):
        result = self.analyze('if enabled:\n a = Agent(tools=[search])\na.run("x")', "a.run('x')")
        self.assertEqual(result['status'], 'configured_collection_unresolved')

    def test_same_conditional_arm_dominates_use(self):
        result = self.analyze('if __name__ == "__main__":\n a = Agent(tools=[search])\n a.run("x")', "a.run('x')")
        self.assertEqual(result['status'], 'identified_nonempty_collection')

    def test_documented_positional_factory_and_alias(self):
        result = self.analyze('from langgraph.prebuilt import create_react_agent as build\na = build(m, [search])\na.invoke("x")', "a.invoke('x')")
        self.assertEqual(result['status'], 'identified_nonempty_collection')

    def test_rebound_global_is_uncertain(self):
        result = self.analyze('a = Agent(tools=[first])\ndef run():\n a.run("x")\na = Agent(tools=[second])', "a.run('x')")
        self.assertEqual(result['status'], 'configured_collection_unresolved')

    def test_mutated_list_and_alias_are_unresolved(self):
        for change in ('tools.clear()', 'other = tools\nother.clear()', 'mutate(tools)', 'del tools'):
            with self.subTest(change=change):
                result = self.analyze('tools = [search]\n' + change + '\na.run("x", tools=tools)',
                                      "a.run('x', tools=tools)")
                self.assertEqual(result['status'], 'configured_collection_unresolved')

    def test_mutation_after_construction(self):
        for mutation in ('tools.clear()', 'mutate(tools)'):
            result = self.analyze('tools = [search]\na = Agent(tools=tools)\n' + mutation + '\na.run("x")', "a.run('x')")
            self.assertEqual(result['status'], 'configured_collection_unresolved')

    def test_global_receiver_present_read_is_not_mutation(self):
        result = self.analyze('a = Agent(tools=[search])\ndef run():\n a.run("x")', "a.run('x')")
        self.assertEqual(result['status'], 'identified_nonempty_collection')

    def test_reassignment_and_parameter_shadow(self):
        self.assertEqual(self.analyze('a = Agent(tools=[search])\na = unrelated\na.run("x")',
                                     "a.run('x')")['status'], 'no_identified_configuration')
        self.assertEqual(self.analyze('tools = [search]\ndef f(tools):\n a.run("x", tools=tools)',
                                     "a.run('x', tools=tools)")['status'], 'configured_collection_unresolved')

    def test_kwargs_and_pipeline(self):
        self.assertEqual(self.analyze('opts = {"tools": [search]}\na.run("x", **opts)',
                                     "a.run('x', **opts)")['status'], 'identified_nonempty_collection')
        self.assertEqual(self.analyze('m = LLM().bind_tools([search])\nchain = prompt | m\nchain.invoke("x")',
                                     "chain.invoke('x')")['status'], 'identified_nonempty_collection')

    def test_unrelated_config_does_not_attach(self):
        result = self.analyze('unused = Agent(tools=[search])\nother.run("x")', "other.run('x')")
        self.assertEqual(result['status'], 'no_identified_configuration')

    def test_factory_parameter_substitution(self):
        result = self.analyze('def build(t):\n return Agent(tools=t)\na = build([search])\na.run("x")', "a.run('x')")
        self.assertEqual(result['status'], 'identified_nonempty_collection')

    def test_imported_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'settings.py').write_text('TOOLS = [search]\n', encoding='utf-8')
            (root / 'app.py').write_text('from settings import TOOLS\na = Agent(tools=TOOLS)\na.run("x")', encoding='utf-8')
            analyzer = Analyzer(root)
            src = analyzer.load(root / 'app.py')
            node = next(n for n in src.calls if text(n) == "a.run('x')")
            self.assertEqual(analyzer.analyze_call(src, node)['status'], 'identified_nonempty_collection')


if __name__ == '__main__':
    unittest.main()
