import ast
import unittest

from pipeline.input_detector_labels import ACTIONS, payload_match


def evidence(expr, name, role="argument", path=(), assignments=None):
    call = ast.parse(expr, mode="eval").body
    return payload_match(call, call.func.attr, {"role": role, "variable": name},
                         {"path": path}, assignments or {})


class InputPayloadTests(unittest.TestCase):
    def test_only_stops_and_input_changes_qualify(self):
        self.assertEqual(ACTIONS, {"early_exit", "conditional_reassignment"})

    def test_payload_and_configuration_in_same_call(self):
        expr = "agent.run(input=user_message, config=settings)"
        self.assertEqual(evidence(expr, "user_message"), ["input"])
        self.assertEqual(evidence(expr, "settings"), [])

    def test_receiver_only(self):
        self.assertEqual(evidence("crew.kickoff()", "crew", role="receiver"), [])

    def test_dict_key_and_variable_are_distinct(self):
        expr = "agent.invoke({'messages': msgs, 'metadata': settings})"
        self.assertEqual(evidence(expr, "msgs"), ["positional_0"])
        self.assertEqual(evidence(expr, "settings"), [])

    def test_assignment_chain(self):
        link = dict(assignment=12, variable="prompt", upstream="text")
        defs = {(12, "prompt"): [ast.parse("f'Question: {text}'", mode="eval").body]}
        self.assertEqual(evidence("agent.invoke(prompt)", "prompt", path=[link], assignments=defs),
                         ["positional_0"])
        defs[12, "prompt"] = [ast.parse("opaque(text)", mode="eval").body]
        self.assertEqual(evidence("agent.invoke(prompt)", "prompt", path=[link], assignments=defs), [])
