"""Independent contract tests using only synthetic source and temporary CSVs.

No fixture source is imported or executed. Run with unittest or pytest.
"""
import ast
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from pipeline import tool_regulation_associations as subject


TOOL_HEADER = "from langchain_core.tools import tool\n@tool\ndef search(query):\n    return query\n"
REGISTRY = TOOL_HEADER + "TOOLS = [search]\n"
FIELDS = ["call_id", "repo", "rel_path", "code_kind", "call_line", "enclosing_qname"]


def analyze(source, expression, *, saved="", occurrence=0):
    """Find a fixture call by its syntax, independent of the implementation."""
    raw = source.encode("utf-8") if isinstance(source, str) else source
    matches = sorted(
        (node for node in ast.walk(ast.parse(raw))
         if isinstance(node, ast.Call) and ast.unparse(node) == expression),
        key=lambda node: (node.lineno, node.col_offset),
    )
    node = matches[occurrence]
    return subject.analyze_call(raw, repo="owner/repo", rel_path="app.py",
                                call_line=node.lineno, call_col=node.col_offset,
                                saved_enclosing_qname=saved)


def frame_row(repo="owner/repo", path="app.py", line=1, col=0, kind="production"):
    return dict(call_id=f"{repo.replace('/', '_')}/{path}::{line}::{col}",
                repo=repo, rel_path=path, code_kind=kind, call_line=str(line),
                enclosing_qname="")


class SourceContractTests(unittest.TestCase):
    def assertUnknown(self, record):
        self.assertEqual(record["invocation_role"], "unknown")
        self.assertTrue(record["reasons"])

    def test_exact_coordinates_and_utf8_byte_columns(self):
        raw = 'é = 1; left(); right()\n'.encode("utf-8")
        for expression in ("left()", "right()"):
            record = analyze(raw, expression)
            self.assertEqual(record["source_match"], "exact")
            self.assertEqual(record["expression"], expression)
            self.assertEqual(record["source_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(record["owner_context"], "module")
            self.assertUnknown(record)
        for line, col in ((1, 7), (1, 9), (2, 0)):
            record = subject.analyze_call(raw, repo="owner/repo", rel_path="app.py",
                                         call_line=line, call_col=col)
            self.assertEqual(record["source_match"], "call_not_found")
            self.assertIsNone(record["expression"])
            self.assertIsNone(record["owner"])
            self.assertEqual(record["owner_context"], "unresolved")
        record = subject.analyze_call(b"factory().invoke(x)\n", repo="owner/repo",
                                     rel_path="app.py", call_line=1, call_col=0)
        self.assertEqual(record["source_match"], "call_not_found")
        self.assertIn("ambiguous_call_coordinate", record["reasons"])
        self.assertIsNone(record["expression"])
        self.assertIsNone(record["owner"])
        self.assertEqual(record["owner_context"], "unresolved")
        self.assertUnknown(record)

    def test_parse_and_encoding_errors_are_unresolved(self):
        for raw in (b"def broken(:\n", b"# coding: not-an-encoding\nf()\n", b"\xfff()\n"):
            with self.subTest(raw=raw):
                record = subject.analyze_call(raw, repo="owner/repo", rel_path="app.py",
                                             call_line=1, call_col=0)
                self.assertEqual(record["source_match"], "parse_error")
                self.assertEqual(record["owner_context"], "unresolved")
                self.assertIsNone(record["owner"])
                self.assertIsNone(record["expression"])
                self.assertUnknown(record)

    def test_api_rejects_invalid_coordinates_and_paths(self):
        base = dict(repo="owner/repo", rel_path="app.py", call_line=1, call_col=0)
        changes = [dict(call_line=0), dict(call_col=-1), dict(repo="../repo"),
                   dict(repo="owner/repo/extra"), dict(rel_path="../app.py"),
                   dict(rel_path="C:/app.py"), dict(rel_path="x\\app.py")]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                subject.analyze_call(b"f()\n", **(base | change))

    def test_nested_async_and_repeated_definition_owners(self):
        source = ("class Agent:\n"
                  "    async def outer(self):\n"
                  "        async def callback():\n"
                  "            await action()\n"
                  "        outer_call()\n"
                  "def repeat():\n    first()\n"
                  "def repeat():\n    second()\n")
        expected = [("action()", "Agent.outer.callback", 3, 4),
                    ("outer_call()", "Agent.outer", 2, 5),
                    ("first()", "repeat", 6, 7), ("second()", "repeat", 8, 9)]
        for expr, qname, start, end in expected:
            with self.subTest(expr=expr):
                record = analyze(source, expr)
                self.assertEqual(record["owner"], dict(qname=qname, line=start, end_line=end))
                self.assertEqual(record["owner_context"], "body")

    def test_definition_class_lambda_and_comprehension_boundaries(self):
        source = ("def outer():\n"
                  "    @decorate()\n"
                  "    def inner(x=default(), y: annotation() = None) -> result(): body()\n"
                  "    class Local(base()):\n"
                  "        class_call()\n"
                  "    callback = lambda: lambda_call()\n"
                  "    values = [element() for x in iterable()]\n")
        for expr in ("decorate()", "default()", "annotation()", "result()", "base()"):
            record = analyze(source, expr)
            self.assertIsNone(record["owner"], expr)
            self.assertEqual(record["owner_context"], "definition_time", expr)
        for expr, context in (("class_call()", "class_body"), ("lambda_call()", "lambda")):
            record = analyze(source, expr)
            self.assertIsNone(record["owner"])
            self.assertEqual(record["owner_context"], context)
        for expr, qname in (("body()", "outer.inner"), ("element()", "outer"), ("iterable()", "outer")):
            self.assertEqual(analyze(source, expr)["owner"]["qname"], qname)

    def test_saved_owner_comparison_preserves_original_name(self):
        source = "class Agent:\n    def run(self):\n        f()\n"
        for saved, result in (("Agent.run", "match"), ("module.Agent.run", "match"),
                              ("NotAgent.run", "mismatch"), ("run", "mismatch"),
                              ("Agent.other", "mismatch"), ("", "unavailable")):
            with self.subTest(saved=saved):
                record = analyze(source, "f()", saved=saved)
                self.assertEqual(record["owner_comparison"], result)
                self.assertEqual(record["saved_enclosing_qname"], saved)
        self.assertEqual(analyze("f()\n", "f()", saved="f")["owner_comparison"], "unavailable")

    def test_verified_decorator_aliases_and_async_tools(self):
        for decorator, definition, dispatch in (("@register", "def", "invoke"),
                                                 ('@register("named")', "async def", "ainvoke")):
            source = ("from langchain_core.tools import tool as register\n" + decorator +
                      f"\n{definition} search(query):\n    return query\n"
                      f"def run():\n    search.{dispatch}('q')\n")
            record = analyze(source, f"search.{dispatch}('q')")
            self.assertEqual(record["invocation_role"], "registered_tool_execution")
            self.assertGreaterEqual(len(record["evidence"]), 2)
            for item in record["evidence"]:
                self.assertTrue({"kind", "line", "expression"} <= item.keys())
                self.assertGreaterEqual(item["line"], 1)
                self.assertTrue(item["expression"])

    def test_registered_map_dispatch_and_bind_tools_registration(self):
        for collection in ("[search]", "(search,)"):
            source = (TOOL_HEADER + f"AVAILABLE = {collection}\n"
                      "model = llm.bind_tools(AVAILABLE)\n"
                      "def run(calls):\n"
                      "    dispatch = {entry.name: entry for entry in AVAILABLE}\n"
                      "    for call in calls:\n"
                      "        dispatch[call['name']].ainvoke(call['args'])\n")
            record = analyze(source, "dispatch[call['name']].ainvoke(call['args'])")
            self.assertEqual(record["invocation_role"], "registered_tool_execution")
            self.assertGreaterEqual(len(record["evidence"]), 4)

    def test_model_and_unsupported_receiver_calls_stay_unknown(self):
        for expression in ("llm.invoke('q')", "model.bind_tools(TOOLS).invoke('q')",
                           "search.run('q')", "alias.invoke('q')", "self.search.invoke('q')"):
            source = REGISTRY + "alias = search\ndef run(self):\n    " + expression + "\n"
            self.assertUnknown(analyze(source, expression))
        self.assertUnknown(analyze("@tool\ndef search(q):\n    return q\nsearch.invoke('q')\n",
                                   "search.invoke('q')"))

    def test_membership_guard_and_literal_join_preserve_registered_dispatch(self):
        for operator in ("in", "not in"):
            source = (REGISTRY + "def run(calls):\n"
                      "    tools = {item.name: item for item in TOOLS}\n"
                      "    for call in calls:\n"
                      "        tool_name = call['name']\n"
                      f"        if tool_name {operator} tools:\n"
                      "            message = 'Choose from: ' + ', '.join(tools)\n"
                      "        tools[tool_name].invoke(call['args'])\n")
            with self.subTest(operator=operator):
                record = analyze(source, "tools[tool_name].invoke(call['args'])")
                self.assertEqual(record["invocation_role"], "registered_tool_execution")
        for unsupported in ("separator.join(tools)", "join(tools)",
                            "', '.join(tools, extra)", "', '.join(tools, option=True)",
                            "name in tools in other", "name == tools"):
            source = (REGISTRY + "def run(name):\n"
                      "    tools = {item.name: item for item in TOOLS}\n"
                      f"    result = {unsupported}\n"
                      "    tools[name].invoke('q')\n")
            with self.subTest(unsupported=unsupported):
                self.assertUnknown(analyze(source, "tools[name].invoke('q')"))

    def test_loop_carried_map_mutations_after_dispatch_are_unknown(self):
        for mutation in ("tools['search'] = other", "del tools['search']",
                         "tools.update(other)", "tools.clear()", "tools = other",
                         "tools.attr = other", "del tools"):
            source = (REGISTRY + "def run(calls):\n"
                      "    tools = {item.name: item for item in TOOLS}\n"
                      "    for call in calls:\n"
                      "        tools[call['name']].invoke(call['args'])\n"
                      f"        {mutation}\n")
            with self.subTest(mutation=mutation):
                self.assertUnknown(analyze(source, "tools[call['name']].invoke(call['args'])"))

    def test_import_decorator_and_tool_shadows_are_rejected(self):
        sources = [TOOL_HEADER + "search = other\nsearch.invoke('q')\n",
                   TOOL_HEADER + "def search(q):\n    return q\nsearch.invoke('q')\n",
                   TOOL_HEADER + "del search\nsearch.invoke('q')\n",
                   TOOL_HEADER + "def run(search):\n    search.invoke('q')\n",
                   "from langchain_core.tools import tool\ntool = unknown\n@tool\ndef search(q):\n    return q\nsearch.invoke('q')\n",
                   "def run():\n    from langchain_core.tools import tool\n    @tool\n    def search(q):\n        return q\n    search.invoke('q')\n"]
        for source in sources:
            with self.subTest(source=source):
                self.assertUnknown(analyze(source, "search.invoke('q')"))

    def test_mixed_dynamic_and_unsupported_registry_shapes(self):
        collections = ("[]", "[search, other]", "[*extras, search]", "factory()", "[alias]")
        for collection in collections:
            source = (TOOL_HEADER + f"TOOLS = {collection}\n"
                      "def run():\n    tools = {x.name: x for x in TOOLS}\n    tools['s'].invoke('q')\n")
            with self.subTest(collection=collection):
                self.assertUnknown(analyze(source, "tools['s'].invoke('q')"))
        for construction in ("{x.name: x for x in TOOLS if x}",
                              "{x.name: x for x in TOOLS for y in TOOLS}",
                              "{x.name: other for x in TOOLS}"):
            source = REGISTRY + f"def run():\n    tools = {construction}\n    tools['s'].invoke('q')\n"
            self.assertUnknown(analyze(source, "tools['s'].invoke('q')"))

    def test_map_mutation_rebinding_escape_and_conditional_assignment(self):
        for statement in ("tools = other", "del tools", "tools['s'] = other",
                          "tools.attr = other", "tools.clear()", "consume(tools)"):
            source = (REGISTRY + "def run():\n    tools = {x.name: x for x in TOOLS}\n"
                      f"    {statement}\n    tools['s'].invoke('q')\n")
            with self.subTest(statement=statement):
                self.assertUnknown(analyze(source, "tools['s'].invoke('q')"))
        for body in ("    if flag:\n        tools = {x.name: x for x in TOOLS}\n    tools['s'].invoke('q')\n",
                     "    tools['s'].invoke('q')\n    tools = {x.name: x for x in TOOLS}\n",
                     "    tools = {x.name: x for x in TOOLS}\n    def inner():\n        tools['s'].invoke('q')\n"):
            self.assertUnknown(analyze(REGISTRY + "def run():\n" + body, "tools['s'].invoke('q')"))

    def test_registry_mutation_anywhere_and_parameter_shadow(self):
        for mutation in ("TOOLS = [search]", "del TOOLS", "TOOLS[0] = other",
                         "TOOLS.append(other)", "consume(TOOLS)"):
            source = (REGISTRY + "def run():\n    tools = {x.name: x for x in TOOLS}\n"
                      "    tools['s'].invoke('q')\n" + mutation + "\n")
            with self.subTest(mutation=mutation):
                self.assertUnknown(analyze(source, "tools['s'].invoke('q')"))
        source = REGISTRY + "def run(TOOLS):\n    tools = {x.name: x for x in TOOLS}\n    tools['s'].invoke('q')\n"
        self.assertUnknown(analyze(source, "tools['s'].invoke('q')"))


class RunnerContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.repos = self.root / "repos"
        self.repos.mkdir()
        self.frame = self.root / "frame.csv"
        self.output = self.root / "fresh"

    def write_frame(self, rows, *, bom=False, extra=()):
        with self.frame.open("w", encoding="utf-8-sig" if bom else "utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS + list(extra))
            writer.writeheader()
            writer.writerows(rows)

    def source(self, raw=b"f()\n", repo="owner/repo", path="app.py"):
        target = self.repos / repo.replace("/", "_") / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        return target

    def read_output(self, name):
        return json.loads((self.output / name).read_text(encoding="utf-8"))

    def test_outputs_preserve_bytes_kinds_hashes_and_manifest(self):
        raw = b"# coding: utf-8\r\nf()\r\ng()\r\nh()\r\n"
        source = self.source(raw)
        rows = [frame_row(line=line, kind=kind) for line, kind in
                ((2, "production"), (3, "test"), (4, "test_support"))]
        self.write_frame(rows, bom=True)
        frame_before = self.frame.read_bytes()
        subject.run_audit(self.frame, self.repos, self.output)
        self.assertEqual({p.name for p in self.output.iterdir()},
                         {"associations.json", "summary.json", "manifest.json"})
        associations = self.read_output("associations.json")
        self.assertEqual({r["call_id"]: r["code_kind"] for r in associations},
                         {r["call_id"]: r["code_kind"] for r in rows})
        summary = self.read_output("summary.json")
        self.assertEqual(summary["total_calls"], 3)
        self.assertEqual(summary["roles"], {"unknown": 3})
        self.assertEqual(summary["source_matches"], {"exact": 3})
        self.assertEqual(summary["owner_mismatches"], 0)
        self.assertEqual(summary["selection"], dict(limit_repos=None, selected_repos=["owner/repo"], subset=False, full_calls=3))
        manifest = self.read_output("manifest.json")
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["frame_sha256"], hashlib.sha256(frame_before).hexdigest())
        self.assertEqual(manifest["source_files"], [dict(repo="owner/repo", rel_path="app.py", sha256=hashlib.sha256(raw).hexdigest())])
        for name in ("associations.json", "summary.json"):
            self.assertEqual(manifest["output_sha256"][name], hashlib.sha256((self.output / name).read_bytes()).hexdigest())
        self.assertTrue(manifest["limitations"])
        self.assertEqual(source.read_bytes(), raw)
        self.assertEqual(self.frame.read_bytes(), frame_before)

    def test_missing_parse_error_and_unmatched_source_records(self):
        self.source(b"def broken(:\n", path="broken.py")
        self.source(b"x = 1\n", path="no_call.py")
        self.write_frame([frame_row(path=path) for path in ("missing.py", "broken.py", "no_call.py")])
        subject.run_audit(self.frame, self.repos, self.output)
        records = {r["rel_path"]: r for r in self.read_output("associations.json")}
        for path, state in (("missing.py", "source_unresolved"), ("broken.py", "parse_error"), ("no_call.py", "call_not_found")):
            record = records[path]
            self.assertEqual(record["source_match"], state)
            self.assertEqual(record["owner_context"], "unresolved")
            self.assertIsNone(record["expression"])
            self.assertIsNone(record["owner"])
            self.assertEqual(record["owner_comparison"], "unavailable")
            self.assertEqual(record["invocation_role"], "unknown")
            self.assertTrue(record["reasons"])
        self.assertIsNone(records["missing.py"]["source_sha256"])

    def test_existing_output_is_refused_before_inputs(self):
        for directory in (False, True):
            with self.subTest(directory=directory):
                if directory:
                    self.output.mkdir()
                    sentinel = self.output / "keep.txt"
                    sentinel.write_text("historical", encoding="utf-8")
                else:
                    self.output.write_text("historical", encoding="utf-8")
                    sentinel = self.output
                with self.assertRaises(Exception) as error:
                    subject.run_audit(self.root / "absent.csv", self.repos, self.output)
                self.assertRegex(str(error.exception).lower(), "exist|output")
                self.assertEqual(sentinel.read_text(encoding="utf-8"), "historical")
                if directory:
                    sentinel.unlink()
                    self.output.rmdir()
                else:
                    self.output.unlink()

    def test_invalid_rows_fail_before_output_even_outside_subset(self):
        valid = frame_row(repo="a/first") | {"call_col": "0"}
        invalid = [dict(call_id=""), dict(call_id="wrong/app.py::1::0"),
                   dict(call_line="2"), dict(call_col="1"), dict(code_kind="runtime"),
                   dict(repo="../last"), dict(rel_path="../app.py"),
                   dict(rel_path="a//app.py"), dict(rel_path="./app.py"),
                   dict(rel_path="a\\app.py"), dict(rel_path="a:app.py"),
                   dict(rel_path="/app.py"), dict(rel_path="a\x01.py")]
        for change in invalid:
            row = frame_row(repo="z/last") | {"call_col": "0"} | change
            with self.subTest(change=change):
                self.write_frame([valid, row], extra=("call_col",))
                with self.assertRaises(Exception):
                    subject.run_audit(self.frame, self.repos, self.output, limit_repos=1)
                self.assertFalse(self.output.exists())
        self.write_frame([valid, valid], extra=("call_col",))
        with self.assertRaises(Exception):
            subject.run_audit(self.frame, self.repos, self.output)
        self.assertFalse(self.output.exists())

    def test_subset_selects_sorted_repos_and_empty_frame_is_supported(self):
        self.write_frame([frame_row(repo="z/last"), frame_row(repo="a/first"),
                          frame_row(repo="a/first", line=2)])
        subject.run_audit(self.frame, self.repos, self.output, limit_repos=1)
        summary = self.read_output("summary.json")
        self.assertEqual(summary["total_calls"], 2)
        self.assertEqual(summary["selection"], dict(limit_repos=1, selected_repos=["a/first"], subset=True, full_calls=3))
        self.output = self.root / "empty"
        self.write_frame([])
        subject.run_audit(self.frame, self.repos, self.output)
        self.assertEqual(self.read_output("associations.json"), [])
        summary = self.read_output("summary.json")
        self.assertEqual(summary["roles"], {})
        self.assertEqual(summary["source_matches"], {})
        self.assertEqual(summary["selection"], dict(limit_repos=None, selected_repos=[], subset=False, full_calls=0))

    def test_cli_required_paths_limits_errors_and_success(self):
        for args in ([], ["--frame-csv", "x", "--repos-dir", "y", "--output", "z", "--limit-repos", "0"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                subject.main(args)
            self.assertEqual(error.exception.code, 2)
        args = ["--frame-csv", str(self.frame), "--repos-dir", str(self.repos), "--output", str(self.output)]
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.assertEqual(subject.main(args), 1)
        self.assertTrue(stderr.getvalue().strip())
        self.assertFalse(self.output.exists())
        self.write_frame([])
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(subject.main(args), 0)
        self.assertEqual(json.loads(stdout.getvalue())["total_calls"], 0)


if __name__ == "__main__":
    unittest.main()
