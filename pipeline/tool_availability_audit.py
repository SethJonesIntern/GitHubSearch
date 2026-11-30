"""Conservative source linkage of tool lists to the frozen framework call frame.

No application code is imported or executed. See specs/tool-availability-audit.spec.md.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import warnings

ROOT = Path(__file__).resolve().parent.parent
KEYS = {'tools', 'functions', 'toolsets', 'available_functions', 'external_mcp_tools',
        'mcp_tool_list', 'function_list', 'external_functions', 'agent_tools', 'planning_tools'}
BUILDERS = {'Agent', 'AssistantAgent', 'ConversableAgent', 'CodeAgent', 'ToolCallingAgent',
            'AgentExecutor', 'OpenAIAgent', 'ReActAgent', 'FunctionCallingAgent', 'ReAct',
            'LlmAgent', 'OpenAIChatGenerator', 'OllamaChatGenerator', 'ChatOpenAI',
            'ChatAnthropic', 'ChatGoogleGenerativeAI', 'DeepResearcherAgent',
            'ShallowResearcherAgent', 'create_agent', 'create_react_agent',
            'create_tool_calling_agent', 'create_openai_functions_agent',
            'initialize_agent', 'create_deep_agent', 'as_agent', 'from_tools',
            'create_extractor', 'create_supervisor', 'create_swarm'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text(node):
    return ast.unparse(node) if node is not None else ''


def unknown(reason, trace=()):
    return {'state': 'unresolved', 'items': [], 'reasons': [reason], 'trace': list(trace)}


class Source:
    def __init__(self, path, raw, repo_root):
        self.path, self.repo_root = Path(path), Path(repo_root)
        self.hash = hashlib.sha256(raw).hexdigest()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', SyntaxWarning)
            self.tree = ast.parse(raw, filename=str(path))
        self.parents = {c: n for n in ast.walk(self.tree) for c in ast.iter_child_nodes(n)}
        self.nodes = list(ast.walk(self.tree))
        self.scopes = {}
        self.defs = defaultdict(list)
        for n in self.nodes:
            s = self.scope(n)
            self.scopes[n] = s
            if isinstance(n, (ast.Assign, ast.AnnAssign, ast.NamedExpr, ast.AugAssign)):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                for target in targets:
                    if isinstance(target, (ast.Name, ast.Attribute, ast.Subscript)):
                        self.defs[(s, text(target))].append(n)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.defs[(s, n.name)].append(n)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                for alias in n.names:
                    self.defs[(s, alias.asname or alias.name.split('.')[0])].append(n)
        self.calls = [n for n in self.nodes if isinstance(n, ast.Call)]
        self.call_expressions = None

    def scope(self, node):
        p = self.parents.get(node)
        while p is not None:
            if isinstance(p, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                return p
            p = self.parents.get(p)
        return self.tree

    def conditional(self, node, use=None):
        p = self.parents.get(node)
        while p is not None and p is not self.scopes.get(node, self.scope(node)):
            if isinstance(p, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar,
                              ast.With, ast.AsyncWith, ast.Match, ast.IfExp)):
                if use is not None and isinstance(p, (ast.If, ast.With, ast.AsyncWith)):
                    # A definition earlier in the same straight-line arm is
                    # reached whenever the later use in that arm is reached.
                    def arm(n):
                        while n in self.parents and self.parents[n] is not p:
                            n = self.parents[n]
                        for field, value in ast.iter_fields(p):
                            if isinstance(value, list) and n in value:
                                return field
                        return None
                    if arm(node) is not None and arm(node) == arm(use):
                        p = self.parents.get(p)
                        continue
                return True
            p = self.parents.get(p)
        return False

    def evidence(self, node, role):
        return {'file': str(self.path.relative_to(self.repo_root)).replace('\\', '/'),
                'line': getattr(node, 'lineno', 0), 'role': role,
                'col': getattr(node, 'col_offset', 0),
                'end_line': getattr(node, 'end_lineno', getattr(node, 'lineno', 0)),
                'end_col': getattr(node, 'end_col_offset', 0),
                'expression': text(node), 'source_sha256': self.hash}

    def binding(self, node):
        name, scope = text(node), self.scopes[node]
        point = (node.lineno, node.col_offset)
        start_scope = scope
        while scope is not None:
            defs = self.defs.get((scope, name), [])
            eligible = [d for d in defs if (d.lineno, d.col_offset) < point]
            if isinstance(scope, ast.Module) and not isinstance(start_scope, ast.Module):
                eligible = defs  # runtime global read; flag conditional definitions below
            if eligible:
                d = max(eligible, key=lambda n: (n.lineno, n.col_offset))
                return d
            if defs and scope is start_scope:
                return None  # a later local assignment shadows an outer binding
            if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                params = scope.args.posonlyargs + scope.args.args + scope.args.kwonlyargs
                params += [x for x in (scope.args.vararg, scope.args.kwarg) if x]
                if name.split('.')[0] in {x.arg for x in params} and not name.startswith(('self.', 'cls.')):
                    return None
            scope = self.scope(scope) if scope is not self.tree else None
            if isinstance(scope, ast.ClassDef):
                scope = self.scope(scope)  # methods do not lexically close over class bodies
        # Stable literal initializer fields can be traced, but competing method
        # writes make the receiver state unresolved.
        if name.startswith(('self.', 'cls.')):
            owner = start_scope
            while owner is not self.tree and not isinstance(owner, ast.ClassDef):
                owner = self.scope(owner)
            if isinstance(owner, ast.ClassDef):
                candidates = []
                for (s, key), ds in self.defs.items():
                    if key == name and self.scope(s) is owner:
                        candidates.extend(ds)
                if len(candidates) == 1:
                    d = candidates[0]
                    if getattr(self.scopes[d], 'name', '') == '__init__':
                        return d
        return None


class Analyzer:
    def __init__(self, repo_root):
        self.repo_root = Path(repo_root).resolve()
        self.sources = {}
        self.failures = {}

    def load(self, path):
        path = Path(path).resolve()
        if not path.is_relative_to(self.repo_root):
            return None
        if path not in self.sources and path not in self.failures:
            try:
                self.sources[path] = Source(path, path.read_bytes(), self.repo_root)
            except (OSError, SyntaxError, ValueError) as e:
                self.failures[path] = type(e).__name__
        return self.sources.get(path)

    def imported(self, src, node, binding):
        name = text(node)
        first, _, rest = name.partition('.')
        if isinstance(binding, ast.ImportFrom):
            alias = next((a for a in binding.names if (a.asname or a.name) == first), None)
            if alias is None:
                return None
            symbol = alias.name + ('.' + rest if rest else '')
            module = binding.module or ''
            if binding.level:
                base = src.path.parent
                for _ in range(binding.level - 1):
                    base = base.parent
                bases = [base]
            else:
                bases = [src.path.parent, self.repo_root, self.repo_root / 'src']
                bases += [p for p in src.path.parents if p.is_relative_to(self.repo_root)]
        elif isinstance(binding, ast.Import):
            alias = next((a for a in binding.names if (a.asname or a.name.split('.')[0]) == first), None)
            if alias is None or not rest:
                return None
            module, symbol = alias.name, rest
            bases = [src.path.parent, self.repo_root, self.repo_root / 'src']
        else:
            return None
        for base in dict.fromkeys(bases):
            stem = base.joinpath(*module.split('.')) if module else base
            paths = [stem.with_suffix('.py'), stem / '__init__.py']
            if not module:
                paths = [stem / '__init__.py']
            for path in paths:
                if not path.is_file():
                    continue
                other = self.load(path)
                if other is None:
                    continue
                if '.' not in symbol:
                    ds = other.defs.get((other.tree, symbol), [])
                    if len(ds) == 1:
                        return other, ds[0]
            # `from . import tools` or a package-exported submodule
            if '.' in symbol:
                mod, _, attr = symbol.rpartition('.')
                path = stem.joinpath(*mod.split('.')).with_suffix('.py')
                if path.is_file():
                    other = self.load(path)
                    ds = other.defs.get((other.tree, attr), []) if other else []
                    if len(ds) == 1:
                        return other, ds[0]
        return None

    def resolve(self, src, node, substitutions=None, seen=frozenset()):
        substitutions = substitutions or {}
        if isinstance(node, ast.Name) and node.id in substitutions:
            return substitutions[node.id]
        token = (str(src.path), id(node))
        if token in seen or len(seen) > 24:
            return src, node, ['cycle_or_depth_limit'], []
        seen = seen | {token}
        if isinstance(node, (ast.Name, ast.Attribute)):
            binding = src.binding(node)
            if binding is None and isinstance(node, ast.Attribute):
                # Import aliases are recorded by their root name.
                root = node
                while isinstance(root, ast.Attribute):
                    root = root.value
                if isinstance(root, ast.Name):
                    binding = src.binding(root)
            if binding is not None:
                trace = [src.evidence(binding, 'binding')]
                reasons = ['conditional_binding'] if src.conditional(binding, node) else []
                scope = src.scopes[binding]
                if scope is src.tree and src.scopes[node] is not src.tree:
                    ds = src.defs.get((scope, text(node)), [])
                    if len(ds) > 1 or binding.lineno > node.lineno:
                        reasons.append('runtime_global_binding_order_unresolved')
                if isinstance(binding, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                    if binding.value is None:
                        return src, node, ['missing_value'], trace
                    other, value, more, edges = self.resolve(src, binding.value, substitutions, seen)
                    # Changes through aliases/containers and unknown mutators are
                    # retained as uncertainty rather than trusted literal state.
                    ancestors = set()
                    ancestor = node
                    while ancestor in src.parents:
                        ancestor = src.parents[ancestor]
                        ancestors.add(ancestor)
                    for n in src.nodes:
                        if n in ancestors:
                            continue  # the present read is not a preceding escape
                        end = ((node.lineno, node.col_offset) if src.scopes[binding] is src.scopes[node]
                               else (float('inf'), float('inf')))
                        point = (getattr(n, 'lineno', 0), getattr(n, 'col_offset', 0))
                        if not ((binding.lineno, binding.col_offset) < point < end):
                            continue
                        if src.scopes[n] not in (src.scopes[node], src.scopes[binding]):
                            continue
                        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and text(n.func.value) == text(node):
                            reasons.append('collection_or_receiver_method_between_definition_and_use')
                        if isinstance(n, ast.Call) and any(text(a) == text(node) for a in
                                list(n.args) + [k.value for k in n.keywords]):
                            reasons.append('unknown_call_argument_between_definition_and_use')
                        if isinstance(n, ast.Delete) and any(text(t) == text(node) for t in n.targets):
                            reasons.append('deleted_binding')
                        if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                            if any(isinstance(t, ast.Subscript) and text(t.value) == text(node) for t in targets):
                                reasons.append('container_mutation')
                            if getattr(n, 'value', None) is not None and text(n.value) == text(node):
                                reasons.append('alias_escape_between_definition_and_use')
                    return other, value, reasons + more, trace + edges
                if isinstance(binding, (ast.Import, ast.ImportFrom)):
                    result = self.imported(src, node, binding)
                    if result:
                        other, d = result
                        if isinstance(d, (ast.Assign, ast.AnnAssign)) and d.value is not None:
                            a, b, rs, es = self.resolve(other, d.value, {}, seen)
                            return a, b, reasons + rs, trace + [other.evidence(d, 'imported_definition')] + es
                        return other, d, reasons, trace + [other.evidence(d, 'imported_definition')]
                return src, binding, reasons, trace
        return src, node, [], []

    def item(self, src, node):
        record = {'label': text(node), 'kind': type(node).__name__,
                  'file': str(src.path.relative_to(self.repo_root)).replace('\\', '/')}
        if isinstance(node, ast.Dict):
            fields = {k.value: v for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant)}
            fun = fields.get('function')
            if isinstance(fun, ast.Dict):
                fields = {k.value: v for k, v in zip(fun.keys, fun.values) if isinstance(k, ast.Constant)}
            name = fields.get('name')
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                record.update(label=name.value, kind='declared_name')
            elif isinstance(fields.get('type'), ast.Constant):
                record.update(label=str(fields['type'].value), kind='declared_type')
        elif isinstance(node, ast.Call):
            record.update(label=text(node.func), kind='tool_factory')
            for kw in node.keywords:
                if kw.arg == 'name' and isinstance(kw.value, ast.Constant):
                    record.update(label=str(kw.value.value), kind='declared_name')
        elif isinstance(node, (ast.Name, ast.Attribute)):
            other, resolved, reasons, trace = self.resolve(src, node)
            if isinstance(resolved, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                record['definition_file'] = str(other.path.relative_to(self.repo_root)).replace('\\', '/')
                record['definition_line'] = resolved.lineno
                record['definition_name'] = resolved.name
                record['kind'] = 'class_reference' if isinstance(resolved, ast.ClassDef) else 'function_reference'
        return record

    def collection(self, src, node, substitutions=None, seen=frozenset()):
        if node is None:
            return unknown('missing_collection')
        other, value, reasons, trace = self.resolve(src, node, substitutions, seen)
        token = (str(other.path), id(value))
        if token in seen or len(seen) > 24:
            return unknown('cycle_or_depth_limit', trace)
        seen = seen | {token}
        if isinstance(value, (ast.List, ast.Tuple, ast.Set)):
            items, extras = [], []
            for n in value.elts:
                if isinstance(n, ast.Starred):
                    expanded = self.collection(other, n.value, substitutions, seen)
                    items.extend(expanded['items'])
                    extras.extend(expanded['reasons'])
                    trace.extend(expanded['trace'])
                else:
                    items.append(self.item(other, n))
            return {'state': 'unresolved' if reasons or extras else ('nonempty' if items else 'empty'),
                    'items': items, 'reasons': sorted(set(reasons + extras)),
                    'trace': trace + [other.evidence(value, 'tool_collection')]}
        if isinstance(value, ast.Constant) and value.value is None:
            return {'state': 'unresolved' if reasons else 'none', 'items': [],
                    'reasons': reasons, 'trace': trace + [other.evidence(value, 'tool_collection')]}
        if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
            left = self.collection(other, value.left, substitutions, seen)
            right = self.collection(other, value.right, substitutions, seen)
            rs = reasons + left['reasons'] + right['reasons']
            items = left['items'] + right['items']
            return {'state': 'unresolved' if rs else ('nonempty' if items else 'empty'),
                    'items': items, 'reasons': sorted(set(rs)),
                    'trace': trace + left['trace'] + right['trace']}
        if isinstance(value, ast.Subscript) and isinstance(value.slice, ast.Constant):
            base_src, base, rs, es = self.resolve(other, value.value, substitutions, seen)
            if isinstance(base, ast.Dict):
                for k, v in zip(base.keys, base.values):
                    if isinstance(k, ast.Constant) and k.value == value.slice.value:
                        result = self.collection(base_src, v, substitutions, seen)
                        result['reasons'] += reasons + rs
                        result['trace'] = trace + es + result['trace']
                        if result['reasons']:
                            result['state'] = 'unresolved'
                        return result
        return {'state': 'unresolved', 'items': [], 'reasons': sorted(set(reasons + ['dynamic_collection'])),
                'trace': trace + [other.evidence(value, 'unresolved_collection')]}

    def parameters(self, src, node, substitutions=None):
        found = []
        for kw in node.keywords:
            if kw.arg in KEYS:
                found.append((kw.arg, src, kw.value, []))
            elif kw.arg is None:
                other, value, reasons, trace = self.resolve(src, kw.value, substitutions)
                if isinstance(value, ast.Dict):
                    for k, v in zip(value.keys, value.values):
                        if isinstance(k, ast.Constant) and k.value in KEYS:
                            found.append((k.value, other, v, reasons))
        return found

    def api_name(self, src, node):
        terminal = text(node).rsplit('.', 1)[-1]
        root = node
        while isinstance(root, ast.Attribute):
            root = root.value
        if isinstance(root, ast.Name):
            binding = src.binding(root)
            if isinstance(binding, (ast.Import, ast.ImportFrom)):
                for alias in binding.names:
                    if (alias.asname or alias.name.split('.')[0]) == root.id:
                        if isinstance(binding, ast.ImportFrom):
                            qualified = (binding.module or '') + '.' + alias.name
                        else:
                            qualified = alias.name
                        if isinstance(node, ast.Attribute):
                            qualified += text(node)[len(root.id):]
                        return qualified.rsplit('.', 1)[-1], qualified
        return terminal, ''

    def agent(self, src, node, substitutions=None, seen=frozenset()):
        substitutions = substitutions or {}
        other, value, reasons, trace = self.resolve(src, node, substitutions, seen)
        token = (str(other.path), id(value))
        if token in seen or len(seen) > 24:
            return []
        seen = seen | {token}
        result = []
        if isinstance(value, ast.Call):
            terminal, qualified = self.api_name(other, value.func)
            params = self.parameters(other, value, substitutions)
            # Version-sensitive positional routes are restricted to explicit
            # imports from the documented framework family.
            position = None
            if qualified.startswith(('langchain.', 'langchain_classic.', 'langgraph.')):
                position = {'create_agent': 1, 'create_react_agent': 1,
                            'create_tool_calling_agent': 1, 'create_openai_functions_agent': 1,
                            'initialize_agent': 0}.get(terminal)
            if position is not None and len(value.args) > position and not params:
                params.append(('tools', other, value.args[position], []))
            if terminal in {'bind_tools', 'bind_functions'} and value.args:
                params.append(('tools' if terminal == 'bind_tools' else 'functions', other, value.args[0], []))
            allowed = terminal in BUILDERS or terminal in {'bind_tools', 'bind_functions', 'bind'}
            if allowed:
                for key, mod, expr, rs in params:
                    collection = self.collection(mod, expr, substitutions)
                    collection['reasons'] = sorted(set(collection['reasons'] + reasons + rs))
                    if collection['reasons']:
                        collection['state'] = 'unresolved'
                    result.append({'route': 'binding' if terminal in {'bind_tools', 'bind_functions', 'bind'} else 'construction',
                                   'parameter': key, 'collection': collection,
                                   'configured_tool_choice': [text(k.value) for k in value.keywords if k.arg in {'tool_choice', 'function_call'}],
                                   'trace': trace + [other.evidence(value, 'receiver_configuration')]})
                if result:
                    return result
            # Fluent configuration methods preserve a previously traced receiver,
            # but arbitrary unknown wrappers do not.
            if isinstance(value.func, ast.Attribute) and terminal in {'with_config', 'with_retry', 'with_fallbacks'}:
                result = self.agent(other, value.func.value, substitutions, seen)
            # Local factory functions: inspect only unconditional returns in that
            # exact function, substituting arguments. Never execute the function.
            fsrc, fn, frs, ftrace = self.resolve(other, value.func, substitutions, seen)
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                bound = dict(substitutions)
                positional = fn.args.posonlyargs + fn.args.args
                for formal, actual in zip(positional, value.args):
                    bound[formal.arg] = (other, actual, [], [])
                for kw in value.keywords:
                    if kw.arg:
                        bound[kw.arg] = (other, kw.value, [], [])
                returns = [n for n in ast.walk(fn) if isinstance(n, ast.Return) and fsrc.scopes[n] is fn]
                if len(returns) == 1 and not fsrc.conditional(returns[0]) and returns[0].value is not None:
                    result = self.agent(fsrc, returns[0].value, bound, seen)
                    for r in result:
                        r['trace'] = trace + ftrace + [fsrc.evidence(returns[0], 'factory_return')] + r['trace']
            for r in result:
                r['collection']['reasons'] = sorted(set(r['collection']['reasons'] + reasons))
                if r['collection']['reasons']:
                    r['collection']['state'] = 'unresolved'
        elif isinstance(value, ast.BinOp) and isinstance(value.op, ast.BitOr):
            result = self.agent(other, value.left, substitutions, seen) + self.agent(other, value.right, substitutions, seen)
            for r in result:
                r['route'] = 'pipeline_component/' + r['route']
                r['trace'] = trace + r['trace']
                r['collection']['reasons'] = sorted(set(r['collection']['reasons'] + reasons))
                if r['collection']['reasons']:
                    r['collection']['state'] = 'unresolved'
        return result

    def analyze_call(self, src, node):
        from pipeline.tool_object_association import trace_invocation
        association = trace_invocation(self, src, node)
        direct = self.parameters(src, node)
        if direct:
            configs = []
            for key, mod, expr, reasons in direct:
                result = self.collection(mod, expr)
                result['reasons'] = sorted(set(result['reasons'] + reasons))
                if result['reasons']:
                    result['state'] = 'unresolved'
                configs.append({'route': 'invocation_argument', 'parameter': key, 'collection': result,
                                'trace': [src.evidence(node, 'invocation')]})
        elif isinstance(node.func, ast.Attribute):
            configs = association['configurations']
            # Construction certainty and legacy configuration knowledge are
            # separate: a binding can expose tools on an unknown base object.
            identity_blockers = {'exception_alias_shadow', 'attribute_base_reassigned',
                                 'factory_parameter_reassigned'}
            if (not configs and association['target_role'] == 'receiver'
                    and not identity_blockers.intersection(association['reasons'])):
                configs = self.agent(src, node.func.value)
                association['configurations'] = configs
        else:
            configs = []
        # A collection used during construction can subsequently escape or be
        # mutated. Frameworks differ in whether they copy it, so abstain rather
        # than assuming that the original list still reaches this invocation.
        for conf in configs:
            for edge in conf['collection']['trace']:
                if edge['role'] != 'binding':
                    continue
                path = self.repo_root / edge['file']
                owner = self.sources.get(path.resolve())
                if owner is not src:
                    continue
                stmt = next((n for n in owner.nodes if isinstance(n, (ast.Assign, ast.AnnAssign))
                             and n.lineno == edge['line'] and text(n) == edge['expression']), None)
                if stmt is None:
                    continue
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                names = {text(t) for t in targets}
                creation_points = [(e['line'], e.get('col', 0)) for e in conf['trace']
                                   if e['file'] == edge['file'] and e['role'] in
                                   {'construction', 'configuration', 'receiver_configuration', 'factory_call'}]
                start = max(creation_points, default=(edge['line'], edge.get('col', 0)))
                for later in owner.nodes:
                    point = (getattr(later, 'lineno', 0), getattr(later, 'col_offset', 0))
                    if not (start < point < (node.lineno, node.col_offset)):
                        continue
                    if owner.scopes[later] not in (owner.scopes[stmt], owner.scopes[node]):
                        continue
                    mutated = False
                    if isinstance(later, ast.Call):
                        mutated = ((isinstance(later.func, ast.Attribute) and text(later.func.value) in names)
                                   or any(text(a) in names for a in list(later.args) + [k.value for k in later.keywords]))
                    elif isinstance(later, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                        targets = later.targets if isinstance(later, ast.Assign) else [later.target]
                        mutated = (any(isinstance(t, ast.Subscript) and text(t.value) in names for t in targets)
                                   or (getattr(later, 'value', None) is not None and text(later.value) in names))
                    if mutated:
                        conf['collection']['state'] = 'unresolved'
                        conf['collection']['reasons'] = sorted(set(conf['collection']['reasons'] +
                            ['possible_collection_mutation_after_configuration']))
        states = {r['collection']['state'] for r in configs}
        if 'nonempty' in states and 'unresolved' not in states:
            status = 'identified_nonempty_collection'
        elif configs and 'unresolved' in states:
            status = 'configured_collection_unresolved'
        elif configs:
            status = 'explicit_empty_or_none'
        else:
            status = 'no_identified_configuration'
        choice = [text(kw.value) for kw in node.keywords if kw.arg in {'tool_choice', 'function_call'}]
        return {'status': status, 'configurations': configs, 'invocation_tool_choice': choice,
                'object_association': association}


def load_canonical_calls() -> tuple[list[dict], list[Path]]:
    """Use the figure population rather than maintaining another scope filter."""
    from pipeline import paths
    sys.path.insert(0, str(ROOT / 'Applications'))
    import make_figures as F
    inputs = [paths.ARTIFACTS_DIR / 'llm_calls_all.csv', F.AZ.cuts.AUDIT_CSV,
              paths.BATCH_PROGRESS_JSON, Path(F.__file__), Path(F.AZ.__file__),
              Path(F.AZ.cuts.__file__), ROOT / 'Wrapper/FrameworkDict.py',
              ROOT / 'pipeline/engines.py', ROOT / 'Applications/figstyle.py',
              ROOT / 'Applications/keep_frequency.py', ROOT / 'pipeline/eval_calls.py']
    return F.CALLS.to_dict('records'), [p for p in inputs if p.is_file()]


def _safe_repo(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', value):
        raise ValueError(f'Unsafe repo: {value!r}')
    if any(part in {'.', '..'} for part in value.split('/')):
        raise ValueError(f'Unsafe repo: {value!r}')
    return value


def _safe_rel_path(value):
    if (not isinstance(value, str) or not value or '\\' in value or ':' in value
            or any(part in {'', '.', '..'} for part in value.split('/'))
            or any(ord(c) < 32 for c in value)):
        raise ValueError(f'Unsafe rel_path: {value!r}')
    return value


def _coordinate(value, field):
    if isinstance(value, bool) or not re.fullmatch(r'[0-9]+', str(value)):
        raise ValueError(f'Invalid {field}: {value!r}')
    result = int(value)
    if result < (1 if field == 'call_line' else 0):
        raise ValueError(f'Invalid {field}: {value!r}')
    return result


def load_call_frame(frame_csv: Path, canonical_calls: list[dict]) -> list[dict]:
    required = {'call_id', 'repo', 'rel_path', 'code_kind', 'framework', 'pattern', 'call_line'}
    canonical = {}
    for record in canonical_calls:
        for field in {'call_id', 'repo', 'file', 'framework', 'pattern', 'call_line', 'call_col', 'call_source'}:
            if field not in record or record[field] is None:
                raise ValueError(f'Missing canonical {field}')
        cid = record['call_id']
        if not isinstance(cid, str) or not cid or cid in canonical:
            raise ValueError(f'Invalid or duplicate canonical call_id: {cid!r}')
        _safe_repo(record['repo'])
        _safe_rel_path(record['file'])
        line = _coordinate(record['call_line'], 'call_line')
        column = _coordinate(record['call_col'], 'call_col')
        if not record['file'].startswith(record['repo'].replace('/', '_') + '/'):
            raise ValueError(f'Canonical file does not match repo for {cid}')
        if cid != f"{record['file']}::{line}::{column}":
            raise ValueError(f'Canonical call_id does not match file/call_line/call_col: {cid}')
        canonical[cid] = record
    result, seen = [], set()
    try:
        with Path(frame_csv).open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream, strict=True)
            headers = reader.fieldnames or []
            missing = sorted(required - set(headers))
            if missing:
                raise ValueError('Missing frame headers: ' + ', '.join(missing))
            duplicates = sorted({h for h in headers if headers.count(h) > 1})
            if duplicates:
                raise ValueError('Duplicate frame headers: ' + ', '.join(duplicates))
            for frame in reader:
                if None in frame or any(frame.get(k) is None for k in headers):
                    raise ValueError('Invalid frame fields')
                cid = frame['call_id']
                if not cid or cid in seen:
                    raise ValueError(f'Duplicate or empty frame call_id: {cid!r}')
                seen.add(cid)
                if cid not in canonical:
                    raise ValueError(f'frame call_id not canonical: {cid}')
                saved = canonical[cid]
                _safe_repo(frame['repo'])
                _safe_rel_path(frame['rel_path'])
                for key in ('repo', 'framework', 'pattern'):
                    if frame[key] != saved[key]:
                        raise ValueError(f'frame {key} mismatch for {cid}')
                if 'repo_slug' in frame and frame['repo_slug'] != frame['repo'].replace('/', '_'):
                    raise ValueError(f'frame repo_slug mismatch for {cid}')
                if frame['code_kind'] not in {'production', 'test', 'test_support'}:
                    raise ValueError(f'Unknown code_kind for {cid}')
                if saved['file'] != frame['repo'].replace('/', '_') + '/' + frame['rel_path']:
                    raise ValueError(f'frame rel_path/file mismatch for {cid}')
                line = _coordinate(frame['call_line'], 'call_line')
                column = _coordinate(saved['call_col'], 'call_col')
                if line != _coordinate(saved['call_line'], 'call_line'):
                    raise ValueError(f'frame call_line mismatch for {cid}')
                if 'call_col' in frame and _coordinate(frame['call_col'], 'call_col') != column:
                    raise ValueError(f'frame call_col mismatch for {cid}')
                result.append({**saved, 'rel_path': frame['rel_path'], 'code_kind': frame['code_kind'],
                               'call_line': line, 'call_col': column})
    except csv.Error as error:
        raise ValueError(f'Invalid frame CSV: {error}') from error
    if seen != set(canonical):
        raise ValueError('frame call_id set differs from canonical calls')
    return result


def _manifest_path(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def run_audit(output: Path, *, frame_csv: Path | None = None,
              repos_dir: Path | None = None, limit_repos: int | None = None) -> dict:
    from pipeline import paths
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Output exists: {output}; select a fresh directory')
    if limit_repos is not None and (isinstance(limit_repos, bool) or not isinstance(limit_repos, int) or limit_repos <= 0):
        raise ValueError('limit_repos must be a positive integer')
    frame_csv = Path(paths.TOOL_CALL_FRAME_CSV if frame_csv is None else frame_csv).resolve()
    repos_dir = Path(paths.REPOS_DIR if repos_dir is None else repos_dir).resolve()
    if not repos_dir.is_dir():
        raise FileNotFoundError(f'repos directory is missing: {repos_dir}; retain or restore source clones first')
    frame_hash = sha(frame_csv)
    canonical_calls, canonical_inputs = load_canonical_calls()
    inputs = list(dict.fromkeys(Path(p).resolve() for p in [frame_csv, *canonical_inputs,
                        Path(__file__), ROOT / 'pipeline/tool_object_association.py']))
    before = {_manifest_path(p): sha(p) for p in inputs}
    if before[_manifest_path(frame_csv)] != frame_hash:
        raise ValueError('frame input changed during loading')
    framed = load_call_frame(frame_csv, canonical_calls)
    full_repos = sorted({r['repo'] for r in framed})
    selected_repos = full_repos if limit_repos is None else full_repos[:limit_repos]
    selection = {'subset': selected_repos != full_repos, 'limit_repos': limit_repos,
                 'selected_repos': selected_repos, 'full_call_count': len(framed),
                 'full_repo_count': len(full_repos)}
    calls = {r['call_id']: r for r in framed}
    grouped = defaultdict(list)
    for cid, c in calls.items():
        if c['repo'] in selected_repos:
            grouped[c['repo']].append(cid)
    records, sources = [], []
    for index, (repo, ids) in enumerate(sorted(grouped.items()), 1):
        analyzer = Analyzer(repos_dir / repo.replace('/', '_'))
        for cid in sorted(ids):
            c = saved = calls[cid]
            src = analyzer.load(analyzer.repo_root / c['rel_path'])
            row = {k: c[k] for k in ('call_id', 'repo', 'rel_path', 'code_kind', 'framework', 'call_line')}
            row.update(source_match='missing_or_unparseable', status='source_unresolved', configurations=[])
            if src:
                try:
                    normalized = text(ast.parse(saved['call_source'], mode='eval').body)
                except (SyntaxError, TypeError, ValueError) as error:
                    raise ValueError(f'Invalid call_source for {cid}') from error
                if src.call_expressions is None:
                    src.call_expressions = defaultdict(list)
                    for n in src.calls:
                        src.call_expressions[text(n)].append(n)
                candidates = src.call_expressions.get(normalized, [])
                exact = [n for n in candidates if n.lineno == int(c['call_line']) and n.col_offset == int(c['call_col'])]
                selected = exact[0] if len(exact) == 1 else candidates[0] if len(candidates) == 1 else None
                row['source_match'] = 'exact' if exact else 'unique_expression_relocated' if selected else 'ambiguous_or_changed'
                if selected:
                    row.update(analyzer.analyze_call(src, selected))
                    row['current_line'] = selected.lineno
                    row['source_sha256'] = src.hash
            records.append(row)
        for path, src in analyzer.sources.items():
            sources.append({'repo': repo, 'rel_path': str(path.relative_to(analyzer.repo_root)).replace('\\', '/'),
                            'sha256': src.hash, 'status': 'parsed'})
        for path, error in analyzer.failures.items():
            sources.append({'repo': repo, 'rel_path': str(path.relative_to(analyzer.repo_root)).replace('\\', '/'), 'status': error})
        if index % 40 == 0:
            print(f'Analyzed {index}/{len(grouped)} repos; {len(records)} call sites', flush=True)
    def stats(rows):
        statuses = Counter(r['status'] for r in rows)
        positives = [r for r in rows if r['status'] == 'identified_nonempty_collection']
        return {'denominator_calls': len(rows), 'denominator_repos': len({r['repo'] for r in rows}),
                'statuses': dict(statuses), 'identified_nonempty_calls': len(positives),
                'status_repos': {status: len({r['repo'] for r in rows if r['status'] == status}) for status in sorted(statuses)},
                'nonempty_or_unresolved_configuration_calls': sum(r['status'] in
                    {'identified_nonempty_collection', 'configured_collection_unresolved'} for r in rows),
                'identified_nonempty_pct': 100 * len(positives) / len(rows) if rows else 0,
                'identified_nonempty_repos': len({r['repo'] for r in positives}),
                'identified_list_size_distribution': dict(Counter(sum(len(c['collection']['items'])
                    for c in r['configurations']) for r in positives)),
                'positive_routes': dict(Counter(route for r in positives for route in
                    {c['route'] for c in r['configurations']})),
                'positive_by_repo': dict(Counter(r['repo'] for r in positives).most_common())}
    labels = defaultdict(lambda: {'calls': set(), 'repos': set(), 'production': set(), 'example': None})
    for row in records:
        if row['status'] != 'identified_nonempty_collection':
            continue
        for conf in row['configurations']:
            for item in conf['collection']['items']:
                key = (item['kind'], item['label'])
                v = labels[key]
                v['calls'].add(row['call_id'])
                v['repos'].add(row['repo'])
                if row['code_kind'] == 'production':
                    v['production'].add(row['call_id'])
                if v['example'] is None:
                    v['example'] = {'call_id': row['call_id'], **item}
    inventory = [{'kind': k[0], 'label': k[1], 'call_sites': len(v['calls']),
                  'production_calls': len(v['production']), 'repos': sorted(v['repos']), 'example': v['example']}
                 for k, v in labels.items()]
    inventory.sort(key=lambda r: (-r['production_calls'], -r['call_sites'], r['label']))
    summary = {'selection': selection, 'all_calls': stats(records), 'by_code_kind': {kind: stats([r for r in records if r['code_kind'] == kind])
                        for kind in sorted({r['code_kind'] for r in records})},
               'source_matches': dict(Counter(r['source_match'] for r in records)),
               'api_route_references': [
                   'https://reference.langchain.com/python/langgraph.prebuilt/langgraph/prebuilt/chat_agent_executor/create_react_agent',
                   'https://github.com/langchain-ai/langchain/blob/master/libs/langchain/langchain_classic/agents/initialize.py'],
               'limitations': ['Source-linked static configurations, not runtime tool usage or an exhaustive tool census.',
                   'No identified configuration and unresolved source are not tool absence.',
                   'Known frozen detector/test-label/vendor/example limitations remain; no scope cuts.',
                   'Builder/binding names are syntactic routes; semantic validity, defaults and enablement require source review.',
                   'Imported state, helper returns, class fields, mutation and branch resolution are deliberately bounded.',
                   'Positive item labels are names/references/factories, not globally deduplicated tool implementations.',
                   'Current source is matched by expression; relocated calls are explicit. Context may differ from the mining snapshot.']}
    try:
        changed = any(sha(p) != before[_manifest_path(p)] for p in inputs)
    except OSError as error:
        raise ValueError('Inputs changed during audit') from error
    if changed:
        raise ValueError('Inputs changed during audit')
    output.mkdir(parents=True, exist_ok=False)
    for name, data in {'calls.json': records, 'summary.json': summary, 'tools.json': inventory, 'sources.json': sources}.items():
        (output / name).write_text(json.dumps(data, indent=2, ensure_ascii=True) + '\n', encoding='utf-8')
    manifest = {'schema_version': 2, 'inputs_sha256': before,
                'outputs_sha256': {x.name: sha(x) for x in output.iterdir()},
                'selection': selection, 'frame_csv': _manifest_path(frame_csv),
                'repos_dir': _manifest_path(repos_dir)}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frame-csv', type=Path)
    parser.add_argument('--repos-dir', type=Path)
    parser.add_argument('--limit-repos', type=int)
    args = parser.parse_args(argv)
    try:
        summary = run_audit(args.output, frame_csv=args.frame_csv, repos_dir=args.repos_dir,
                            limit_repos=args.limit_repos)
    except (OSError, ValueError) as error:
        print(f'Tool audit failed: {error}', file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
