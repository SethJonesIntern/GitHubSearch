"""Bounded, source-only backward traces for framework invocation objects."""
from __future__ import annotations

import ast
import copy


RUNNER_ADAPTERS = {
    'agents.Runner': {'run', 'run_sync', 'run_streamed'},
    'agents.run.Runner': {'run', 'run_sync', 'run_streamed'},
}
AGENT_IMPORTS = {
    'agents.Agent': 'agents', 'agents.agent.Agent': 'agents',
    'pydantic_ai.Agent': 'pydantic_ai', 'pydantic_ai.agent.Agent': 'pydantic_ai',
}


def text(node):
    return ast.unparse(node)


def order(node):
    return getattr(node, 'lineno', 0), getattr(node, 'col_offset', 0)


def evidence(src, node, role):
    return {**src.evidence(node, role), 'col': getattr(node, 'col_offset', 0),
            'end_line': getattr(node, 'end_lineno', getattr(node, 'lineno', 0)),
            'end_col': getattr(node, 'end_col_offset', 0)}


def unique(edges):
    result = []
    for edge in edges:
        if edge not in result:
            result.append(edge)
    return result


class _Tracer:
    def __init__(self, analyzer):
        self.analyzer = analyzer
        # Deferred to keep the public modules importable in either order.
        from pipeline.tool_availability_audit import BUILDERS, KEYS
        self.builders, self.keys = BUILDERS, KEYS

    def binding(self, src, node):
        name = text(node)
        scope = src.scopes[node]
        start = scope
        while scope is not None:
            parameter_shadow = False
            root_name = name.split('.')[0]
            if any(isinstance(n, ast.ExceptHandler) and n.name == root_name
                   and src.scopes[n] is scope for n in src.nodes):
                return None, ['exception_alias_shadow']
            if any(isinstance(n, (ast.Global, ast.Nonlocal)) and root_name in n.names
                   and src.scopes[n] is scope for n in src.nodes):
                return None, ['explicit_scope_directive_unresolved']
            if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                params = scope.args.posonlyargs + scope.args.args + scope.args.kwonlyargs
                params += [p for p in (scope.args.vararg, scope.args.kwarg) if p]
                if name.split('.')[0] in {p.arg for p in params} and not name.startswith(('self.', 'cls.')):
                    parameter_shadow = True
            ds = src.defs.get((scope, name), [])
            if '.' not in name:
                stores = [n for n in src.nodes if isinstance(n, ast.Name)
                          and isinstance(n.ctx, (ast.Store, ast.Del)) and n.id == name
                          and src.scopes[n] is scope]
                for store in stores:
                    parent = src.parents.get(store)
                    if parent not in ds:
                        return None, ['unsupported_binding_write']
            eligible = [d for d in ds if (d.lineno, d.col_offset) < (node.lineno, node.col_offset)]
            if scope is src.tree and start is not src.tree:
                if len(ds) > 1 or (ds and ds[0].lineno > node.lineno):
                    return None, ['runtime_global_binding_order_unresolved']
                eligible = ds
            if eligible:
                d = max(eligible, key=lambda x: (x.lineno, x.col_offset))
                if src.conditional(d, node):
                    return None, ['conditional_binding']
                if name.startswith(('self.', 'cls.')):
                    owner = src.scope(scope)
                    writes = [v for (s, key), values in src.defs.items() if key == name
                              and src.scope(s) is owner for v in values]
                    if len(writes) > 1:
                        return None, ['competing_field_writes']
                return d, []
            if parameter_shadow:
                return None, ['parameter_shadow']
            if ds:
                return None, ['later_local_binding']
            scope = src.scope(scope) if scope is not src.tree else None
            if isinstance(scope, ast.ClassDef):
                scope = src.scope(scope)
        if name.startswith(('self.', 'cls.')):
            owner = start
            while owner is not src.tree and not isinstance(owner, ast.ClassDef):
                owner = src.scope(owner)
            ds = [d for (s, key), values in src.defs.items() if key == name
                  and src.scope(s) is owner for d in values]
            if len(ds) == 1 and getattr(src.scopes[ds[0]], 'name', '') == '__init__':
                if not src.conditional(ds[0]):
                    return ds[0], []
            if ds:
                return None, ['competing_or_conditional_field_writes']
        return None, []

    def root(self, node):
        while isinstance(node, ast.Attribute):
            node = node.value
        return node

    def local_module(self, src, module):
        top = module.split('.')[0]
        bases = [src.path.parent, self.analyzer.repo_root, self.analyzer.repo_root / 'src']
        bases += [p for p in src.path.parents if p.is_relative_to(self.analyzer.repo_root)]
        return any((p / (top + '.py')).is_file() or (p / top / '__init__.py').is_file()
                   for p in dict.fromkeys(bases))

    def identity(self, src, node):
        root = self.root(node)
        if not isinstance(root, ast.Name):
            return '', []
        if isinstance(node, ast.Attribute):
            field, reasons = self.binding(src, node)
            if reasons or (field is not None and not isinstance(field, (ast.Import, ast.ImportFrom))):
                return '', reasons or ['import_attribute_reassigned']
        binding, reasons = self.binding(src, root)
        if not isinstance(binding, (ast.Import, ast.ImportFrom)):
            return '', reasons
        if isinstance(binding, ast.ImportFrom) and binding.level:
            return '', ['relative_import_identity_unresolved']
        for alias in binding.names:
            local = alias.asname or (alias.name if isinstance(binding, ast.ImportFrom) else alias.name.split('.')[0])
            if local != root.id:
                continue
            if isinstance(binding, ast.ImportFrom):
                qualified = (binding.module or '') + '.' + alias.name
            else:
                qualified = alias.name if alias.asname else alias.name.split('.')[0]
            qualified += text(node)[len(root.id):]
            if self.local_module(src, qualified):
                return '', ['local_module_shadows_import']
            return qualified, []
        return '', reasons

    def definition(self, src, node, env, seen):
        if len(seen) > 24:
            return src, node, ['cycle_or_depth_limit'], []
        token = (str(src.path), id(node))
        if token in seen:
            return src, node, ['cycle_or_depth_limit'], []
        seen = seen | {token}
        if self.use_parameter(src, node, env):
            other, actual, caller_env = env[node.id]
            return self.definition(other, actual, caller_env, seen)
        if not isinstance(node, (ast.Name, ast.Attribute)):
            return src, node, [], []
        d, reasons = self.binding(src, node)
        if d is None and isinstance(node, ast.Attribute) and not reasons:
            root = self.root(node)
            if isinstance(root, ast.Name):
                d, reasons = self.binding(src, root)
                if d is not None and not isinstance(d, (ast.Import, ast.ImportFrom)):
                    return src, node, ['attribute_binding_unresolved'], []
        if reasons:
            return src, node, reasons, []
        if d is None:
            return src, node, [], []
        edge = evidence(src, d, 'binding')
        if isinstance(d, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            if d.value is None:
                return src, node, ['missing_value'], [edge]
            # Attribute bindings refer to one exact field. Replacing its base
            # invalidates that field's identity, even when the field text matches.
            if isinstance(node, ast.Attribute):
                bases = set()
                base = node.value
                while isinstance(base, (ast.Attribute, ast.Name)):
                    bases.add(text(base))
                    if not isinstance(base, ast.Attribute):
                        break
                    base = base.value
                for n in src.nodes:
                    if not (order(d) < order(n) < order(node)):
                        continue
                    if src.scopes[n] is not src.scopes[node]:
                        continue
                    ts = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, (ast.AnnAssign, ast.AugAssign)) else []
                    if any(text(t) in bases for t in ts):
                        return src, node, ['attribute_base_reassigned'], [edge]
            other, value, rs, edges = self.definition(src, d.value, env, seen)
            return other, value, rs, [edge] + edges
        if isinstance(d, (ast.Import, ast.ImportFrom)):
            imported = self.analyzer.imported(src, node, d)
            if imported:
                other, value = imported
                if isinstance(value, (ast.Assign, ast.AnnAssign)) and value.value is not None:
                    mod, resolved, rs, edges = self.definition(other, value.value, {}, seen)
                    return mod, resolved, rs, [edge, evidence(other, value, 'binding')] + edges
                return other, value, [], [edge, evidence(other, value, 'binding')]
        return src, d, [], [edge]

    def use_parameter(self, src, node, env):
        if not isinstance(node, ast.Name) or node.id not in env:
            return False
        binding, reasons = self.binding(src, node)
        return binding is None and reasons == ['parameter_shadow']

    def formal_uncertainty(self, src, node, start=None):
        reasons, edges = [], []
        ancestors = set()
        parent = node
        while parent in src.parents:
            parent = src.parents[parent]
            ancestors.add(parent)
        for n in src.nodes:
            if n in ancestors or src.scopes[n] is not src.scopes[node] or not (order(n) < order(node)):
                continue
            if start is not None and not (order(start) < order(n)):
                continue
            affected = False
            if isinstance(n, ast.Call):
                affected = ((isinstance(n.func, ast.Attribute) and text(n.func.value) == node.id)
                            or any(text(a) == node.id for a in list(n.args) + [k.value for k in n.keywords]))
            if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                affected |= any(isinstance(t, ast.Subscript) and text(t.value) == node.id for t in targets)
                affected |= getattr(n, 'value', None) is not None and text(n.value) == node.id
            if affected:
                reasons.append('collection_mutation_or_escape_between_binding_and_use'
                               if start is not None else 'factory_parameter_collection_mutation_or_escape')
                edges.append(evidence(src, n, 'binding'))
        return reasons, edges

    def collection(self, src, node, env, seen=frozenset()):
        token = (str(src.path), id(node))
        if token in seen or len(seen) > 24:
            return {'state': 'unresolved', 'items': [], 'reasons': ['cycle_or_depth_limit'], 'trace': []}
        seen = seen | {token}
        if self.use_parameter(src, node, env):
            other, actual, caller_env = env[node.id]
            result = self.collection(other, actual, caller_env, seen)
            reasons, edges = self.formal_uncertainty(src, node)
            result['reasons'] = sorted(set(result['reasons'] + reasons))
            result['trace'] = unique([evidence(src, node, 'argument')] + edges + result['trace'])
            if result['reasons']:
                result['state'] = 'unresolved'
            return result
        if isinstance(node, (ast.Name, ast.Attribute)):
            binding, reasons = self.binding(src, node)
            if isinstance(binding, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and binding.value is not None:
                result = self.collection(src, binding.value, env, seen)
                # Retain the existing resolver's mutation/escape analysis at
                # the actual caller read, before reducing it to a literal.
                _, _, rs, edges = self.analyzer.resolve(src, node)
                if isinstance(node, ast.Name):
                    ordered_reasons, ordered_edges = self.formal_uncertainty(src, node, binding)
                    rs += ordered_reasons
                    edges += ordered_edges
                result['reasons'] = sorted(set(result['reasons'] + reasons + rs))
                result['trace'] = unique([evidence(src, binding, 'binding')] + edges + result['trace'])
                if result['reasons']:
                    result['state'] = 'unresolved'
                return result
            if reasons:
                return {'state': 'unresolved', 'items': [], 'reasons': reasons,
                        'trace': [evidence(src, node, 'argument')]}
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            result = {'state': 'empty', 'items': [], 'reasons': [],
                      'trace': [evidence(src, node, 'tool_collection')]}
            for item in node.elts:
                if isinstance(item, ast.Starred):
                    expanded = self.collection(src, item.value, env, seen)
                    result['items'].extend(expanded['items'])
                    result['reasons'].extend(expanded['reasons'])
                    result['trace'].extend(expanded['trace'])
                else:
                    result['items'].append(self.analyzer.item(src, item))
            result['state'] = 'unresolved' if result['reasons'] else 'nonempty' if result['items'] else 'empty'
            result['reasons'] = sorted(set(result['reasons']))
            result['trace'] = unique(result['trace'])
            return result
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = self.collection(src, node.left, env, seen)
            right = self.collection(src, node.right, env, seen)
            reasons = sorted(set(left['reasons'] + right['reasons']))
            items = left['items'] + right['items']
            return {'state': 'unresolved' if reasons else 'nonempty' if items else 'empty',
                    'items': items, 'reasons': reasons, 'trace': unique(left['trace'] + right['trace'])}
        return self.analyzer.collection(src, node)

    def mapping(self, src, node, env, seen=frozenset()):
        token = (str(src.path), id(node))
        if token in seen or len(seen) > 24:
            return src, node, ['cycle_or_depth_limit'], []
        seen = seen | {token}
        if self.use_parameter(src, node, env):
            other, actual, caller_env = env[node.id]
            mod, value, rs, edges = self.mapping(other, actual, caller_env, seen)
            more, trace = self.formal_uncertainty(src, node)
            return mod, value, sorted(set(rs + more)), [evidence(src, node, 'argument')] + trace + edges
        if isinstance(node, (ast.Name, ast.Attribute)):
            binding, reasons = self.binding(src, node)
            if isinstance(binding, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and binding.value is not None:
                other, value, rs, edges = self.mapping(src, binding.value, env, seen)
                _, _, legacy_reasons, legacy_edges = self.analyzer.resolve(src, node)
                if isinstance(node, ast.Name):
                    more, trace = self.formal_uncertainty(src, node, binding)
                    legacy_reasons += more
                    legacy_edges += trace
                return other, value, sorted(set(reasons + rs + legacy_reasons)), unique(
                    [evidence(src, binding, 'binding')] + legacy_edges + edges)
            if reasons:
                return src, node, reasons, []
        return self.definition(src, node, env, frozenset())

    def argument(self, src, node, position, keyword, env, inspect=False):
        record = {'position': position, 'keyword': keyword, 'expression': text(node),
                  'evidence': evidence(src, node, 'argument'), 'inspection': 'source_only',
                  'value_state': 'not_inspected', 'items': [], 'reasons': [], 'trace': []}
        if inspect:
            collection = self.collection(src, node, env)
            record.update(inspection='tool_collection', value_state=collection['state'],
                          items=collection['items'], reasons=sorted(set(collection['reasons'])),
                          trace=unique(collection['trace']))
        return record

    def arguments(self, src, call, env, binding=False, qualified=''):
        result = []
        terminal = text(call.func).rsplit('.', 1)[-1]
        positional_tool = None
        if binding and terminal in {'bind_tools', 'bind_functions'}:
            positional_tool = 0
        elif qualified.startswith(('langchain.', 'langchain_classic.', 'langgraph.')):
            positional_tool = {'create_agent': 1, 'create_react_agent': 1,
                               'create_tool_calling_agent': 1, 'create_openai_functions_agent': 1,
                               'initialize_agent': 0}.get(qualified.rsplit('.', 1)[-1])
        for i, arg in enumerate(call.args):
            starred = isinstance(arg, ast.Starred)
            result.append(self.argument(src, arg, None if starred else i,
                                        '*' if starred else None, env,
                                        inspect=not starred and i == positional_tool))
        for kw in call.keywords:
            result.append(self.argument(src, kw.value, None, kw.arg or '**', env,
                                        inspect=kw.arg in self.keys))
            if kw.arg is None:
                other, value, rs, edges = self.mapping(src, kw.value, env)
                if isinstance(value, ast.Dict):
                    for key, val in zip(value.keys, value.values):
                        if isinstance(key, ast.Constant) and key.value in self.keys:
                            item = self.argument(other, val, None, key.value, env, inspect=True)
                            item['trace'] = unique(edges + item['trace'])
                            item['reasons'] = sorted(set(rs + item['reasons']))
                            if item['reasons']:
                                item['value_state'] = 'unresolved'
                            result.append(item)
        return result

    def configs(self, src, call, arguments, trace, route):
        result = []
        terminal = text(call.func).rsplit('.', 1)[-1]
        for arg in arguments:
            if arg['inspection'] != 'tool_collection':
                continue
            key = arg['keyword'] or ('functions' if terminal == 'bind_functions' else 'tools')
            result.append({'route': route, 'parameter': key,
                           'collection': {'state': arg['value_state'], 'items': copy.deepcopy(arg['items']),
                                          'reasons': list(arg['reasons']), 'trace': copy.deepcopy(arg['trace'])},
                           'configured_tool_choice': [text(k.value) for k in call.keywords
                                                      if k.arg in {'tool_choice', 'function_call'}],
                           'trace': unique(trace + [evidence(src, call, 'configuration')])})
        return result

    def walk(self, src, node, env, seen, trace, steps):
        if len(seen) > 24 or (str(src.path), id(node)) in seen:
            return None, ['cycle_or_depth_limit'], trace, steps
        seen = seen | {(str(src.path), id(node))}
        if self.use_parameter(src, node, env):
            other, actual, caller_env = env[node.id]
            return self.walk(other, actual, caller_env, seen, trace, steps)
        if isinstance(node, (ast.Name, ast.Attribute)):
            reassigned_formal = (isinstance(node, ast.Name) and node.id in env
                                 and self.binding(src, node)[0] is not None)
            other, value, reasons, edges = self.definition(src, node, env, frozenset())
            trace += edges
            if reasons:
                if reassigned_formal:
                    reasons = reasons + ['factory_parameter_reassigned']
                return None, reasons, trace, steps
            if value is node:
                reasons = ['object_binding_unresolved']
                if reassigned_formal:
                    reasons.append('factory_parameter_reassigned')
                return None, reasons, trace, steps
            resolved, reasons, trace, steps = self.walk(other, value, env, seen, trace, steps)
            if resolved is None and reassigned_formal:
                reasons = reasons + ['factory_parameter_reassigned']
            return resolved, reasons, trace, steps
        if not isinstance(node, ast.Call):
            return None, ['unsupported_object_expression'], trace, steps
        qualified, identity_reasons = self.identity(src, node.func)
        terminal = text(node.func).rsplit('.', 1)[-1]
        if qualified == 'typing.cast':
            if len(node.args) != 2 or node.keywords or any(isinstance(a, ast.Starred) for a in node.args):
                return None, ['unsupported_cast_arguments'], trace, steps
            return self.walk(src, node.args[1], env, seen,
                             trace + [evidence(src, node, 'cast')], steps)
        if isinstance(node.func, ast.Attribute) and terminal in {'bind_tools', 'bind_functions', 'bind'}:
            args = self.arguments(src, node, env, binding=True)
            if not any(a['inspection'] == 'tool_collection' for a in args):
                return None, ['binding_without_explicit_tools'], trace, steps
            edge = evidence(src, node, 'configuration')
            step = {'kind': 'binding', 'evidence': edge, 'arguments': args}
            return self.walk(src, node.func.value, env, seen, trace + [edge], steps + [step])
        if isinstance(node.func, ast.Attribute) and terminal in {'with_config', 'with_retry', 'with_fallbacks'}:
            return self.walk(src, node.func.value, env, seen,
                             trace + [evidence(src, node, 'configuration')], steps)
        imported_terminal = qualified.rsplit('.', 1)[-1] if qualified else terminal
        root = self.root(node.func)
        d, shadow_reasons = self.binding(src, root) if isinstance(root, ast.Name) else (None, [])
        if not qualified and isinstance(d, ast.ImportFrom) and isinstance(node.func, ast.Name):
            alias = next((a for a in d.names if (a.asname or a.name) == node.func.id), None)
            if alias is not None:
                imported_terminal = alias.name
        syntactic = imported_terminal in self.builders
        if isinstance(d, (ast.FunctionDef, ast.AsyncFunctionDef)):
            syntactic = False
        if shadow_reasons or (d is not None and not isinstance(d, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))):
            syntactic = False
        if syntactic:
            args = self.arguments(src, node, env, qualified=qualified)
            trace += [evidence(src, node, 'construction')]
            configs = self.configs(src, node, args, trace, 'construction')
            return {'src': src, 'call': node, 'arguments': args, 'framework': AGENT_IMPORTS.get(qualified),
                    'configurations': configs}, [], trace, steps
        fsrc, fn, reasons, edges = self.definition(src, node.func, env, frozenset())
        if reasons or not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return None, reasons or identity_reasons or ['unsupported_constructor_or_factory'], trace + edges, steps
        returns = [n for n in ast.walk(fn) if isinstance(n, ast.Return) and fsrc.scopes[n] is fn]
        if fn.decorator_list or len(returns) != 1 or fsrc.conditional(returns[0]) or returns[0].value is None:
            return None, ['ambiguous_factory_return'], trace + edges, steps
        if fn.args.vararg or fn.args.kwarg or any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
            return None, ['unsupported_factory_argument_binding'], trace + edges, steps
        positional = fn.args.posonlyargs + fn.args.args
        formals = {a.arg for a in positional + fn.args.kwonlyargs}
        if len(node.args) > len(positional):
            return None, ['unsupported_factory_argument_binding'], trace + edges, steps
        bound = {formal.arg: (src, actual, env) for formal, actual in zip(positional, node.args)}
        for kw in node.keywords:
            if kw.arg not in formals or kw.arg in bound or kw.arg in {a.arg for a in fn.args.posonlyargs}:
                return None, ['unsupported_factory_argument_binding'], trace + edges, steps
            bound[kw.arg] = (src, kw.value, env)
        if set(bound) != formals:
            return None, ['unsupported_factory_defaults_or_missing_arguments'], trace + edges, steps
        return self.walk(fsrc, returns[0].value, bound, seen,
                         trace + [evidence(src, node, 'factory_call')] + edges +
                         [evidence(fsrc, returns[0], 'factory_return')], steps)

    def post_configuration(self, source, invocation, result):
        records = list(result['constructor_arguments'])
        for step in result['configuration_steps']:
            records.extend(step['arguments'])
        for arg in records:
            if arg['inspection'] != 'tool_collection':
                continue
            for edge in list(arg['trace']):
                if edge['role'] == 'argument':
                    owner = self.analyzer.sources.get((self.analyzer.repo_root / edge['file']).resolve())
                    formal = next((n for n in owner.nodes if isinstance(n, ast.Name)
                                   and order(n) == (edge['line'], edge['col'])
                                   and text(n) == edge['expression']), None) if owner else None
                    if formal is not None:
                        returns = [n for n in owner.nodes if isinstance(n, ast.Return)
                                   and owner.scopes[n] is owner.scopes[formal]
                                   and any(e['role'] == 'factory_return' and e['file'] == edge['file']
                                           and (e['line'], e['col']) == order(n) for e in result['trace'])]
                        for returned in returns:
                            for later in owner.nodes:
                                if (owner.scopes[later] is owner.scopes[formal]
                                        and order(formal) < order(later) < order(returned)
                                        and self.mutates(later, {formal.id})):
                                    arg['value_state'] = 'unresolved'
                                    arg['reasons'] = sorted(set(arg['reasons'] + ['factory_parameter_collection_mutation_after_configuration']))
                                    arg['trace'] = unique(arg['trace'] + [evidence(owner, later, 'configuration')])
                if edge['role'] != 'binding' or edge['file'] != source.path.relative_to(self.analyzer.repo_root).as_posix():
                    continue
                stmt = next((n for n in source.nodes if isinstance(n, (ast.Assign, ast.AnnAssign))
                             and n.lineno == edge['line'] and text(n) == edge['expression']), None)
                if stmt is None:
                    continue
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                names = {text(t) for t in targets}
                start = max([(edge['line'], edge['col'])] + [(e['line'], e['col']) for e in result['trace']
                                             if e['file'] == edge['file'] and e['role'] in {'construction', 'configuration', 'factory_call'}])
                mutated = False
                for n in source.nodes:
                    if not (start < order(n) < order(invocation)):
                        continue
                    if source.scopes[n] not in (source.scopes[stmt], source.scopes[invocation]):
                        continue
                    mutated |= self.mutates(n, names)
                if mutated:
                    arg['value_state'] = 'unresolved'
                    arg['reasons'] = sorted(set(arg['reasons'] + ['possible_collection_mutation_after_configuration']))

    def mutates(self, node, names):
        if isinstance(node, ast.Call):
            return ((isinstance(node.func, ast.Attribute) and text(node.func.value) in names)
                    or any(text(a) in names for a in list(node.args) + [k.value for k in node.keywords]))
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            return (any(isinstance(t, ast.Subscript) and text(t.value) in names for t in targets)
                    or (getattr(node, 'value', None) is not None and text(node.value) in names))
        return False


def trace_invocation(analyzer: 'Analyzer', source: 'Source', call: ast.Call) -> dict:
    tracer = _Tracer(analyzer)
    invocation = evidence(source, call, 'invocation')
    result = {'status': 'unsupported', 'framework_status': 'unresolved', 'framework': None,
              'invocation': invocation, 'target_role': None, 'target_expression': None,
              'construction': None, 'constructor_expression': None, 'constructor_arguments': [],
              'configuration_steps': [], 'trace': [invocation], 'reasons': [], 'configurations': []}
    if not isinstance(call.func, ast.Attribute):
        result['reasons'] = ['unsupported_invocation_target']
        return result
    qualified, rs = tracer.identity(source, call.func.value)
    target = call.func.value
    result['target_role'] = 'receiver'
    if qualified in RUNNER_ADAPTERS and call.func.attr in RUNNER_ADAPTERS[qualified]:
        result['target_role'] = 'runner_argument'
        explicit = [kw.value for kw in call.keywords if kw.arg == 'starting_agent']
        if (call.args and explicit) or len(explicit) > 1 or (call.args and isinstance(call.args[0], ast.Starred)):
            result.update(status='unresolved', reasons=['ambiguous_runner_agent_argument'])
            return result
        target = call.args[0] if call.args else explicit[0] if explicit else None
        if target is None:
            result.update(status='unresolved', reasons=['missing_or_unresolved_runner_agent_argument'])
            return result
    result['target_expression'] = text(target)
    trace = [invocation, evidence(source, target, 'target')]
    resolved, reasons, trace, steps = tracer.walk(source, target, {}, frozenset(), trace, [])
    result.update(status='resolved' if resolved else 'unresolved', trace=unique(trace),
                  reasons=sorted(set(reasons + (rs if not resolved else []))), configuration_steps=steps)
    if resolved:
        src, node = resolved['src'], resolved['call']
        result.update(construction=evidence(src, node, 'construction'), constructor_expression=text(node.func),
                      constructor_arguments=resolved['arguments'], framework=resolved['framework'],
                      framework_status='identified' if resolved['framework'] else 'unresolved',
                      configurations=resolved['configurations'])
        tracer.post_configuration(source, call, result)
        result['configurations'] = tracer.configs(src, node, result['constructor_arguments'], result['trace'], 'construction')
        # Steps are encountered from the returned object backward. Only the
        # outermost explicit binding configures that returned object.
        if steps:
            step = steps[0]
            owner = next(s for s in analyzer.sources.values()
                         if s.path.relative_to(analyzer.repo_root).as_posix() == step['evidence']['file'])
            binding = next(n for n in owner.calls if n.lineno == step['evidence']['line']
                           and n.col_offset == step['evidence']['col'])
            result['configurations'] = tracer.configs(owner, binding, step['arguments'], result['trace'], 'binding')
    return copy.deepcopy(result)
