// Contract fixtures authored independently from the verifier implementation.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { verifyAudit, main } from './verify_tool_availability_audit.mjs';

const verifier = fileURLToPath(new URL('./verify_tool_availability_audit.mjs', import.meta.url));
const header = 'call_id,repo,rel_path,code_kind,framework,pattern,call_line';
const digest = bytes => crypto.createHash('sha256').update(bytes).digest('hex');

function stats() {
  return {
    denominator_calls: 0, denominator_repos: 0, statuses: {},
    identified_nonempty_calls: 0, identified_nonempty_pct: 0,
    identified_nonempty_repos: 0, status_repos: {},
    nonempty_or_unresolved_configuration_calls: 0,
    identified_list_size_distribution: {}, positive_routes: {}, positive_by_repo: {},
  };
}

function fixture(t) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'tool-audit-contract-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const input = path.join(root, 'audit');
  const repos = path.join(root, 'repos');
  fs.mkdirSync(input);
  fs.mkdirSync(repos);
  fs.writeFileSync(path.join(root, 'frame.csv'), `${header}\r\n`);
  const selection = {
    subset: false, limit_repos: null, selected_repos: [], full_call_count: 0, full_repo_count: 0,
  };
  const data = {
    'calls.json': [], 'tools.json': [], 'sources.json': [],
    'summary.json': {
      all_calls: stats(), by_code_kind: {}, source_matches: {}, limitations: [], selection,
    },
  };
  const manifest = {
    schema_version: 2, inputs_sha256: {}, outputs_sha256: {},
    selection, frame_csv: 'frame.csv', repos_dir: 'repos',
  };
  function save() {
    for (const [name, value] of Object.entries(data)) {
      const bytes = JSON.stringify(value, null, 2);
      fs.writeFileSync(path.join(input, name), bytes);
      manifest.outputs_sha256[name] = digest(bytes);
    }
    manifest.inputs_sha256['frame.csv'] = digest(fs.readFileSync(path.join(root, 'frame.csv')));
    fs.writeFileSync(path.join(input, 'manifest.json'), JSON.stringify(manifest));
  }
  save();
  return { root, input, repos, data, manifest, save,
    verify: options => verifyAudit(input, { repoRoot: root, ...options }) };
}

function unresolvedFixture(t, subset = false) {
  const f = fixture(t);
  fs.writeFileSync(path.join(f.root, 'frame.csv'), `${header}\n` +
    'owner_alpha/app.py::1::0,owner/alpha,app.py,production,langchain,.invoke,1\n' +
    'owner_alpha/app.py::2::0,owner/alpha,app.py,test_support,langchain,.invoke,2\n' +
    'owner_zeta/app.py::1::0,owner/zeta,app.py,test,langchain,.invoke,1\n');
  const calls = [
    { call_id: 'owner_alpha/app.py::1::0', repo: 'owner/alpha', rel_path: 'app.py', code_kind: 'production',
      framework: 'langchain', call_line: 1, source_match: 'source_unresolved', status: 'source_unresolved', configurations: [] },
    { call_id: 'owner_alpha/app.py::2::0', repo: 'owner/alpha', rel_path: 'app.py', code_kind: 'test_support',
      framework: 'langchain', call_line: 2, source_match: 'source_unresolved', status: 'source_unresolved', configurations: [] },
    { call_id: 'owner_zeta/app.py::1::0', repo: 'owner/zeta', rel_path: 'app.py', code_kind: 'test',
      framework: 'langchain', call_line: 1, source_match: 'source_unresolved', status: 'source_unresolved', configurations: [] },
  ];
  f.data['calls.json'] = subset ? calls.slice(0, 2) : calls;
  f.data['sources.json'] = [
    { repo: 'owner/alpha', rel_path: 'app.py', status: 'FileNotFoundError' },
    ...(subset ? [] : [{ repo: 'owner/zeta', rel_path: 'app.py', status: 'FileNotFoundError' }]),
  ];
  const single = { ...stats(), denominator_calls: 1, denominator_repos: 1,
    statuses: { source_unresolved: 1 }, status_repos: { source_unresolved: 1 } };
  f.data['summary.json'].all_calls = {
    ...stats(), denominator_calls: subset ? 2 : 3, denominator_repos: subset ? 1 : 2,
    statuses: { source_unresolved: subset ? 2 : 3 }, status_repos: { source_unresolved: subset ? 1 : 2 },
  };
  f.data['summary.json'].source_matches = { source_unresolved: subset ? 2 : 3 };
  f.data['summary.json'].by_code_kind = {
    production: structuredClone(single), test_support: structuredClone(single),
    ...(subset ? {} : { test: structuredClone(single) }),
  };
  f.manifest.selection = {
    subset, limit_repos: subset ? 1 : null,
    selected_repos: subset ? ['owner/alpha'] : ['owner/alpha', 'owner/zeta'],
    full_call_count: 3, full_repo_count: 2,
  };
  f.data['summary.json'].selection = f.manifest.selection;
  f.save();
  return f;
}

function positiveFixture(t) {
  const f = fixture(t);
  const id = 'owner_alpha/app.py::1::0';
  const source = path.join(f.repos, 'owner_alpha', 'app.py');
  fs.mkdirSync(path.dirname(source));
  fs.writeFileSync(source, 'model.invoke("hello")\n');
  const sourceHash = digest(fs.readFileSync(source));
  fs.writeFileSync(path.join(f.root, 'frame.csv'), `${header}\n${id},owner/alpha,app.py,production,langchain,.invoke,1\n`);
  const item = { kind: 'Name', label: 'search', file: 'app.py' };
  f.data['calls.json'] = [{ call_id: id, repo: 'owner/alpha', rel_path: 'app.py',
    code_kind: 'production', framework: 'langchain', call_line: 1, source_match: 'exact',
    status: 'identified_nonempty_collection', configurations: [{ route: 'construction', parameter: 'tools',
      collection: { state: 'nonempty', items: [item], reasons: [], trace: [] },
      trace: [], configured_tool_choice: [] }] }];
  f.data['sources.json'] = [{ repo: 'owner/alpha', rel_path: 'app.py', status: 'parsed', sha256: sourceHash }];
  f.data['tools.json'] = [{ kind: 'Name', label: 'search', call_sites: 1,
    production_calls: 1, repos: ['owner/alpha'], example: { call_id: id, ...item } }];
  const positive = { ...stats(), denominator_calls: 1, denominator_repos: 1,
    statuses: { identified_nonempty_collection: 1 }, identified_nonempty_calls: 1,
    identified_nonempty_pct: 100, identified_nonempty_repos: 1,
    status_repos: { identified_nonempty_collection: 1 }, nonempty_or_unresolved_configuration_calls: 1,
    identified_list_size_distribution: { '1': 1 }, positive_routes: { construction: 1 },
    positive_by_repo: { 'owner/alpha': 1 } };
  f.data['summary.json'].all_calls = structuredClone(positive);
  f.data['summary.json'].by_code_kind = { production: structuredClone(positive) };
  f.data['summary.json'].source_matches = { exact: 1 };
  f.manifest.selection = { subset: false, limit_repos: null, selected_repos: ['owner/alpha'],
    full_call_count: 1, full_repo_count: 1 };
  f.data['summary.json'].selection = f.manifest.selection;
  f.save();
  return { ...f, source, sourceHash };
}

test('positive tool configuration verifies literal counts and source hash', t => {
  const f = positiveFixture(t);
  const result = f.verify();
  assert.equal(result.verified, true);
  assert.deepEqual(result.counts, { identified_nonempty_collection: 1 });
  assert.equal(result.linked_configuration_calls, 1);
  assert.equal(result.linked_configuration_repos, 1);
  assert.equal(result.linked_configuration_pct, 100);
  assert.equal(result.nonempty_collection_repos, 1);
  assert.equal(result.nonempty_collection_repo_pct, 100);
  assert.equal(result.current_source_hashes_rechecked, 1);
  assert.equal(result.source_failures, 0);
});

test('changed parsed source is rejected', t => {
  const f = positiveFixture(t);
  fs.appendFileSync(f.source, '# changed\n');
  assert.throws(() => f.verify(), Error);
});

test('missing parsed source is rejected', t => {
  const f = positiveFixture(t);
  fs.unlinkSync(f.source);
  assert.throws(() => f.verify(), Error);
});

test('reposDir override supersedes manifest source root', t => {
  const f = positiveFixture(t);
  const replacement = path.join(f.root, 'replacement');
  fs.renameSync(f.repos, replacement);
  assert.equal(f.verify({ reposDir: replacement }).current_source_hashes_rechecked, 1);
});

test('baseline matches portable original repos suffix', t => {
  const f = positiveFixture(t);
  const baseline = path.join(f.root, 'baseline.json');
  fs.writeFileSync(baseline, JSON.stringify({ inspected_sources: {
    '/original/machine/repos/owner_alpha/app.py': f.sourceHash,
  } }));
  const result = f.verify({ baselineManifest: baseline });
  assert.equal(result.baseline_checked, true);
  assert.equal(result.original_source_hash_matches, 1);
  assert.equal(result.additional_dependency_sources, 0);
  assert.equal(result.baseline_manifest_sha256, digest(fs.readFileSync(baseline)));
});

test('matching baseline identity with a different hash is rejected', t => {
  const f = positiveFixture(t);
  const baseline = path.join(f.root, 'baseline.json');
  fs.writeFileSync(baseline, JSON.stringify({ inspected_sources: {
    '/original/machine/repos/owner_alpha/app.py': '0'.repeat(64),
  } }));
  assert.throws(() => f.verify({ baselineManifest: baseline }), Error);
});

test('parsed source absent from baseline is reported additional', t => {
  const f = positiveFixture(t);
  const baseline = path.join(f.root, 'baseline.json');
  fs.writeFileSync(baseline, JSON.stringify({ inspected_sources: {} }));
  assert.equal(f.verify({ baselineManifest: baseline }).additional_dependency_sources, 1);
});

for (const field of ['call_sites', 'production_calls']) {
  test(`tool inventory ${field} is recomputed`, t => {
    const f = positiveFixture(t);
    f.data['tools.json'][0][field] = 2;
    f.save();
    assert.throws(() => f.verify(), Error);
  });
}

test('tool inventory distinct repo names are recomputed', t => {
  const f = positiveFixture(t);
  f.data['tools.json'][0].repos = ['owner/other'];
  f.save();
  assert.throws(() => f.verify(), Error);
});

test('schema 2 requires source_match on every call despite correct output hashes', t => {
  const f = positiveFixture(t);
  delete f.data['calls.json'][0].source_match;
  f.save();
  assert.throws(() => f.verify(), Error);
});

test('schema 2 requires summary source_matches despite correct output hashes', t => {
  const f = positiveFixture(t);
  delete f.data['summary.json'].source_matches;
  f.save();
  assert.throws(() => f.verify(), Error);
});

for (const field of ['identified_list_size_distribution', 'positive_routes', 'positive_by_repo', 'status_repos']) {
  test(`positive ${field} is recomputed`, t => {
    const f = positiveFixture(t);
    f.data['summary.json'].all_calls[field] = {};
    f.save();
    assert.throws(() => f.verify(), Error);
  });
}

test('source match counts are recomputed', t => {
  const f = positiveFixture(t);
  f.data['summary.json'].source_matches = { exact: 2 };
  f.save();
  assert.throws(() => f.verify(), Error);
});

test('positive status cannot label empty configuration state', t => {
  const f = positiveFixture(t);
  f.data['calls.json'][0].configurations[0].collection = { state: 'empty', items: [], reasons: [], trace: [] };
  f.save();
  assert.throws(() => f.verify(), Error);
});

for (const [state, status, linked] of [
  ['empty', 'explicit_empty_or_none', 0],
  ['none', 'explicit_empty_or_none', 0],
  ['unresolved', 'configured_collection_unresolved', 1],
]) {
  test(`valid ${state} collection classification verifies`, t => {
    const f = positiveFixture(t);
    f.data['calls.json'][0].status = status;
    f.data['calls.json'][0].configurations[0].collection = {
      state, items: [], reasons: state === 'unresolved' ? ['dynamic_collection'] : [], trace: [],
    };
    f.data['tools.json'] = [];
    const expected = { ...stats(), denominator_calls: 1, denominator_repos: 1,
      statuses: { [status]: 1 }, status_repos: { [status]: 1 },
      nonempty_or_unresolved_configuration_calls: linked };
    f.data['summary.json'].all_calls = structuredClone(expected);
    f.data['summary.json'].by_code_kind = { production: structuredClone(expected) };
    f.save();
    assert.equal(f.verify().verified, true);
  });
}

test('quoted comma doubled quote and multiline frame pattern parse correctly', t => {
  const f = positiveFixture(t);
  fs.writeFileSync(path.join(f.root, 'frame.csv'), `\ufeff${header}\r\n` +
    'owner_alpha/app.py::1::0,owner/alpha,app.py,production,langchain,"method, ""quoted""\npattern",1\r\n');
  f.save();
  assert.equal(f.verify().frame_verified, true);
});

test('parsed source symlink escaping repos root is rejected', t => {
  const f = positiveFixture(t);
  const external = path.join(f.root, 'external.py');
  fs.writeFileSync(external, fs.readFileSync(f.source));
  fs.unlinkSync(f.source);
  try {
    fs.symlinkSync(external, f.source, 'file');
  } catch (error) {
    if (error.code === 'EPERM' || error.code === 'EACCES') {
      t.skip('Host does not permit creating file symlinks');
      return;
    }
    throw error;
  }
  assert.throws(() => f.verify(), Error);
});

test('full frame with unresolved sources retains distinct site and repo counts', t => {
  const f = unresolvedFixture(t);
  const result = f.verify();
  assert.equal(result.verified, true);
  assert.equal(result.unique_calls, 3);
  assert.equal(result.subset, false);
  assert.equal(result.frame_verified, true);
  assert.equal(result.linked_configuration_calls, 0);
});

test('subset uses first sorted repository and preserves every call', t => {
  const f = unresolvedFixture(t, true);
  const result = f.verify();
  assert.equal(result.unique_calls, 2);
  assert.equal(result.subset, true);
  assert.equal(result.frame_verified, true);
});

for (const [field, value] of [['call_id', 'different'], ['repo', 'owner/other'],
  ['rel_path', 'elsewhere.py'], ['code_kind', 'test'], ['framework', 'other'], ['call_line', 9]]) {
  test(`frame rejects mismatched selected ${field}`, t => {
    const f = unresolvedFixture(t);
    f.data['calls.json'][0][field] = value;
    f.save();
    assert.throws(() => f.verify());
  });
}

test('duplicate selected call IDs fail', t => {
  const f = unresolvedFixture(t);
  f.data['calls.json'][1].call_id = 'owner_alpha/app.py::1::0';
  f.save();
  assert.throws(() => f.verify());
});

test('duplicate frame IDs fail', t => {
  const f = unresolvedFixture(t);
  fs.appendFileSync(path.join(f.root, 'frame.csv'), 'owner_alpha/app.py::1::0,owner/alpha,app.py,production,langchain,.invoke,1\n');
  f.save();
  assert.throws(() => f.verify());
});

test('null limit requires full selection', t => {
  const f = unresolvedFixture(t, true);
  f.manifest.selection.limit_repos = null;
  f.save();
  assert.throws(() => f.verify());
});

test('unresolved source status requires empty configurations', t => {
  const f = unresolvedFixture(t);
  f.data['calls.json'][0].configurations = [{}];
  f.save();
  assert.throws(() => f.verify());
});

for (const [field, value] of [['repo', '../outside'], ['rel_path', '../outside.py'],
  ['rel_path', '/outside.py'], ['rel_path', 'C:/outside.py']]) {
  test(`unsafe source ${field} ${value} fails`, t => {
    const f = unresolvedFixture(t);
    f.data['sources.json'][0][field] = value;
    f.save();
    assert.throws(() => f.verify());
  });
}

test('empty schema 2 audit verifies without baseline or side effects', t => {
  const f = fixture(t);
  const before = fs.readdirSync(f.input).sort();
  const result = f.verify();
  assert.equal(result.verified, true);
  assert.equal(result.unique_calls, 0);
  assert.equal(result.frame_verified, true);
  assert.equal(result.subset, false);
  assert.equal(result.baseline_checked, false);
  assert.equal(result.linked_configuration_calls, 0);
  assert.equal(result.linked_configuration_repos, 0);
  assert.equal(result.linked_configuration_pct, 0);
  assert.equal(result.nonempty_collection_repos, 0);
  assert.equal(result.nonempty_collection_repo_pct, 0);
  assert.equal(result.current_source_hashes_rechecked, 0);
  assert.deepEqual(fs.readdirSync(f.input).sort(), before);
  assert.doesNotThrow(() => JSON.stringify(result));
});

test('returned validation objects are independent', t => {
  const f = fixture(t);
  const first = f.verify();
  first.verified = false;
  assert.equal(f.verify().verified, true);
});

test('valid explicit limit over empty frame is not a subset', t => {
  const f = fixture(t);
  f.manifest.selection.limit_repos = 2;
  f.save();
  assert.equal(f.verify().subset, false);
});

test('optional BOM and CRLF frame are accepted', t => {
  const f = fixture(t);
  fs.writeFileSync(path.join(f.root, 'frame.csv'), `\ufeff${header}\r\n`);
  f.save();
  assert.equal(f.verify().frame_verified, true);
});

for (const filename of ['calls.json', 'tools.json', 'sources.json', 'summary.json', 'manifest.json']) {
  test(`schema 2 requires ${filename}`, t => {
    const f = fixture(t);
    fs.unlinkSync(path.join(f.input, filename));
    assert.throws(() => f.verify());
  });
}

for (const filename of ['calls.json', 'tools.json', 'sources.json', 'summary.json']) {
  test(`schema 2 requires hash entry for ${filename}`, t => {
    const f = fixture(t);
    delete f.manifest.outputs_sha256[filename];
    fs.writeFileSync(path.join(f.input, 'manifest.json'), JSON.stringify(f.manifest));
    assert.throws(() => f.verify());
  });
  test(`changed ${filename} bytes fail hash verification`, t => {
    const f = fixture(t);
    fs.appendFileSync(path.join(f.input, filename), '\n');
    assert.throws(() => f.verify());
  });
}

test('changed input bytes fail hash verification', t => {
  const f = fixture(t);
  fs.appendFileSync(path.join(f.root, 'frame.csv'), '\n');
  assert.throws(() => f.verify());
});

test('missing listed input fails verification', t => {
  const f = fixture(t);
  fs.unlinkSync(path.join(f.root, 'frame.csv'));
  assert.throws(() => f.verify());
});

for (const bad of ['bad', 'z'.repeat(64), '', null, 123]) {
  test(`malformed SHA256 ${JSON.stringify(bad)} is rejected`, t => {
    const f = fixture(t);
    f.manifest.inputs_sha256['frame.csv'] = bad;
    fs.writeFileSync(path.join(f.input, 'manifest.json'), JSON.stringify(f.manifest));
    assert.throws(() => f.verify());
  });
}

for (const name of ['../outside.json', 'dir/calls.json', '/absolute.json', 'dir\\calls.json']) {
  test(`unsafe output basename ${name} is rejected`, t => {
    const f = fixture(t);
    f.manifest.outputs_sha256[name] = '0'.repeat(64);
    fs.writeFileSync(path.join(f.input, 'manifest.json'), JSON.stringify(f.manifest));
    assert.throws(() => f.verify());
  });
}

test('relative inputs may not escape repository root', t => {
  const f = fixture(t);
  f.manifest.inputs_sha256['../outside'] = '0'.repeat(64);
  fs.writeFileSync(path.join(f.input, 'manifest.json'), JSON.stringify(f.manifest));
  assert.throws(() => f.verify());
});

test('explicit absolute external input is read and preserved', t => {
  const f = fixture(t);
  const externalRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'tool-audit-external-'));
  t.after(() => fs.rmSync(externalRoot, { recursive: true, force: true }));
  const external = path.join(externalRoot, 'input.txt');
  fs.writeFileSync(external, 'external source identity');
  f.manifest.inputs_sha256[external] = digest('external source identity');
  f.save();
  assert.equal(f.verify().verified, true);
  assert.equal(fs.readFileSync(external, 'utf8'), 'external source identity');
});

test('version 2 requires frame metadata', t => {
  const f = fixture(t);
  delete f.manifest.frame_csv;
  f.save();
  assert.throws(() => f.verify());
});

test('frame path requires matching input hash entry', t => {
  const f = fixture(t);
  delete f.manifest.inputs_sha256['frame.csv'];
  fs.writeFileSync(path.join(f.input, 'manifest.json'), JSON.stringify(f.manifest));
  assert.throws(() => f.verify());
});

test('summary selection must equal manifest selection', t => {
  const f = fixture(t);
  f.data['summary.json'].selection = { ...f.manifest.selection, subset: true };
  f.save();
  assert.throws(() => f.verify());
});

for (const field of ['full_call_count', 'full_repo_count']) {
  test(`selection ${field} must match full frame`, t => {
    const f = fixture(t);
    f.manifest.selection[field] = 1;
    f.save();
    assert.throws(() => f.verify());
  });
}

for (const field of ['denominator_calls', 'denominator_repos', 'identified_nonempty_calls',
  'identified_nonempty_pct', 'identified_nonempty_repos', 'nonempty_or_unresolved_configuration_calls']) {
  test(`recomputes all_calls ${field}`, t => {
    const f = fixture(t);
    f.data['summary.json'].all_calls[field] = 1;
    f.save();
    assert.throws(() => f.verify());
  });
}

test('zero omitted status keys are accepted', t => {
  const f = fixture(t);
  f.data['summary.json'].all_calls.statuses.source_unresolved = 0;
  f.save();
  assert.equal(f.verify().verified, true);
});

test('unexplained nonzero status keys are rejected', t => {
  const f = fixture(t);
  f.data['summary.json'].all_calls.statuses.source_unresolved = 1;
  f.save();
  assert.throws(() => f.verify());
});

test('by_code_kind must contain exactly kinds present in calls', t => {
  const f = fixture(t);
  f.data['summary.json'].by_code_kind.production = stats();
  f.save();
  assert.throws(() => f.verify());
});

test('unexplained tool inventory item is rejected', t => {
  const f = fixture(t);
  f.data['tools.json'] = [{ kind: 'name', label: 'search', call_sites: 1,
    production_calls: 1, repos: ['owner/alpha'], example: 'search' }];
  f.save();
  assert.throws(() => f.verify());
});

test('duplicate tool inventory keys are rejected', t => {
  const f = fixture(t);
  const item = { kind: 'name', label: 'search', call_sites: 1,
    production_calls: 1, repos: ['owner/alpha'], example: 'search' };
  f.data['tools.json'] = [item, { ...item }];
  f.save();
  assert.throws(() => f.verify());
});

for (const csv of [
  `${header},call_id\n`,
  'call_id,repo\n',
  `${header}\n"unterminated,owner/repo,app.py,production,langchain,.invoke,1\n`,
  `${header}\na,owner/repo,app.py,production,langchain,.invoke\n`,
]) {
  test(`rejects malformed frame ${JSON.stringify(csv)}`, t => {
    const f = fixture(t);
    fs.writeFileSync(path.join(f.root, 'frame.csv'), csv);
    f.save();
    assert.throws(() => f.verify());
  });
}

test('legacy audit without frame metadata marks frame unavailable', t => {
  const f = fixture(t);
  delete f.manifest.schema_version;
  delete f.manifest.frame_csv;
  delete f.manifest.selection;
  delete f.data['summary.json'].selection;
  f.save();
  const result = f.verify();
  assert.equal(result.verified, true);
  assert.equal(result.frame_verified, false);
  assert.equal(result.baseline_checked, false);
});

test('optional baseline is loaded only when requested', t => {
  const f = fixture(t);
  assert.equal(f.verify().baseline_checked, false);
  assert.throws(() => f.verify({ baselineManifest: path.join(f.root, 'missing.json') }));
});

test('provided empty baseline is checked', t => {
  const f = fixture(t);
  const baseline = path.join(f.root, 'baseline.json');
  fs.writeFileSync(baseline, JSON.stringify({ inspected_sources: {} }));
  assert.equal(f.verify({ baselineManifest: baseline }).baseline_checked, true);
});

test('successful CLI creates validation.json in a fresh output directory', t => {
  const f = fixture(t);
  const output = path.join(f.root, 'validation');
  assert.equal(main([f.input, output, '--repo-root', f.root]), 0);
  const validation = JSON.parse(fs.readFileSync(path.join(output, 'validation.json'), 'utf8'));
  assert.equal(validation.verified, true);
});

test('CLI refuses existing output before reading invalid input', t => {
  const f = fixture(t);
  const output = path.join(f.root, 'keep');
  fs.mkdirSync(output);
  fs.writeFileSync(path.join(output, 'sentinel'), 'preserve');
  const result = spawnSync(process.execPath, [verifier, path.join(f.root, 'missing'), output], { encoding: 'utf8' });
  assert.notEqual(result.status, 0);
  assert.match(result.stderr + result.stdout, /exists/i);
  assert.equal(fs.readFileSync(path.join(output, 'sentinel'), 'utf8'), 'preserve');
});

for (const extra of [['--unknown'], ['--repo-root'], ['--repos-dir'], ['--baseline-manifest']]) {
  test(`CLI rejects invalid flags ${extra.join(' ')}`, t => {
    const f = fixture(t);
    const output = path.join(f.root, 'validation');
    const result = spawnSync(process.execPath, [verifier, f.input, output, ...extra], { encoding: 'utf8' });
    assert.notEqual(result.status, 0);
    assert.equal(fs.existsSync(output), false);
  });
}
