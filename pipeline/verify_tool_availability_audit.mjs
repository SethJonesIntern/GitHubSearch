// Independent JSON/count/hash verification; never runs application code.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

const REPOSITORY_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const OUTPUTS = ['calls.json', 'summary.json', 'tools.json', 'sources.json'];
const KINDS = new Set(['production', 'test', 'test_support']);
const POSITIVE = 'identified_nonempty_collection';
const check = (condition, message) => { if (!condition) throw new Error(message); };
const hash = file => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const readJSON = file => JSON.parse(fs.readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
const object = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const digest = value => typeof value === 'string' && /^[a-fA-F0-9]{64}$/.test(value);
const exists = file => { try { fs.lstatSync(file); return true; } catch (e) { if (e.code === 'ENOENT') return false; throw e; } };
const within = (root, file) => {
  const relative = path.relative(root, file);
  return relative === '' || (!relative.startsWith(`..${path.sep}`) && relative !== '..' && !path.isAbsolute(relative));
};
function inputPath(root, value, field) {
  check(typeof value === 'string' && value.length > 0 && !value.includes('\0'), `Invalid ${field} path`);
  const result = path.resolve(root, value);
  if (!path.isAbsolute(value)) {
    check(!value.includes('\\') && !/^[A-Za-z]:/.test(value) && within(root, result), `Unsafe ${field} path: ${value}`);
  }
  return result;
}
function relPath(value, field = 'rel_path') {
  check(typeof value === 'string' && value.length > 0 && !/[\\:\x00-\x1f]/.test(value)
    && value.split('/').every(part => part && part !== '.' && part !== '..'), `Unsafe ${field}: ${value}`);
  return value;
}
function repoName(value) {
  check(typeof value === 'string' && /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(value)
    && value.split('/').every(part => part !== '.' && part !== '..'), `Unsafe repo: ${value}`);
  return value;
}
function coordinate(value, field) {
  check((typeof value === 'number' || typeof value === 'string') && /^[0-9]+$/.test(String(value)), `Invalid ${field}`);
  const result = Number(value);
  check(Number.isSafeInteger(result) && result >= (field === 'call_line' ? 1 : 0), `Invalid ${field}`);
  return result;
}
function callIdentity(row) {
  const file = `${row.repo.replaceAll('/', '_')}/${row.rel_path}`;
  const prefix = `${file}::${coordinate(row.call_line, 'call_line')}::`;
  check(typeof row.call_id === 'string' && row.call_id.startsWith(prefix), 'Invalid call_id file/call_line identity');
  const column = row.call_id.slice(prefix.length);
  coordinate(column, 'call_col');
  check(String(Number(column)) === column, 'Invalid call_id call_col identity');
  if (Object.hasOwn(row, 'call_col')) check(coordinate(row.call_col, 'call_col') === Number(column), 'call_col identity mismatch');
  if (Object.hasOwn(row, 'repo_slug')) check(row.repo_slug === row.repo.replaceAll('/', '_'), 'repo_slug mismatch');
}
function hashMap(value, field) {
  check(object(value), `Malformed ${field} hash map`);
  for (const [name, expected] of Object.entries(value)) check(name.length > 0 && digest(expected), `Malformed ${field} hash: ${name}`);
}
function same(actual, expected, field) {
  if (typeof expected === 'number') {
    check(typeof actual === 'number' && Number.isFinite(actual) && Math.abs(actual - expected) <= 1e-9, `${field} mismatch`);
  } else if (Array.isArray(expected)) {
    check(Array.isArray(actual) && actual.length === expected.length, `${field} mismatch`);
    expected.forEach((value, i) => same(actual[i], value, `${field}[${i}]`));
  } else if (object(expected)) {
    check(object(actual) && Object.keys(actual).length === Object.keys(expected).length, `${field} mismatch`);
    for (const [key, value] of Object.entries(expected)) same(actual[key], value, `${field}.${key}`);
  } else check(actual === expected, `${field} mismatch`);
}
function countMap(actual, expected, field) {
  check(object(actual), `${field} is missing`);
  for (const key of new Set([...Object.keys(actual), ...Object.keys(expected)])) {
    const value = Object.hasOwn(actual, key) ? actual[key] : 0;
    const wanted = Object.hasOwn(expected, key) ? expected[key] : 0;
    check(Number.isSafeInteger(value) && value >= 0 && value === wanted, `${field} count mismatch: ${key}`);
  }
}
function increment(counts, key) {
  Object.defineProperty(counts, key, { value: (Object.hasOwn(counts, key) ? counts[key] : 0) + 1,
    writable: true, enumerable: true, configurable: true });
}

function parseCSV(raw) {
  const text = raw.replace(/^\uFEFF/, '');
  const rows = [];
  let row = [], field = '', state = 'start', pending = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i]; pending = true;
    if (state === 'quoted') {
      if (c === '"') {
        if (text[i + 1] === '"') { field += '"'; i++; }
        else state = 'closed';
      } else field += c;
      continue;
    }
    if (c === ',' || c === '\r' || c === '\n') {
      row.push(field); field = ''; state = 'start';
      if (c !== ',') {
        if (c === '\r' && text[i + 1] === '\n') i++;
        rows.push(row); row = []; pending = false;
      }
    } else {
      check(state !== 'closed', 'Malformed frame CSV quoting');
      if (c === '"') { check(state === 'start', 'Malformed frame CSV quoting'); state = 'quoted'; }
      else { field += c; state = 'unquoted'; }
    }
  }
  check(state !== 'quoted', 'Malformed frame CSV: unterminated quote');
  if (pending) { row.push(field); rows.push(row); }
  const headers = rows.shift() ?? [];
  const required = ['call_id', 'repo', 'rel_path', 'code_kind', 'framework', 'pattern', 'call_line'];
  check(new Set(headers).size === headers.length && required.every(h => headers.includes(h)), 'Missing or duplicate frame headers');
  return rows.map(values => {
    check(values.length === headers.length, 'Malformed frame CSV field count');
    return Object.fromEntries(headers.map((h, i) => [h, values[i]]));
  });
}
function validateFrame(frameFile, calls, selection) {
  const frame = parseCSV(fs.readFileSync(frameFile, 'utf8'));
  const ids = new Set();
  for (const row of frame) {
    check(row.call_id && !ids.has(row.call_id), 'Duplicate or empty frame call_id'); ids.add(row.call_id);
    repoName(row.repo); relPath(row.rel_path);
    check(KINDS.has(row.code_kind), 'Invalid frame code_kind');
    coordinate(row.call_line, 'call_line');
    if (Object.hasOwn(row, 'call_col')) coordinate(row.call_col, 'call_col');
    callIdentity(row);
  }
  const repos = [...new Set(frame.map(r => r.repo))].sort();
  check(object(selection), 'Missing selection metadata');
  const limit = selection.limit_repos;
  check(limit === null || (Number.isSafeInteger(limit) && limit > 0), 'Invalid selection limit_repos');
  const selected = limit === null ? repos : repos.slice(0, limit);
  const expected = { subset: selected.length !== repos.length, limit_repos: limit,
    selected_repos: selected, full_call_count: frame.length, full_repo_count: repos.length };
  same(selection, expected, 'selection');
  const selectedSet = new Set(selected);
  const wanted = new Map(frame.filter(r => selectedSet.has(r.repo)).map(r => [r.call_id, r]));
  check(calls.length === wanted.size, 'Selected frame call count mismatch');
  for (const call of calls) {
    const saved = wanted.get(call.call_id);
    check(saved, `Call absent from selected frame: ${call.call_id}`);
    for (const key of ['repo', 'rel_path', 'code_kind', 'framework']) same(call[key], saved[key], `frame ${key}`);
    same(coordinate(call.call_line, 'call_line'), coordinate(saved.call_line, 'call_line'), 'frame call_line');
    if (Object.hasOwn(call, 'pattern')) same(call.pattern, saved.pattern, 'frame pattern');
    if (Object.hasOwn(saved, 'call_col') && Object.hasOwn(call, 'call_col')) {
      same(coordinate(call.call_col, 'call_col'), coordinate(saved.call_col, 'call_col'), 'frame call_col');
    }
  }
  return expected;
}
function computedStats(rows) {
  const statuses = {}, statusRepos = {}, sizes = {}, routes = {}, byRepo = {};
  const positive = rows.filter(r => r.status === POSITIVE);
  for (const row of rows) increment(statuses, row.status);
  for (const status of Object.keys(statuses)) statusRepos[status] = new Set(rows.filter(r => r.status === status).map(r => r.repo)).size;
  for (const row of positive) {
    increment(sizes, String(row.configurations.reduce((sum, c) => sum + c.collection.items.length, 0)));
    for (const route of new Set(row.configurations.map(c => c.route))) increment(routes, route);
    increment(byRepo, row.repo);
  }
  return { denominator_calls: rows.length, denominator_repos: new Set(rows.map(r => r.repo)).size,
    statuses, status_repos: statusRepos, identified_nonempty_calls: positive.length,
    identified_nonempty_pct: rows.length ? 100 * positive.length / rows.length : 0,
    identified_nonempty_repos: new Set(positive.map(r => r.repo)).size,
    nonempty_or_unresolved_configuration_calls: rows.filter(r => [POSITIVE, 'configured_collection_unresolved'].includes(r.status)).length,
    identified_list_size_distribution: sizes, positive_routes: routes, positive_by_repo: byRepo };
}
function verifyStats(actual, expected, label) {
  check(object(actual), `Missing ${label} statistics`);
  for (const [key, value] of Object.entries(expected)) {
    if (object(value)) countMap(actual[key], value, `${label}.${key}`);
    else same(actual[key], value, `${label}.${key}`);
  }
}
function validateCalls(calls) {
  const ids = new Set();
  for (const row of calls) {
    check(object(row) && typeof row.call_id === 'string' && row.call_id && !ids.has(row.call_id), 'Duplicate or invalid call_id');
    ids.add(row.call_id); repoName(row.repo); relPath(row.rel_path);
    check(KINDS.has(row.code_kind), 'Invalid call code_kind');
    check(typeof row.framework === 'string', 'Invalid call framework');
    coordinate(row.call_line, 'call_line');
    callIdentity(row);
    check(typeof row.source_match === 'string', 'Missing call source_match');
    check(Array.isArray(row.configurations), 'Invalid call configurations');
    for (const conf of row.configurations) {
      check(object(conf) && typeof conf.route === 'string' && object(conf.collection)
        && ['nonempty', 'unresolved', 'empty', 'none'].includes(conf.collection.state)
        && Array.isArray(conf.collection.items), 'Invalid configuration collection');
      check(conf.collection.state !== 'nonempty' || conf.collection.items.length > 0, 'Nonempty collection has no items');
      check(!['empty', 'none'].includes(conf.collection.state) || conf.collection.items.length === 0, 'Empty collection contains items');
      for (const item of conf.collection.items) check(object(item) && typeof item.kind === 'string'
        && typeof item.label === 'string', 'Invalid tool item');
    }
    const states = new Set(row.configurations.map(c => c.collection.state));
    let expected;
    if (!row.configurations.length) {
      check(['source_unresolved', 'no_identified_configuration'].includes(row.status), 'Status/configuration mismatch');
      continue;
    }
    if (states.has('unresolved')) expected = 'configured_collection_unresolved';
    else if (states.has('nonempty')) expected = POSITIVE;
    else expected = 'explicit_empty_or_none';
    check(row.status === expected, 'Status/configuration mismatch');
  }
}
function verifyInventory(tools, calls) {
  const expected = new Map();
  for (const call of calls.filter(r => r.status === POSITIVE)) {
    for (const conf of call.configurations) for (const item of conf.collection.items) {
      const key = JSON.stringify([item.kind, item.label]);
      if (!expected.has(key)) expected.set(key, { calls: new Set(), production: new Set(), repos: new Set() });
      const v = expected.get(key); v.calls.add(call.call_id); v.repos.add(call.repo);
      if (call.code_kind === 'production') v.production.add(call.call_id);
    }
  }
  const seen = new Set();
  for (const tool of tools) {
    check(object(tool) && typeof tool.kind === 'string' && typeof tool.label === 'string', 'Invalid tool inventory row');
    const key = JSON.stringify([tool.kind, tool.label]);
    check(expected.has(key) && !seen.has(key), 'Duplicate or unexplained tool inventory item'); seen.add(key);
    const v = expected.get(key);
    same(tool.call_sites, v.calls.size, 'tool call_sites');
    same(tool.production_calls, v.production.size, 'tool production_calls');
    same(tool.repos, [...v.repos].sort(), 'tool repos');
    check(object(tool.example) && v.calls.has(tool.example.call_id)
      && tool.example.kind === tool.kind && tool.example.label === tool.label, 'Invalid tool inventory example');
  }
  check(seen.size === expected.size, 'Missing tool inventory items');
}

export function verifyAudit(inputDir, { repoRoot = REPOSITORY_ROOT, reposDir = null, baselineManifest = null } = {}) {
  const root = path.resolve(repoRoot), input = path.resolve(inputDir);
  const manifestFile = path.join(input, 'manifest.json');
  const manifest = readJSON(manifestFile);
  check(object(manifest), 'Invalid manifest');
  const v2 = manifest.schema_version === 2;
  check(manifest.schema_version === undefined || v2, 'Unsupported manifest schema_version');
  hashMap(manifest.inputs_sha256, 'inputs_sha256'); hashMap(manifest.outputs_sha256, 'outputs_sha256');
  if (v2) {
    for (const name of OUTPUTS) check(Object.hasOwn(manifest.outputs_sha256, name), `Missing output hash: ${name}`);
    check(object(manifest.selection) && typeof manifest.frame_csv === 'string' && typeof manifest.repos_dir === 'string', 'Missing schema 2 frame/selection/repos metadata');
  }
  for (const [name, expected] of Object.entries(manifest.outputs_sha256)) {
    check(name !== '.' && name !== '..' && !/[\\/:\x00-\x1f]/.test(name) && path.basename(name) === name, `Unsafe output name: ${name}`);
    check(hash(path.join(input, name)).toLowerCase() === expected.toLowerCase(), `Output hash mismatch: ${name}`);
  }
  const resolvedInputs = new Map();
  for (const [name, expected] of Object.entries(manifest.inputs_sha256)) {
    const file = inputPath(root, name, 'input');
    check(hash(file).toLowerCase() === expected.toLowerCase(), `Input hash mismatch: ${name}`);
    resolvedInputs.set(file, expected);
  }
  const calls = readJSON(path.join(input, 'calls.json'));
  const summary = readJSON(path.join(input, 'summary.json'));
  const sources = readJSON(path.join(input, 'sources.json'));
  const toolsFile = path.join(input, 'tools.json');
  const tools = exists(toolsFile) ? readJSON(toolsFile) : [];
  check(Array.isArray(calls) && Array.isArray(sources) && Array.isArray(tools) && object(summary), 'Invalid audit JSON types');
  validateCalls(calls);
  const stats = computedStats(calls);
  verifyStats(summary.all_calls, stats, 'all_calls');
  const kinds = [...new Set(calls.map(r => r.code_kind))].sort();
  check(object(summary.by_code_kind), 'Missing by_code_kind');
  same(Object.keys(summary.by_code_kind).sort(), kinds, 'by_code_kind keys');
  for (const kind of kinds) verifyStats(summary.by_code_kind[kind], computedStats(calls.filter(r => r.code_kind === kind)), kind);
  const matches = {};
  for (const call of calls) { if (call.source_match !== undefined) increment(matches, call.source_match); }
  countMap(summary.source_matches, matches, 'source_matches');
  verifyInventory(tools, calls);
  let selection = manifest.selection ?? null, frameVerified = false;
  if (manifest.frame_csv !== undefined) {
    const frameFile = inputPath(root, manifest.frame_csv, 'frame_csv');
    check(resolvedInputs.has(frameFile), 'frame_csv missing matching inputs_sha256 entry');
    selection = validateFrame(frameFile, calls, selection);
    same(summary.selection, manifest.selection, 'summary.selection');
    frameVerified = true;
  } else check(!v2, 'Missing schema 2 frame_csv');
  const sourceRoot = inputPath(root, reposDir ?? manifest.repos_dir ?? 'pipeline/repos', 'repos_dir');
  let realSourceRoot = null;
  const sourceKeys = new Set(), sourceByKey = new Map();
  let rechecked = 0, failures = 0, originalMatches = 0, additional = 0;
  const normalize = value => value.replaceAll('\\', '/').toLowerCase();
  const originalKey = value => {
    const normalized = normalize(value);
    const marker = normalized.lastIndexOf('/repos/');
    return marker >= 0 ? normalized.slice(marker + 7) : normalize(path.resolve(root, value));
  };
  let baseline = null, baselineFile = null;
  if (baselineManifest !== null) {
    baselineFile = inputPath(root, baselineManifest, 'baseline_manifest');
    const data = readJSON(baselineFile);
    hashMap(data.inspected_sources, 'baseline inspected_sources');
    baseline = new Map();
    for (const [name, value] of Object.entries(data.inspected_sources)) {
      const key = originalKey(name);
      check(!baseline.has(key) || baseline.get(key).toLowerCase() === value.toLowerCase(), 'Conflicting baseline source hashes');
      baseline.set(key, value);
    }
  }
  for (const source of sources) {
    check(object(source), 'Invalid source row'); repoName(source.repo); relPath(source.rel_path);
    check(typeof source.status === 'string', 'Invalid source status');
    const key = `${source.repo}/${source.rel_path}`;
    check(!sourceKeys.has(key), 'Duplicate source identity'); sourceKeys.add(key); sourceByKey.set(key, source);
    if (source.status !== 'parsed') { failures++; continue; }
    check(digest(source.sha256), 'Malformed source sha256');
    const full = path.join(sourceRoot, source.repo.replaceAll('/', '_'), source.rel_path);
    realSourceRoot ??= fs.realpathSync(sourceRoot);
    const real = fs.realpathSync(full);
    check(within(realSourceRoot, real), `Unsafe source symlink escapes repos root: ${full}`);
    check(hash(real).toLowerCase() === source.sha256.toLowerCase(), `Source hash mismatch: ${full}`); rechecked++;
    if (baseline) {
      const suffix = normalize(`${source.repo.replaceAll('/', '_')}/${source.rel_path}`);
      const frozen = baseline.get(suffix) ?? baseline.get(originalKey(full));
      if (frozen !== undefined) {
        check(frozen.toLowerCase() === source.sha256.toLowerCase(), `Original snapshot source differs: ${full}`); originalMatches++;
      } else additional++;
    }
  }
  for (const call of calls) {
    const source = sourceByKey.get(`${call.repo}/${call.rel_path}`);
    if (call.status !== 'source_unresolved') check(source?.status === 'parsed', 'Call missing parsed source evidence');
    if (call.source_sha256 !== undefined) check(source?.status === 'parsed'
      && digest(call.source_sha256) && call.source_sha256.toLowerCase() === source.sha256.toLowerCase(), 'Call source hash mismatch');
  }
  const positives = calls.filter(r => r.status === POSITIVE), configured = calls.filter(r => r.configurations.length);
  const result = { audit_directory: input, audit_manifest_sha256: hash(manifestFile), verified: true,
    unique_calls: calls.length, counts: stats.statuses, linked_configuration_calls: configured.length,
    linked_configuration_repos: new Set(configured.map(r => r.repo)).size,
    linked_configuration_pct: calls.length ? 100 * configured.length / calls.length : 0,
    nonempty_collection_repos: new Set(positives.map(r => r.repo)).size,
    nonempty_collection_repo_pct: stats.denominator_repos ? 100 * new Set(positives.map(r => r.repo)).size / stats.denominator_repos : 0,
    current_source_hashes_rechecked: rechecked, source_failures: failures, frame_verified: frameVerified,
    subset: selection?.subset ?? false, baseline_checked: baseline !== null,
    interpretation: 'Counts are static identified source associations. Unknown/no-identified configuration is not absence; no human precision or recall validation.' };
  if (baseline) Object.assign(result, { baseline_manifest_sha256: hash(baselineFile),
    original_source_hash_matches: originalMatches, additional_dependency_sources: additional });
  return result;
}

export function main(argv = process.argv.slice(2)) {
  try {
    const positional = [], options = {};
    const flags = { '--repo-root': 'repoRoot', '--repos-dir': 'reposDir', '--baseline-manifest': 'baselineManifest' };
    for (let i = 0; i < argv.length; i++) {
      const token = argv[i];
      if (token.startsWith('--')) {
        check(Object.hasOwn(flags, token), `Unknown flag: ${token}`);
        check(i + 1 < argv.length && !argv[i + 1].startsWith('--'), `Missing value for ${token}`);
        check(!Object.hasOwn(options, flags[token]), `Duplicate flag: ${token}`);
        options[flags[token]] = argv[++i];
      } else { check(!token.startsWith('-'), `Unknown flag: ${token}`); positional.push(token); }
    }
    check(positional.length === 2, 'Supply INPUT_DIR NEW_OUTPUT_DIR and optional --repo-root, --repos-dir, --baseline-manifest');
    const [input, output] = positional;
    check(!exists(output), `Output exists: ${output}; select a fresh directory`);
    const result = verifyAudit(input, options);
    fs.mkdirSync(output, { recursive: true });
    fs.writeFileSync(path.join(output, 'validation.json'), JSON.stringify(result, null, 2) + '\n');
    console.log(JSON.stringify(result, null, 2));
    return 0;
  } catch (error) {
    console.error(`Audit verification failed: ${error.message}`);
    return 1;
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) process.exitCode = main();
