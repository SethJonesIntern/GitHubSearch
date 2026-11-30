// Independent JSON/count/hash verification; never runs application code.
// node pipeline/verify_tool_availability_audit.mjs INPUT_DIR NEW_OUTPUT_DIR
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
const [input, output] = process.argv.slice(2);
if (!input || !output || fs.existsSync(output)) throw new Error('Supply input and a fresh output directory');
const root = process.cwd();
const read = name => JSON.parse(fs.readFileSync(path.join(input, name), 'utf8'));
const hash = file => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const requireCheck = (test, message) => { if (!test) throw new Error(message); };
const manifest = read('manifest.json');
for (const [name, expected] of Object.entries(manifest.outputs_sha256)) {
  requireCheck(hash(path.join(input, name)) === expected, `Output hash mismatch: ${name}`);
}
for (const [name, expected] of Object.entries(manifest.inputs_sha256)) {
  requireCheck(hash(path.join(root, name)) === expected, `Input hash mismatch: ${name}`);
}
const calls = read('calls.json'), summary = read('summary.json'), sources = read('sources.json');
requireCheck(new Set(calls.map(r => r.call_id)).size === calls.length, 'Duplicate call IDs');
requireCheck(calls.length === summary.all_calls.denominator_calls, 'Denominator mismatch');
const counts = {};
for (const r of calls) counts[r.status] = (counts[r.status] ?? 0) + 1;
for (const [key, count] of Object.entries(counts)) {
  requireCheck(summary.all_calls.statuses[key] === count, `Status count mismatch: ${key}`);
}
for (const [kind, stats] of Object.entries(summary.by_code_kind)) {
  const group = calls.filter(r => r.code_kind === kind);
  requireCheck(group.length === stats.denominator_calls, `Kind denominator mismatch: ${kind}`);
  requireCheck(group.filter(r => r.status === 'identified_nonempty_collection').length === stats.identified_nonempty_calls,
    `Positive count mismatch: ${kind}`);
}
const baselinePath = path.join(root, 'pipeline/artifacts/response_guardrail_slices/2026-11-04-v1/manifest.json');
const baseline = JSON.parse(fs.readFileSync(baselinePath, 'utf8'));
const normalize = p => p.replaceAll('\\', '/').toLowerCase();
const frozenHashes = new Map(Object.entries(baseline.inspected_sources).map(([p, h]) => [normalize(p), h]));
let originalMatches = 0, additional = 0;
for (const source of sources) {
  if (source.status !== 'parsed') continue;
  const full = path.join(root, 'pipeline/repos', source.repo.replaceAll('/', '_'), source.rel_path);
  requireCheck(hash(full) === source.sha256, `Source changed during analysis: ${full}`);
  const frozen = frozenHashes.get(normalize(full));
  if (frozen) {
    requireCheck(frozen === source.sha256, `Original snapshot source differs: ${full}`);
    originalMatches++;
  } else additional++;
}
const positives = calls.filter(r => r.status === 'identified_nonempty_collection');
const configured = calls.filter(r => r.configurations.length);
const result = {
  audit_directory: input,
  audit_manifest_sha256: hash(path.join(input, 'manifest.json')),
  baseline_manifest_sha256: hash(baselinePath),
  verified: true, unique_calls: calls.length, counts,
  linked_configuration_calls: configured.length,
  linked_configuration_repos: new Set(configured.map(r => r.repo)).size,
  linked_configuration_pct: configured.length / calls.length * 100,
  nonempty_collection_repos: new Set(positives.map(r => r.repo)).size,
  nonempty_collection_repo_pct: new Set(positives.map(r => r.repo)).size / summary.all_calls.denominator_repos * 100,
  original_source_hash_matches: originalMatches,
  additional_dependency_sources: additional,
  current_source_hashes_rechecked: sources.filter(r => r.status === 'parsed').length,
  source_failures: sources.filter(r => r.status !== 'parsed').length,
  interpretation: 'Counts are static identified source associations. Unknown/no-identified configuration is not absence; no human precision or recall validation.'
};
fs.mkdirSync(output, { recursive: true });
fs.writeFileSync(path.join(output, 'validation.json'), JSON.stringify(result, null, 2) + '\n');
console.log(JSON.stringify(result, null, 2));
