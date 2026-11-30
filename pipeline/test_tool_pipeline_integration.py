"""Synthetic contract tests authored without inspecting the implementation."""
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from pipeline import paths
from pipeline import run as runner
from pipeline import tool_availability_audit as audit


HEADERS = ['call_id', 'repo', 'rel_path', 'code_kind', 'framework', 'pattern', 'call_line']


def canonical(marker=None, repo='owner/alpha', rel_path='app.py', line=1):
    filename = repo.replace('/', '_') + '/' + rel_path
    return dict(call_id=f'{filename}::{line}::0', repo=repo, file=filename,
                framework='langchain', pattern='.invoke', call_line=line, call_col=0,
                call_source='model.invoke("hello")', retained_extra='preserved')


def frame_row(row, kind='production'):
    return dict(call_id=row['call_id'], repo=row['repo'],
                rel_path=row['file'].split('/', 1)[1], code_kind=kind,
                framework=row['framework'], pattern=row['pattern'], call_line=str(row['call_line']))


class Fixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        # Windows tempfile may use an 8.3 alias; compare the canonical identity
        # consistently with manifest paths while keeping exact hash-map lookups.
        self.root = Path(self.temp.name).resolve()
        self.frame = self.root / 'frame.csv'
        self.repos = self.root / 'repos'
        self.repos.mkdir()
        self.output = self.root / 'output'
        self.input = self.root / 'canonical.txt'
        self.input.write_text('canonical input', encoding='utf-8')

    def write_frame(self, rows, headers=HEADERS, bom=False):
        with self.frame.open('w', encoding='utf-8-sig' if bom else 'utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=headers)
            writer.writeheader()
            writer.writerows(rows)

    def run_audit(self, rows, **kwargs):
        with patch.object(audit, 'load_canonical_calls', return_value=(rows, [self.input])):
            return audit.run_audit(self.output, frame_csv=self.frame, repos_dir=self.repos, **kwargs)

    def read(self, name):
        return json.loads((self.output / name).read_text(encoding='utf-8'))


class FrameTests(Fixture):
    def test_bom_optional_column_extra_fields_and_frame_kind_are_preserved(self):
        row = canonical(rel_path='tests/test_app.py')
        self.write_frame([frame_row(row, 'production')], bom=True)
        before = self.frame.read_bytes()
        result = audit.load_call_frame(self.frame, [row])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['code_kind'], 'production')
        self.assertEqual(result[0]['retained_extra'], 'preserved')
        self.assertEqual(result[0]['rel_path'], 'tests/test_app.py')
        self.assertEqual(result[0]['call_line'], 1)
        self.assertEqual(result[0]['call_col'], 0)
        self.assertEqual(self.frame.read_bytes(), before)

    def test_all_three_frame_kinds_are_retained(self):
        for kind in ('production', 'test', 'test_support'):
            with self.subTest(kind=kind):
                row = canonical()
                self.write_frame([frame_row(row, kind)])
                self.assertEqual(audit.load_call_frame(self.frame, [row])[0]['code_kind'], kind)

    def test_explicit_matching_column_is_normalized(self):
        row = canonical()
        framed = dict(frame_row(row), call_col='0')
        self.write_frame([framed], HEADERS + ['call_col'])
        self.assertEqual(audit.load_call_frame(self.frame, [row])[0]['call_col'], 0)

    def test_conflicting_identity_fields_are_rejected(self):
        for field, value in [('repo', 'other/repo'), ('framework', 'other'),
                             ('pattern', '.run'), ('call_line', '2'),
                             ('call_col', '1'), ('rel_path', 'other.py')]:
            with self.subTest(field=field):
                row = canonical()
                framed = dict(frame_row(row), call_col='0')
                framed[field] = value
                self.write_frame([framed], HEADERS + ['call_col'])
                with self.assertRaisesRegex(ValueError, field + '|frame'):
                    audit.load_call_frame(self.frame, [row])

    def test_missing_and_additional_call_ids_are_rejected(self):
        for framed in ([], [frame_row(canonical(line=99))]):
            with self.subTest(rows=framed):
                self.write_frame(framed)
                with self.assertRaisesRegex(ValueError, 'frame'):
                    audit.load_call_frame(self.frame, [canonical()])

    def test_duplicate_frame_ids_are_rejected(self):
        self.write_frame([frame_row(canonical())] * 2)
        with self.assertRaisesRegex(ValueError, 'call_id|frame'):
            audit.load_call_frame(self.frame, [canonical()])

    def test_duplicate_canonical_ids_are_rejected(self):
        self.write_frame([frame_row(canonical())])
        with self.assertRaisesRegex(ValueError, 'call_id|frame'):
            audit.load_call_frame(self.frame, [canonical(), canonical()])

    def test_unknown_kind_is_rejected(self):
        self.write_frame([dict(frame_row(canonical()), code_kind='unknown')])
        with self.assertRaisesRegex(ValueError, 'code_kind'):
            audit.load_call_frame(self.frame, [canonical()])

    def test_missing_headers_are_rejected(self):
        for field in HEADERS:
            with self.subTest(field=field):
                self.write_frame([], [name for name in HEADERS if name != field])
                with self.assertRaisesRegex(ValueError, field):
                    audit.load_call_frame(self.frame, [])

    def test_invalid_coordinates_are_rejected(self):
        for field, value in [('call_line', '0'), ('call_line', '-1'),
                             ('call_line', '1.5'), ('call_col', '-1'), ('call_col', 'bad')]:
            with self.subTest(field=field, value=value):
                framed = dict(frame_row(canonical()), call_col='0')
                framed[field] = value
                self.write_frame([framed], HEADERS + ['call_col'])
                with self.assertRaisesRegex(ValueError, field):
                    audit.load_call_frame(self.frame, [canonical()])

    def test_unsafe_relative_paths_are_rejected(self):
        for value in ('../outside.py', '/outside.py', 'C:/outside.py', 'dir/../../outside.py'):
            with self.subTest(value=value):
                self.write_frame([dict(frame_row(canonical()), rel_path=value)])
                with self.assertRaisesRegex(ValueError, 'rel_path|file'):
                    audit.load_call_frame(self.frame, [canonical()])

    def test_unsafe_repositories_are_rejected(self):
        for value in ('../outside', '/outside', 'owner/../outside'):
            with self.subTest(value=value):
                row = canonical(repo=value)
                self.write_frame([frame_row(row)])
                with self.assertRaisesRegex(ValueError, 'repo'):
                    audit.load_call_frame(self.frame, [row])


class AuditTests(Fixture):
    def test_existing_output_is_refused_before_input_reads(self):
        self.output.mkdir()
        with patch.object(audit, 'load_canonical_calls', side_effect=AssertionError('must not read')):
            with self.assertRaisesRegex(FileExistsError, 'exists'):
                audit.run_audit(self.output, frame_csv=self.frame, repos_dir=self.repos)

    def test_existing_output_file_is_also_refused(self):
        self.output.write_text('keep', encoding='utf-8')
        with self.assertRaisesRegex(FileExistsError, 'exists'):
            audit.run_audit(self.output)
        self.assertEqual(self.output.read_text(), 'keep')

    def test_nonpositive_limits_are_rejected(self):
        self.write_frame([])
        for limit in (0, -1):
            with self.subTest(limit=limit):
                with self.assertRaisesRegex(ValueError, 'limit'):
                    self.run_audit([], limit_repos=limit)
                self.assertFalse(self.output.exists())

    def test_missing_repos_directory_fails_before_output(self):
        self.write_frame([])
        with patch.object(audit, 'load_canonical_calls', return_value=([], [self.input])):
            with self.assertRaisesRegex(FileNotFoundError, 'repos'):
                audit.run_audit(self.output, frame_csv=self.frame, repos_dir=self.root / 'absent')
        self.assertFalse(self.output.exists())

    def test_empty_frame_writes_zero_counts_and_manifest(self):
        self.write_frame([])
        self.run_audit([])
        summary = self.read('summary.json')
        selection = dict(subset=False, limit_repos=None, selected_repos=[], full_call_count=0, full_repo_count=0)
        self.assertEqual(summary['selection'], selection)
        self.assertEqual(summary['by_code_kind'], {})
        self.assertEqual(summary['all_calls']['denominator_calls'], 0)
        self.assertEqual(summary['all_calls']['identified_nonempty_pct'], 0)
        self.assertEqual(self.read('calls.json'), [])
        self.assertEqual(self.read('sources.json'), [])
        self.assertEqual(self.read('tools.json'), [])
        manifest = self.read('manifest.json')
        self.assertEqual(manifest['schema_version'], 2)
        self.assertEqual(manifest['selection'], selection)
        self.assertEqual(Path(manifest['frame_csv']), self.frame)
        self.assertEqual(Path(manifest['repos_dir']), self.repos)
        self.assertEqual(manifest['inputs_sha256'][manifest['frame_csv']], hashlib.sha256(self.frame.read_bytes()).hexdigest())
        self.assertEqual(set(manifest['outputs_sha256']), {'calls.json', 'summary.json', 'tools.json', 'sources.json'})
        for name, expected in manifest['outputs_sha256'].items():
            self.assertEqual(hashlib.sha256((self.output / name).read_bytes()).hexdigest(), expected)

    def test_missing_sources_are_unresolved_and_subset_keeps_all_repo_calls(self):
        rows = [canonical('z', 'owner/zeta'), canonical('a1'), canonical('a2', line=2)]
        self.write_frame([frame_row(row, 'test_support') for row in rows])
        self.run_audit(rows, limit_repos=1)
        calls = self.read('calls.json')
        self.assertEqual({row['call_id'] for row in calls}, {'owner_alpha/app.py::1::0', 'owner_alpha/app.py::2::0'})
        self.assertEqual({row['status'] for row in calls}, {'source_unresolved'})
        self.assertEqual({row['code_kind'] for row in calls}, {'test_support'})
        self.assertTrue(all(row['configurations'] == [] for row in calls))
        self.assertEqual(self.read('summary.json')['selection'], dict(
            subset=True, limit_repos=1, selected_repos=['owner/alpha'], full_call_count=3, full_repo_count=2))

    def test_unparseable_sources_are_unresolved(self):
        row = canonical()
        source = self.repos / 'owner_alpha' / 'app.py'
        source.parent.mkdir()
        source.write_text('def invalid(:\n', encoding='utf-8')
        self.write_frame([frame_row(row)])
        self.run_audit([row])
        self.assertEqual(self.read('calls.json')[0]['status'], 'source_unresolved')

    def test_limit_larger_than_population_is_not_subset(self):
        self.write_frame([frame_row(canonical())])
        self.run_audit([canonical()], limit_repos=5)
        self.assertEqual(self.read('summary.json')['selection']['subset'], False)

    def test_invalid_unselected_repo_still_rejects_complete_frame(self):
        rows = [canonical(), canonical('z', 'owner/zeta')]
        framed = [frame_row(rows[0]), dict(frame_row(rows[1]), code_kind='bad')]
        self.write_frame(framed)
        with self.assertRaisesRegex(ValueError, 'code_kind'):
            self.run_audit(rows, limit_repos=1)
        self.assertFalse(self.output.exists())

    def test_defaults_are_resolved_from_paths_at_call_time(self):
        self.write_frame([])
        with patch.object(paths, 'TOOL_CALL_FRAME_CSV', self.frame), patch.object(paths, 'REPOS_DIR', self.repos):
            with patch.object(audit, 'load_canonical_calls', return_value=([], [self.input])):
                audit.run_audit(self.output)
        self.assertEqual(Path(self.read('manifest.json')['frame_csv']), self.frame)

    def test_explicit_old_frame_overrides_default(self):
        self.write_frame([])
        with patch.object(paths, 'TOOL_CALL_FRAME_CSV', self.root / 'missing-default.csv'):
            self.run_audit([])
        self.assertEqual(Path(self.read('manifest.json')['frame_csv']), self.frame)

    def test_inputs_changed_during_analysis_fail_before_output(self):
        row = canonical()
        source = self.repos / 'owner_alpha' / 'app.py'
        source.parent.mkdir()
        source.write_text('model.invoke("hello")\n', encoding='utf-8')
        self.write_frame([frame_row(row)])
        original = audit.Analyzer.analyze_call

        def mutate_input(analyzer, source_record, ast_call):
            self.input.write_text('changed during analysis', encoding='utf-8')
            return original(analyzer, source_record, ast_call)

        with patch.object(audit.Analyzer, 'analyze_call', new=mutate_input):
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.run_audit([row])
        self.assertFalse(self.output.exists())

    def test_audit_cli_forwards_explicit_arguments(self):
        with patch.object(audit, 'run_audit', return_value={}) as invoked:
            self.assertEqual(audit.main(['--output', str(self.output), '--frame-csv', str(self.frame),
                                         '--repos-dir', str(self.repos), '--limit-repos', '2']), 0)
        invoked.assert_called_once_with(self.output, frame_csv=self.frame, repos_dir=self.repos, limit_repos=2)

    def test_audit_cli_requires_output(self):
        with self.assertRaises(SystemExit) as raised:
            audit.main([])
        self.assertEqual(raised.exception.code, 2)

    def test_audit_cli_reports_fatal_input_error(self):
        with patch.object(audit, 'run_audit', side_effect=ValueError('frame identity conflict')):
            with patch('sys.stderr', new_callable=io.StringIO) as stderr:
                self.assertEqual(audit.main(['--output', str(self.output)]), 1)
        self.assertIn('frame identity conflict', stderr.getvalue())


class RunnerTests(unittest.TestCase):
    def invoke(self, argv):
        with patch.object(runner.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0)) as invoked:
            with patch('sys.stdout', new_callable=io.StringIO) as stdout:
                runner.main(argv)
        return invoked.call_args_list, stdout.getvalue()

    def test_default_runs_five_stages_without_tools(self):
        calls, _ = self.invoke([])
        self.assertEqual(len(calls), 5)
        self.assertTrue(all('pipeline.tool_availability_audit' not in call.args[0] for call in calls))

    def test_existing_from_stage_excludes_tools(self):
        calls, _ = self.invoke(['--from', 'eval_frequency'])
        self.assertEqual(len(calls), 1)
        self.assertNotIn('pipeline.tool_availability_audit', calls[0].args[0])

    def test_tools_from_runs_only_tools_and_forwards_arguments(self):
        calls, _ = self.invoke(['--from', 'tools', '--tool-output', 'out', '--tool-frame-csv', 'old.csv',
                                '--tool-repos-dir', 'sources', '--smoke'])
        self.assertEqual(len(calls), 1)
        command = calls[0].args[0]
        self.assertEqual(command[1:3], ['-m', 'pipeline.tool_availability_audit'])
        for flag, value in [('--output', 'out'), ('--frame-csv', 'old.csv'), ('--repos-dir', 'sources'), ('--limit-repos', '2')]:
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertEqual(Path(calls[0].kwargs['cwd']), Path(__file__).resolve().parents[1])

    def test_tools_requires_output_even_dry_run_before_subprocess(self):
        for argv in (['--stages', 'analysis', 'tools'], ['--from', 'tools', '--dry-run']):
            with self.subTest(argv=argv), patch.object(runner.subprocess, 'run') as invoked:
                with self.assertRaises(SystemExit) as raised:
                    runner.main(argv)
                self.assertEqual(raised.exception.code, 2)
                invoked.assert_not_called()

    def test_list_labels_tools_opt_in_and_starts_nothing(self):
        calls, output = self.invoke(['--list'])
        self.assertEqual(calls, [])
        self.assertIn('tools', output)
        self.assertRegex(output.lower(), 'opt.in')

    def test_dry_run_starts_nothing(self):
        calls, output = self.invoke(['--from', 'tools', '--tool-output', 'out', '--dry-run'])
        self.assertEqual(calls, [])
        self.assertIn('pipeline.tool_availability_audit', output)

    def test_explicit_selection_orders_analysis_before_tools_and_preserves_clones(self):
        calls, _ = self.invoke(['--stages', 'tools', 'analysis', '--tool-output', 'out', '--tool-frame-csv', 'frame.csv'])
        self.assertEqual(len(calls), 2)
        self.assertIn('--keep-clones', calls[0].args[0])
        self.assertNotIn('--frame-csv', calls[0].args[0])
        self.assertIn('pipeline.tool_availability_audit', calls[1].args[0])

    def test_analysis_alone_does_not_gain_keep_clones(self):
        calls, _ = self.invoke(['--stages', 'analysis'])
        self.assertEqual(len(calls), 1)
        self.assertNotIn('--keep-clones', calls[0].args[0])

    def test_failure_stops_before_later_stages(self):
        with patch.object(runner.subprocess, 'run', return_value=subprocess.CompletedProcess([], 7)) as invoked:
            with patch('sys.stdout', new_callable=io.StringIO):
                with self.assertRaisesRegex(SystemExit, 'Stage .*failed'):
                    runner.main(['--stages', 'analysis', 'tools', '--tool-output', 'out'])
        self.assertEqual(invoked.call_count, 1)


if __name__ == '__main__':
    unittest.main()
