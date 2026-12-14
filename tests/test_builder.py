"""Builder tests with a deterministic protocol peer and an optional Docker run."""

from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from autoastra import BuildTask
from autoastra.autoresearch import RunnerConfig, build, run
from autoastra.cli import main
from autoastra.preview.preview import create_preview
from autoastra.sandbox.runtime import Runtime
from autoastra.sandbox.sandbox import Sandbox
from tasks.affine import task as scored_task


task = BuildTask(prompt='Reduce warmup.', specification='Use 128 steps.', starter='warmup = 256\n',
                 image='python:3.12-slim', filename='train.py', context_files={'notes.md': 'Example'})


class BuilderTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.out = self.root / 'build'
        self.home = self.root / 'home'
        self.home.mkdir()
        self.stub = Path(__file__).parent.resolve() / 'fixtures/codex_stub.py'
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for directory, _, _ in os.walk(self.root):
            Path(directory).chmod(0o700)
        shutil.rmtree(self.root)

    def test_preview_has_only_builder_tools_and_read_only_context(self):
        for provider in ('codex', 'openrouter', 'anthropic', 'opencode'):
            root = create_preview(task, self.root / provider, run_config={'provider': provider}) / 'task'
            instructions = 'CLAUDE.md' if provider == 'anthropic' else 'AGENTS.md'
            self.assertIn('train.py', (root / instructions).read_text())
            self.assertEqual([p.name for p in (root / 'bin').iterdir()], ['lifetime'])
            self.assertFalse((root / 'context/fitness_api.md').exists())
            for name, body in [('prompt.md', task.prompt), ('task_spec.md', task.specification),
                               ('starter.txt', task.starter), ('notes.md', 'Example')]:
                path = root / 'context' / name
                self.assertEqual(path.read_text(), body)
                self.assertFalse(path.stat().st_mode & 0o222)
            self.assertEqual((root / 'workspace/train.py').read_text(), task.starter)
            config = json.loads((root / 'context/run_config.json').read_text())
            self.assertEqual(config['max_evaluations'], 0)
            self.assertEqual(config['time_seconds'], 600)

    def test_invalid_inputs(self):
        for name in ('', '.', '..', '../out', '/tmp/foo', 'nested/code.py', 'x\\y', 'x\ny'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                replace(task, filename=name)
        with self.assertRaises(ValueError):
            create_preview(replace(task, context_files={'prompt.md': 'overwrite'}), self.out)
        for limits in ({'max_evaluations': 1}, {'max_evaluations': None}, {'selection': 'model'}):
            with self.assertRaises(ValueError):
                build(task, self.out, run_config=limits)
        with self.assertRaises(TypeError):
            run(task, self.out)
        with self.assertRaises(TypeError):
            build(scored_task, self.out)

    def local_peer(self, mode='build'):
        """Exercise the real provider stream, runtime, ledger and shutdown without Docker."""
        (self.home / 'mode').write_text(mode)

        def create(t, dest, *, config, run_config, **kwargs):
            directory = create_preview(t, dest, run_config=run_config)
            runtime = Runtime(t, directory, 'test-image', '/usr/bin', config, run_config)
            self.sandbox = Sandbox(directory, 'stub', 'test-image', config, runtime)
            return self.sandbox

        # Only the test peer runs outside Docker. It never evaluates a candidate.
        popen = subprocess.Popen

        def peer(command, **kwargs):
            self.assertEqual(command[:2], ['docker', 'exec'])
            self.child = popen([sys.executable, str(self.stub)], cwd=self.sandbox.workspace,
                               env={**os.environ, 'CODEX_HOME': str(self.home)}, **kwargs)
            return self.child

        def remove_container(*args):
            if args[0] == 'rm':
                self.child.terminate()

        self.enterContext(patch('autoastra.autoresearch.runner._agent_paths', return_value=(None, self.home)))
        self.enterContext(patch('autoastra.autoresearch.runner.create_sandbox', side_effect=create))
        self.enterContext(patch('autoastra.autoresearch.runner.subprocess.Popen', side_effect=peer))
        self.enterContext(patch('autoastra.sandbox.sandbox._docker', side_effect=remove_container))
        self.enterContext(patch('autoastra.sandbox.runtime.Server'))

    def test_build_exports_only_declared_file_after_shutdown(self):
        self.local_peer()
        result = build(task, self.out, config=RunnerConfig(conclusion_seconds=1))
        self.assertEqual(result['status'], 'completed', result)
        self.assertTrue(self.sandbox.closed)
        self.assertEqual(result['lifetime']['tokens_used'], 40)
        self.assertEqual(result['lifetime']['evaluations_used'], 0)
        self.assertEqual(Path(result['solution']).read_text(), 'warmup = 128\n')
        self.assertEqual(list((self.out / 'output').iterdir()), [Path(result['solution'])])
        self.assertIn('-warmup = 256\n+warmup = 128\n', Path(result['diff']).read_text())
        self.assertEqual(json.loads((self.out / 'result.json').read_text()), result)
        self.assertIn('Review changes', (self.out / 'task/ledger/ledger.md').read_text())
        self.assertFalse((self.out / 'evaluations').exists())
        with redirect_stdout(io.StringIO()) as output:
            main(['result', str(self.out)])
        self.assertIn(result['solution'], output.getvalue())

    def test_runtime_rejects_direct_evaluation_and_ledger_requests(self):
        self.local_peer()
        def verify(process, sandbox, *args):
            rt = sandbox.runtime
            self.assertEqual(rt.dispatch({'command': 'lifetime'})['evaluations_remaining'], 0)
            for cmd in ('fitness-eval', 'experiment-ledger'):
                with self.assertRaisesRegex(ValueError, 'Only lifetime'):
                    rt.dispatch({'command': cmd})
            with self.assertRaisesRegex(ValueError, 'no evaluator'):
                rt.evaluate({})
            return 'completed', None, 'fixture'

        with patch('autoastra.autoresearch.runner._session', side_effect=verify):
            result = build(task, self.out)
        self.assertIn('unchanged', result['error'])
        self.assertIsNone(result['solution'])

    def test_cli_build_and_preview(self):
        self.local_peer()
        ref = f'{__name__}:task'
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(['build', ref, '--output', str(self.out), '--time-seconds', '60']), 0)
            main(['preview', ref, '--output', str(self.root / 'preview')])
        self.assertTrue((self.root / 'preview/task/context/prompt.md').exists())
        result = json.loads((self.out / 'result.json').read_text())
        self.assertEqual(result['lifetime']['time_seconds'], 60)

    def test_error_and_budget_stops_never_export_partial_changes(self):
        self.local_peer()
        for reason in ('failed', 'time_budget', 'token_budget', 'interrupted'):
            def stop(process, sandbox, *args):
                (sandbox.workspace / task.filename).write_text('partial = True')
                return reason, None, 'fixture'

            with patch('autoastra.autoresearch.runner._session', side_effect=stop):
                result = build(task, self.root / reason)
            self.assertIsNone(result['solution'])
            self.assertFalse((self.root / reason / 'output').exists())
            self.assertEqual(result['stop_reason'], reason)

    def test_token_limit_stops_unfinished_build(self):
        self.local_peer('tokens')
        result = build(task, self.out, run_config={'max_tokens': 10})
        self.assertEqual(result['stop_reason'], 'token_budget')
        self.assertIsNone(result['solution'])

    def test_over_budget_completion_cannot_export(self):
        self.local_peer()
        result = build(task, self.out, run_config={'max_tokens': 10})
        self.assertEqual(result['stop_reason'], 'token_budget')
        self.assertFalse((self.out / 'output').exists())

    def test_time_limit_stops_idle_build(self):
        self.local_peer('idle')
        result = build(task, self.out, run_config={'time_seconds': 0.2})
        self.assertEqual(result['stop_reason'], 'time_budget')
        self.assertIsNone(result['solution'])

    def test_invalid_output(self):
        self.local_peer()
        for case in ('missing', 'link', 'invalid', 'empty', 'large'):
            def finish(process, sandbox, *args):
                target = sandbox.workspace / task.filename
                target.unlink()
                if case == 'link':
                    target.symlink_to(self.stub)
                elif case != 'missing':
                    target.write_text({'invalid': 'def broken(', 'empty': ' ', 'large': 'x' * 1048577}[case])
                return 'completed', None, 'fixture'

            with patch('autoastra.autoresearch.runner._session', side_effect=finish):
                result = build(task, self.root / case)
            self.assertEqual(result['status'], 'failed', case)
            self.assertIsNone(result['solution'])

    def test_research_still_requires_a_score(self):
        self.local_peer('no_score')
        result = run(scored_task, self.out)
        self.assertEqual(result['status'], 'failed')
        self.assertIn('without a successful fitness evaluation', result['error'])

    @unittest.skipUnless(shutil.which('docker'), 'Requires Docker')
    def test_docker_build(self):
        (self.home / 'mode').write_text('build')
        binary = self.root / 'codex'
        shutil.copyfile(self.stub, binary)
        binary.chmod(0o755)
        with patch('autoastra.autoresearch.runner._agent_paths', return_value=(binary, self.home)):
            result = build(task, self.out, run_config={'time_seconds': 30})
        self.assertEqual(result['status'], 'completed', result)
        self.assertEqual(Path(result['solution']).read_text(), 'warmup = 128\n')
        self.assertEqual(result['lifetime']['evaluations_used'], 0)
