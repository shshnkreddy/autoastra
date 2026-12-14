"""Export one implementation from a completed agent session for manual review."""

import difflib
import hashlib
import stat

from ..task import BuildTask
from .runner import _finish, _run_agent


def _export(task, sandbox):
    # The development container has stopped. Only read the declared file.
    path = sandbox.workspace / task.filename
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError('Builder output must be a regular file, not a link')
    if info.st_size > 1024 * 1024:
        raise ValueError('Builder output must be at most 1 MiB')
    source = path.read_bytes()
    text = source.decode('utf-8')
    if not text.strip() or text == task.starter:
        raise ValueError('Builder returned an empty or unchanged file')
    if path.suffix == '.py':
        compile(text, task.filename, 'exec', dont_inherit=True)

    # Export into a host-owned directory. The agent may have left other files
    # or untrusted links in its workspace.
    output = sandbox.directory / 'output'
    output.mkdir()
    target = output / task.filename
    target.write_bytes(source)
    changes = difflib.unified_diff(
        task.starter.splitlines(keepends=True), text.splitlines(keepends=True),
        fromfile=f'a/{task.filename}', tofile=f'b/{task.filename}')
    diff = sandbox.directory / 'changes.diff'
    with diff.open('x', encoding='utf-8') as stream:
        for line in changes:
            stream.write(line)
            if not line.endswith('\n'):
                stream.write('\n\\ No newline at end of file\n')
    return {'solution': str(target), 'diff': str(diff),
            'source_sha256': hashlib.sha256(source).hexdigest()}


def build(task: BuildTask, destination, *, config=None, sandbox_config=None,
          run_config=None, cancel_event=None):
    """Implement one proposal in Docker without a fitness function or evaluation.

    Return the run record. Only a completed session with a valid changed file
    gets a solution path. Time and token stops leave the workspace for inspection.
    """
    if not isinstance(task, BuildTask):
        raise TypeError('build() requires a BuildTask')
    sandbox, config, _, reason, error, thread_id = _run_agent(
        task, destination, config, sandbox_config, run_config, cancel_event)
    result = {
        'mode': 'build', 'task': task.name, 'filename': task.filename,
        'provider': config.provider, 'model': config.model, 'thread_id': thread_id,
        'image_id': sandbox.image_id, 'sandbox': str(sandbox.directory),
        'solution': None, 'diff': None, 'lifetime': sandbox.runtime.lifetime(),
    }
    if reason == 'completed':
        try:
            result.update(_export(task, sandbox))
        except (OSError, ValueError, SyntaxError, RecursionError, OverflowError) as exc:
            reason, error = 'failed', str(exc)
    status = reason if reason in ('completed', 'failed') else 'stopped'
    result.update(status=status, stop_reason=reason, error=error)
    return _finish(sandbox, result, 'build_finished')
