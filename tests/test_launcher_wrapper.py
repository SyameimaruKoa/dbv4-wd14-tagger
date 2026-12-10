"""Verify run_tagger.sh forwards arguments to pwsh and propagates its exit code."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which('bash')


@unittest.skipUnless(BASH and os.name != 'nt', 'POSIX Bash required')
class WrapperTests(unittest.TestCase):
    def test_arguments_and_exit_code_are_forwarded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace = root / 'trace'
            fake = root / 'pwsh'
            fake.write_text('#!/bin/bash\n'
                'printf "%s\\n" "$@" > "$TRACE"\n'
                'exit "$STUB_EXIT"\n')
            fake.chmod(0o755)
            result = subprocess.run(
                [BASH, str(ROOT / 'run_tagger.sh'), '-Server', '-Path', '/path with space/日本語',
                 '-Provider', 'cpu', '-NcnnPrecision', 'fp32'],
                text=True, capture_output=True,
                env={**os.environ, 'PATH': f'{root}:{os.environ["PATH"]}',
                     'TRACE': str(trace), 'STUB_EXIT': '42'})
            self.assertEqual(result.returncode, 42, result.stderr)
            forwarded = trace.read_text().splitlines()
            self.assertEqual(forwarded, [
                '-NoProfile', '-File', str(ROOT / 'run_tagger.ps1'),
                '-Server', '-Path', '/path with space/日本語', '-Provider', 'cpu',
                '-NcnnPrecision', 'fp32'])

    def test_missing_pwsh_exits_with_error(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([BASH, str(ROOT / 'run_tagger.sh'), '-h'],
                                    text=True, capture_output=True,
                                    env={**os.environ, 'PATH': directory})
            self.assertEqual(result.returncode, 1)
            self.assertIn('pwsh', result.stderr)


if __name__ == '__main__':
    unittest.main()
