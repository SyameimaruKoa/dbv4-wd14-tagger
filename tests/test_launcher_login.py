"""Login environment discovery without credentials, package downloads or GPUs."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
POWERSHELL = shutil.which('powershell') or shutil.which('pwsh')


def login_block():
    source = (ROOT / 'run_tagger.ps1').read_text(encoding='utf-8-sig')
    start = source.index('if ($Login -or')
    end = source.index('\n}\n', start) + 3
    return source[start:end]


@unittest.skipUnless(POWERSHELL, 'PowerShell required')
class LoginDiscoveryTests(unittest.TestCase):
    def run_login(self, environments, login_status=0):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            trace = root / 'trace'
            for name, state in environments:
                python = root / name / 'bin/python'
                python.parent.mkdir(parents=True)
                python.write_text('#!/bin/bash\n'
                    'echo "' + name + ' $*" >> "$TRACE"\n'
                    + ('exit 9\n' if state == 'broken' else
                    'if [[ "$1" == -c ]]; then exit 0; fi\n'
                    + ('if [[ "$*" == *"pip install"* ]]; then touch "$TRACE.ready"; fi\n'
                    'if [[ "$*" == *"--help"* && ! -f "$TRACE.ready" ]]; then exit 3; fi\n'
                    if state == 'missing' else '')
                    + 'if [[ "$*" == *"auth login"* ]]; then exit "$LOGIN_STATUS"; fi\nexit 0\n'))
                python.chmod(0o755)
            script = f'''$Login = $true
$ScriptDir = $env:WORK
$IsWindowsOS = $false
{login_block()}
'''
            probe = root / 'probe.ps1'
            probe.write_text(script, encoding='utf-8-sig')
            result = subprocess.run([POWERSHELL, '-NoProfile', '-File', str(probe)],
                text=True, capture_output=True, env={**os.environ, 'WORK': work,
                'TRACE': str(trace), 'LOGIN_STATUS': str(login_status)})
            trace_text = trace.read_text() if trace.exists() else ''
            return result, trace_text

    def test_skips_broken_and_missing_cli_before_healthy_rocm(self):
        result, trace = self.run_login([('venv_amd', 'broken'),
            ('venv_ncnn', 'missing'), ('venv_rocm', 'ready')])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('venv_rocm -m huggingface_hub.cli.hf auth login', trace)
        self.assertNotIn('pip install', trace)

    def test_discovers_custom_and_dot_venv_without_hf_script(self):
        for name in ['venv_custom', '.venv', 'venv_migraphx', 'venv_directml']:
            with self.subTest(name=name):
                result, trace = self.run_login([(name, 'ready')])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(name + ' -m huggingface_hub.cli.hf auth login', trace)

    def test_missing_cli_repairs_only_login_dependency(self):
        result, trace = self.run_login([('venv_ncnn', 'missing')])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('-m pip install --upgrade huggingface_hub', trace)
        self.assertNotIn('onnxruntime', trace)
        self.assertIn('-m huggingface_hub.cli.hf auth login', trace)

    def test_login_failure_is_returned(self):
        result, trace = self.run_login([('venv_intel', 'ready')], 7)
        self.assertEqual(result.returncode, 7)
        self.assertNotIn('ログインが完了しました', result.stdout)

    def test_skips_broken_environment_and_preserves_login_exit(self):
        for status in [0, 7]:
            result, trace = self.run_login([('venv_broken', 'broken'),
                ('venv_rocm', 'ready')], status)
            self.assertEqual(result.returncode, status, result.stdout + result.stderr)
            self.assertIn('venv_rocm -m huggingface_hub.cli.hf auth login', trace)


if __name__ == '__main__':
    unittest.main()
