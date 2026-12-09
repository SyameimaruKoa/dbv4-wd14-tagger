"""Exercise the Bash provider selection with failing runtime executables."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


@unittest.skipUnless(os.name != 'nt' and shutil.which('bash'), 'POSIX Bash is required')
class LauncherFallbackTests(unittest.TestCase):
    def select(self, vendor, succeeds, run_exit=0):
        source = (Path(__file__).resolve().parents[1] / 'run_tagger.sh').read_text()
        functions = '\n'.join(re.search(
            rf'(?ms)^{name}\(\) \{{.*?^\}}', source
        ).group() for name in ('auto_backend_mode', 'auto_venv_name', 'select_auto_provider'))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executable = '''#!/usr/bin/env bash
if [[ "$1" == -c ]]; then exit 0; fi
while [[ $# -gt 0 ]]; do
    case "$1" in
        --provider) provider="$2"; shift 2 ;;
        --auto-provider-ready-file) ready_file="$2"; shift 2 ;;
        *) shift ;;
    esac
done
printf '%s\\n' "$provider" >> "$TRACE"
if [[ "$provider" == "$SUCCEEDS" ]]; then
    : > "$ready_file"
    exit "$RUN_EXIT"
fi
exit 1
'''
            for venv in ('venv_gpu', 'venv_intel', 'venv_migraphx', 'venv_rocm',
                         'venv_ncnn', 'venv_webgpu', 'venv_std'):
                python = root / venv / 'bin/python'
                python.parent.mkdir(parents=True)
                python.write_text(executable)
                python.chmod(0o755)
            script = functions + '''
setup_env() { return 0; }
prepare_backend_environment() { return 0; }
SCRIPT_DIR="$WORK"
PYTHON_SCRIPT=embed_tags_universal.py
PY_ARGS=(--model-profile ultra)
IS_CLIENT=0
select_auto_provider "$VENDOR"
exit $?
'''
            result = subprocess.run(['bash', '-c', script], text=True, capture_output=True,
                                    env={**os.environ, 'WORK': directory, 'VENDOR': vendor,
                                         'TRACE': str(root / 'trace'), 'SUCCEEDS': succeeds, 'RUN_EXIT': str(run_exit)})
            self.assertEqual(result.returncode, run_exit, result.stdout + result.stderr)
            return (root / 'trace').read_text().splitlines()

    def test_failing_gpu_initializations_follow_vendor_priorities(self):
        for vendor, expected in (
            ('nvidia', ['tensorrt', 'cuda', 'webgpu', 'ncnn', 'cpu']),
            ('intel', ['intel', 'webgpu', 'ncnn', 'cpu']),
            ('amd', ['migraphx', 'rocm', 'webgpu', 'ncnn', 'cpu']),
            ('amd_unsupported', ['webgpu', 'ncnn', 'cpu']),
            ('ps4', ['webgpu', 'ncnn', 'cpu']),
            ('switch', ['webgpu', 'ncnn', 'cpu']),
        ):
            with self.subTest(vendor=vendor):
                self.assertEqual(self.select(vendor, 'cpu'), expected)

    def test_healthy_dedicated_runtime_remains_first_choice(self):
        for vendor, provider in (('nvidia', 'tensorrt'), ('intel', 'intel'), ('amd', 'migraphx')):
            with self.subTest(vendor=vendor):
                self.assertEqual(self.select(vendor, provider), [provider])

    def test_webgpu_initialization_failure_reaches_ncnn_before_cpu(self):
        self.assertEqual(self.select('amd_unsupported', 'ncnn'), ['webgpu', 'ncnn'])

    def test_runtime_error_after_successful_probe_does_not_select_another_provider(self):
        self.assertEqual(self.select('amd_unsupported', 'webgpu', run_exit=23), ['webgpu'])


if __name__ == '__main__':
    unittest.main()
