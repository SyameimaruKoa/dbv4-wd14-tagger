"""Drive the PowerShell auto-provider selection with failing runtime executables."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
POWERSHELL = shutil.which('powershell') or shutil.which('pwsh')


def extract_functions(source, names):
    return '\n'.join(re.search(
        rf'(?ms)^function\s+{name}\s*\{{.*?^\}}', source
    ).group() for name in names)


@unittest.skipUnless(POWERSHELL, 'PowerShell required')
class LauncherFallbackTests(unittest.TestCase):
    def select(self, vendor, succeeds, run_exit=0, fail_exit=1):
        source = (ROOT / 'run_tagger.ps1').read_text(encoding='utf-8-sig')
        functions = extract_functions(source, (
            'Get-BackendMode', 'Get-VenvName', 'Get-AutoCandidates', 'Invoke-AutoProvider'))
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
exit "$FAIL_EXIT"
'''
            for venv in ('venv_gpu', 'venv_intel', 'venv_migraphx', 'venv_rocm',
                         'venv_ncnn', 'venv_webgpu', 'venv_std'):
                python = root / venv / 'bin/python'
                python.parent.mkdir(parents=True)
                python.write_text(executable)
                python.chmod(0o755)
            script = f'''$ScriptDir = $env:WORK
$PythonScript = 'embed_tags_universal.py'
$TensorRtLibDir = $null
$IsWindowsOS = $false
$ApplicationArgs = @('--model-profile', 'ultra')
{functions}
function Prepare-Environment {{
    param ([bool]$UseGpu, [bool]$IsClient, [string]$SelectedProvider, [string]$BackendMode)
    $name = Get-VenvName -SelectedProvider $SelectedProvider -BackendMode $BackendMode -IsClient $IsClient -Windows $false
    $script:PreparedPython = Join-Path $ScriptDir "$name/bin/python"
    return
}}
function Prepare-BackendEnvironment {{
    param ([string]$BackendMode, [string]$VenvDir, [string]$TensorRtLibDirArg, [string]$DetectedVendor)
}}
$selection = @{{
    Vendor = $env:VENDOR
    Candidates = @(Get-AutoCandidates -Vendor $env:VENDOR -IsWindowsOS $false -RocmAvailable $true)
}}
Invoke-AutoProvider -Selection $selection -ApplicationArgs $ApplicationArgs
exit $script:AutoProviderExitCode
'''
            probe = root / 'probe.ps1'
            probe.write_text(script, encoding='utf-8-sig')
            result = subprocess.run([POWERSHELL, '-NoProfile', '-File', str(probe)],
                                    text=True, capture_output=True,
                                    env={**os.environ, 'WORK': directory, 'VENDOR': vendor,
                                         'TRACE': str(root / 'trace'), 'SUCCEEDS': succeeds,
                                         'RUN_EXIT': str(run_exit),
                                         'FAIL_EXIT': str(fail_exit)})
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

    def test_profile_access_failure_does_not_select_another_provider(self):
        self.assertEqual(
            self.select('intel', 'none', run_exit=77, fail_exit=77),
            ['intel'],
        )

    def test_windows_candidate_order(self):
        source = (ROOT / 'run_tagger.ps1').read_text(encoding='utf-8-sig')
        functions = extract_functions(source, ('Get-AutoCandidates',))
        script = functions + '''
foreach ($vendor in @('nvidia', 'amd', 'intel', 'unknown')) {
    Write-Output ("{0}={1}" -f $vendor,
        ((Get-AutoCandidates -Vendor $vendor -IsWindowsOS $true -RocmAvailable $false) -join ','))
}
'''
        with tempfile.TemporaryDirectory() as directory:
            probe = Path(directory) / 'candidates.ps1'
            probe.write_text(script, encoding='utf-8-sig')
            result = subprocess.run([POWERSHELL, '-NoProfile', '-File', str(probe)],
                                    text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('nvidia=tensorrt,cuda,webgpu,ncnn,cpu', result.stdout)
        self.assertIn('amd=directml,webgpu,ncnn,cpu', result.stdout)
        self.assertIn('intel=intel,webgpu,ncnn,cpu', result.stdout)
        self.assertIn('unknown=directml,webgpu,ncnn,cpu', result.stdout)


if __name__ == '__main__':
    unittest.main()
