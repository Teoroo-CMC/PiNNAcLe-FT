"""Local launcher regression checks; no CUDA, Slurm or containers required.

Run: python3 -m unittest discover -s tests/arrhenius -v
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
MPS = REPO / 'arrhenius/with-mps.sh'
PRECISION = REPO / 'arrhenius/disable-tf32.sh'


class RuntimeHelpers(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.log = self.root / 'calls.jsonl'
        self.env = dict(os.environ, PATH=f'{self.root}:{os.environ["PATH"]}',
                        CALL_LOG=str(self.log), SLURM_JOB_ID='runtime-test',
                        SLURM_JOB_NUM_NODES='1', SLURM_JOB_GPUS='2',
                        SLURM_NTASKS='3', SLURM_CPUS_PER_TASK='8',
                        CUDA_VISIBLE_DEVICES='2',
                        APPTAINERENV_CUDA_VISIBLE_DEVICES='2',
                        SINGULARITYENV_CUDA_VISIBLE_DEVICES='2',
                        APPTAINER_BINDPATH='/project:/project',
                        SINGULARITY_BINDPATH='/scratch:/scratch')
        self.mock('nvidia-smi', "print('GPU-test-allocated')\n")
        self.mock('nvidia-cuda-mps-control', '''
record = {'command': 'mps', 'args': sys.argv[1:],
          'gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
          'pipe': os.environ['CUDA_MPS_PIPE_DIRECTORY']}
if '-d' not in sys.argv:
    record['stdin'] = sys.stdin.read()
with open(os.environ['CALL_LOG'], 'a') as f:
    f.write(json.dumps(record) + '\\n')
''')
        self.mock('srun', '''
args = sys.argv[1:]
with open(os.environ['CALL_LOG'], 'a') as f:
    f.write(json.dumps({'command': 'srun', 'args': args}) + '\\n')
while args[0].startswith('--'):
    args.pop(0)
os.execvp(args[0], args)
''')

    def mock(self, name, body):
        path = self.root / name
        path.write_text(f'#!{sys.executable}\nimport os, sys, json\n' + body)
        path.chmod(0o755)

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def tearDown(self):
        for call in self.calls():
            if call['command'] == 'mps':
                root = Path(call['pipe']).parent
                if root.name.startswith('pinnacle-mps-runtime-test.'):
                    shutil.rmtree(root, ignore_errors=True)
        self.tmp.cleanup()

    def run_script(self, script, *args, **changes):
        return subprocess.run(['bash', str(script), *args], env=dict(self.env, **changes),
                              text=True, capture_output=True, timeout=10)

    def test_precision_wrapper_forwards_arguments_environment_and_exit(self):
        code = "import os,sys; print(os.environ['NVIDIA_TF32_OVERRIDE']); print(sys.argv[1]); sys.exit(23)"
        result = self.run_script(PRECISION, sys.executable, '-c', code, 'argument with spaces',
                                 NVIDIA_TF32_OVERRIDE='1')
        self.assertEqual(result.returncode, 23)
        self.assertEqual(result.stdout.splitlines(), ['0', 'argument with spaces'])

    def test_precision_can_be_sourced_and_forwards_container_settings(self):
        code = '''source "$1"
"$2" -c 'import json,os; print(json.dumps({k:v for k,v in os.environ.items() if "TF32" in k or "TF_FORCE_GPU_ALLOW_GROWTH" in k or "TF_ENABLE_AUTO_MIXED_PRECISION" in k}))'
'''
        result = subprocess.run(['bash', '-c', code, '_', str(PRECISION), sys.executable],
                                env=self.env, text=True, capture_output=True, check=True)
        values = json.loads(result.stdout)
        for prefix in ['', 'APPTAINERENV_', 'SINGULARITYENV_']:
            for key, value in [('NVIDIA_TF32_OVERRIDE', '0'), ('TF_FORCE_GPU_ALLOW_GROWTH', 'true'),
                               ('TF_ENABLE_AUTO_MIXED_PRECISION', '0'),
                               ('TF_ENABLE_AUTO_MIXED_PRECISION_GRAPH_REWRITE', '0')]:
                self.assertEqual(values[prefix + key], value)

    def test_mps_selects_gpu_forwards_bindings_and_cleans_up(self):
        keys = ['CUDA_VISIBLE_DEVICES', 'APPTAINERENV_CUDA_VISIBLE_DEVICES',
                'SINGULARITYENV_CUDA_VISIBLE_DEVICES', 'CUDA_MPS_PIPE_DIRECTORY',
                'APPTAINERENV_CUDA_MPS_PIPE_DIRECTORY', 'SINGULARITYENV_CUDA_MPS_PIPE_DIRECTORY',
                'APPTAINER_BINDPATH', 'SINGULARITY_BINDPATH', 'NVIDIA_TF32_OVERRIDE']
        code = f'import os,json,sys; print(json.dumps({{k:os.environ.get(k) for k in {keys!r}}})); print(sys.argv[1])'
        result = self.run_script(MPS, sys.executable, '-c', code, 'argument with spaces')
        self.assertEqual(result.returncode, 0, result.stderr)
        values = json.loads(result.stdout.splitlines()[0])
        self.assertEqual(result.stdout.splitlines()[1], 'argument with spaces')
        for key in keys[:3]:
            self.assertIsNone(values[key])
        pipe = values['CUDA_MPS_PIPE_DIRECTORY']
        self.assertEqual(values['APPTAINERENV_CUDA_MPS_PIPE_DIRECTORY'], pipe)
        self.assertEqual(values['SINGULARITYENV_CUDA_MPS_PIPE_DIRECTORY'], pipe)
        root = str(Path(pipe).parent)
        self.assertEqual(values['APPTAINER_BINDPATH'], f'/project:/project,{root}:{root}')
        self.assertEqual(values['SINGULARITY_BINDPATH'], f'/scratch:/scratch,{root}:{root}')
        self.assertEqual(values['NVIDIA_TF32_OVERRIDE'], '0')
        calls = self.calls()
        self.assertEqual([x['command'] for x in calls], ['mps', 'srun', 'mps'])
        self.assertEqual(calls[0]['gpu'], 'GPU-test-allocated')
        self.assertIn('--ntasks=3', calls[1]['args'])
        self.assertIn('--cpus-per-task=8', calls[1]['args'])
        self.assertIn('--gpu-bind=none', calls[1]['args'])
        self.assertEqual(calls[2]['stdin'], 'quit\n')
        self.assertEqual(calls[0]['pipe'], calls[2]['pipe'])

    def test_mps_preserves_failure_and_still_stops_daemon(self):
        result = self.run_script(MPS, sys.executable, '-c', 'raise SystemExit(17)')
        self.assertEqual(result.returncode, 17, result.stderr)
        self.assertEqual(self.calls()[-1]['stdin'], 'quit\n')

    def test_unsupported_allocations_fail_before_daemon_start(self):
        for changes in [{'SLURM_JOB_NUM_NODES': '2'}, {'SLURM_JOB_GPUS': '0,1'},
                        {'SLURM_NTASKS': '0'}, {'SLURM_CPUS_PER_TASK': ''}]:
            with self.subTest(changes=changes):
                self.assertEqual(self.run_script(MPS, 'true', **changes).returncode, 2)
                self.assertEqual(self.calls(), [])

    def test_missing_command_does_not_start_daemon(self):
        self.assertEqual(self.run_script(MPS).returncode, 2)
        self.assertEqual(self.run_script(PRECISION).returncode, 2)
        self.assertEqual(self.calls(), [])


if __name__ == '__main__':
    unittest.main()
