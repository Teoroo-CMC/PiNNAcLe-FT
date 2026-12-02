"""Exercise the Berzelius GPU-index adapter with the upstream MPS mocks."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

spec=importlib.util.spec_from_file_location('upstream_mps_tests',Path(__file__).resolve().parents[1]/'arrhenius/test_runtime.py')
upstream=importlib.util.module_from_spec(spec);spec.loader.exec_module(upstream)
WRAPPER=Path(__file__).resolve().parents[2]/'berzelius/with-mps.sh'

class GPUIndexAdapter(unittest.TestCase):
    def setUp(self):
        self.h=upstream.RuntimeHelpers();self.h.setUp()
    def tearDown(self):self.h.tearDown()
    def test_remapped_single_gpu_uses_uuid(self):
        self.h.mock('nvidia-smi', "if '--id=4' in sys.argv: sys.exit(6)\nprint('GPU-test-allocated')\n")
        r=self.h.run_script(WRAPPER,sys.executable,'-c','print("client-ran")',SLURM_JOB_GPUS='4')
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertEqual(r.stdout.strip(),'client-ran')
        self.assertEqual(self.h.calls()[0]['gpu'],'GPU-test-allocated')
        self.assertEqual(self.h.calls()[-1]['stdin'],'quit\n')
    def test_ambiguous_visible_devices_fail_before_daemon(self):
        self.h.mock('nvidia-smi', "print('GPU-first\\nGPU-second')\n")
        r=self.h.run_script(WRAPPER,'true')
        self.assertEqual(r.returncode,2)
        self.assertEqual(self.h.calls(),[])

if __name__=='__main__':unittest.main()
