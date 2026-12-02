"""Linux CPU-only checks for core binding and failure propagation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

LAUNCHER=Path(__file__).resolve().parents[2]/'berzelius/launch-clients.py'

@unittest.skipUnless(hasattr(os,'sched_getaffinity'),'Linux CPU affinity required')
class SharedClients(unittest.TestCase):
    def test_clients_get_separate_cores_and_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            code='import json,os; print(json.dumps({"rank":os.environ["PINNACLE_CLIENT_INDEX"],"cpus":sorted(os.sched_getaffinity(0))}))'
            subprocess.run([sys.executable,str(LAUNCHER),'2','1',tmp,sys.executable,'-c',code],check=True,timeout=30)
            result=json.loads((Path(tmp)/'clients.json').read_text())
            outputs=[json.loads((Path(tmp)/('client-%d.log'%i)).read_text()) for i in range(2)]
            self.assertEqual([x['rank'] for x in outputs],['0','1'])
            self.assertTrue(set(outputs[0]['cpus']).isdisjoint(outputs[1]['cpus']))
            self.assertTrue(all(x['exit_status']==0 for x in result['clients']))
    def test_one_failure_stops_other_client(self):
        with tempfile.TemporaryDirectory() as tmp:
            code='import os,time; time.sleep(60) if os.environ["PINNACLE_CLIENT_INDEX"]=="0" else None; raise SystemExit(17)'
            start=time.monotonic()
            result=subprocess.run([sys.executable,str(LAUNCHER),'2','1',tmp,sys.executable,'-c',code],timeout=30)
            self.assertEqual(result.returncode,17)
            self.assertLess(time.monotonic()-start,15)
            record=json.loads((Path(tmp)/'clients.json').read_text())
            self.assertTrue(all(x['exit_status'] is not None for x in record['clients']))
    def test_excess_threads_fail_before_client_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            result=subprocess.run([sys.executable,str(LAUNCHER),'2','100000',tmp,sys.executable,'-c','raise SystemExit(99)'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
            self.assertNotEqual(result.returncode,0)
            self.assertIn(b'exceed',result.stderr)
            self.assertFalse((Path(tmp)/'clients.json').exists())

if __name__=='__main__':unittest.main()
