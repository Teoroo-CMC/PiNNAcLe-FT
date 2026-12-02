"""Run independent clients on disjoint physical cores in one Slurm task.

Usage: launch-clients.py CLIENTS THREADS LOG_DIRECTORY COMMAND [ARG...]
COMMAND must choose separate output/checkpoint paths using SLURM_PROCID (or
PINNACLE_CLIENT_INDEX). The launcher does not split a model or training job.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

if len(sys.argv) < 5:
    raise SystemExit(__doc__)
clients, threads = map(int, sys.argv[1:3])
out = Path(sys.argv[3]).resolve()
command = sys.argv[4:]
physical = {}
for cpu in sorted(os.sched_getaffinity(0)):
    topology = Path('/sys/devices/system/cpu/cpu%d/topology' % cpu)
    key = ((topology / 'physical_package_id').read_text(), (topology / 'core_id').read_text())
    physical.setdefault(key, cpu)
cpus = list(physical.values())
if clients < 1 or threads < 1 or clients * threads > len(cpus):
    raise SystemExit('Client threads exceed the assigned physical CPU cores')
out.mkdir(parents=True, exist_ok=True)
if (out / 'clients.json').exists():
    raise SystemExit('Use a new log directory for each launch')
processes = []
started = time.monotonic()
status = 0

def stop_clients():
    for process, stream, mask in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for process, stream, mask in processes:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()

def interrupted(signum, frame):
    raise SystemExit(128 + signum)

signal.signal(signal.SIGTERM, interrupted)
signal.signal(signal.SIGINT, interrupted)
try:
    for rank in range(clients):
        mask = cpus[rank * threads:(rank + 1) * threads]
        env = dict(os.environ, SLURM_PROCID=str(rank), PINNACLE_CLIENT_INDEX=str(rank),
                   OMP_NUM_THREADS=str(threads), BERZELIUS_TASK_THREADS=str(threads))
        stream = (out / ('client-%d.log' % rank)).open('w')
        args = ['taskset', '-c', ','.join(map(str, mask))] + command
        process = subprocess.Popen(args, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        processes.append((process, stream, mask))
    while True:
        codes = [p.poll() for p, _, _ in processes]
        failures = [code for code in codes if code is not None and code != 0]
        if failures:
            status = failures[0] if failures[0] > 0 else 128 - failures[0]
            break
        if all(code is not None for code in codes):
            break
        time.sleep(0.1)
except BaseException:
    status = 1
    raise
finally:
    stop_clients()
    records = []
    for process, stream, mask in processes:
        stream.close()
        records.append(dict(pid=process.pid, exit_status=process.returncode, cpu_mask=mask))
    (out / 'clients.json').write_text(json.dumps(dict(command=command, clients=records,
        wall_seconds=time.monotonic()-started, physical_cores=cpus), indent=2) + '\n')
sys.exit(status)
