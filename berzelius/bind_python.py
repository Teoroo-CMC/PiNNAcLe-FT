"""Bind one Python calculation to distinct allocated physical CPU cores."""
import os
import sys
from pathlib import Path
threads = int(sys.argv[1])
physical = {}
for cpu in sorted(os.sched_getaffinity(0)):
    topology = Path('/sys/devices/system/cpu/cpu%d/topology' % cpu)
    key = ((topology / 'physical_package_id').read_text(), (topology / 'core_id').read_text())
    physical.setdefault(key, cpu)
if not 0 < threads <= len(physical):
    raise SystemExit('Requested Python threads exceed the assigned physical CPU cores')
os.sched_setaffinity(0, list(physical.values())[:threads])
os.execvp(sys.argv[2], sys.argv[2:])
