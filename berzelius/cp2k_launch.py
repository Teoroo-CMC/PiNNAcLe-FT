"""Start container MPI within the physical CPUs assigned to this Slurm step."""
import os
import sys
from pathlib import Path
cores, threads = map(int, sys.argv[1:3])
unique = {}
for cpu in sorted(os.sched_getaffinity(0)):
    topology = Path('/sys/devices/system/cpu/cpu%d/topology' % cpu)
    key = ((topology / 'physical_package_id').read_text(), (topology / 'core_id').read_text())
    unique.setdefault(key, cpu)
cpus = list(unique.values())
if len(cpus) < cores:
    raise SystemExit('Slurm step has fewer physical cores than requested')
repo = os.environ['BERZELIUS_REPO']
mode = os.environ.get('BERZELIUS_CP2K_MODE', 'cpu')
if mode not in ('cpu', 'gpu'):
    raise SystemExit('CP2K mode must be cpu or gpu')
image = os.environ['BERZELIUS_CP2K_' + mode.upper() + '_IMAGE']
mps = mode == 'gpu' and bool(os.environ.get('CUDA_MPS_PIPE_DIRECTORY'))
if mode == 'gpu' and not mps and not os.environ.get('CUDA_VISIBLE_DEVICES'):
    raise SystemExit('GPU CP2K requires a Slurm CUDA allocation')
os.environ.update({
    'APPTAINERENV_BERZELIUS_CPU_LIST': ','.join(map(str, cpus[:cores])),
    'APPTAINERENV_OMP_NUM_THREADS': str(threads),
    'APPTAINERENV_OMP_STACKSIZE': '512M',
    'APPTAINERENV_OPENBLAS_NUM_THREADS': '1',
    'APPTAINERENV_MKL_NUM_THREADS': '1',
    'APPTAINERENV_CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES', '') if mode == 'gpu' else '',
})
if mps:
    for key in ['CUDA_VISIBLE_DEVICES', 'APPTAINERENV_CUDA_VISIBLE_DEVICES', 'SINGULARITYENV_CUDA_VISIBLE_DEVICES']:
        os.environ.pop(key, None)
project = '/proj/' + os.environ['BERZELIUS_ACCOUNT']
data = os.environ.get('BERZELIUS_CP2K_DATA', '')
binds = ['--bind', project + ':' + project]
if data:
    if not Path(data).is_dir():
        raise SystemExit('BERZELIUS_CP2K_DATA must be an existing directory')
    binds += ['--bind', data + ':/cp2k-data:ro']
args = ['apptainer', 'exec'] + (['--nv'] if mode == 'gpu' else []) + [
    '--cleanenv'] + binds + [image,
    'mpiexec', '-launcher', 'fork', '-bind-to', 'none', '-n', str(cores // threads),
    repo + '/berzelius/cp2k_rank.sh'] + sys.argv[3:]
os.execvp(args[0], args)
