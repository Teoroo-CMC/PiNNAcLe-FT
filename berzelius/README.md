# Berzelius Ampere

Follow the [installation and recommended settings](../README.md#installation-on-berzelius-ampere).
The `berzelius` profile uses CUDA containers, physical-core binding and one
calculation per GPU. Run examples are in [conf/berzelius.config](../conf/berzelius.config).
Set your allocation and absolute paths in [environment.example.sh](environment.example.sh).

## CP2K images and input

[setup.sh](setup.sh) downloads the CP2K 2025.1 MPICH CPU/CUDA images. The wrapper
uses MPI inside the image; no host CP2K build or CUDA toolkit module is needed.
Images and Python package versions are recorded during setup.

Use `/opt/cp2k/data` for the image's bundled data. To reuse your basis,
potential and dispersion files, set `BERZELIUS_CP2K_DATA` to their host directory
and use `/cp2k-data/BASIS_MOLOPT`, `/cp2k-data/GTH_POTENTIALS` and
`/cp2k-data/dftd3.dat` in the input. This read-only mount also avoids CP2K's
filename-length limit on deep project paths.

Enable `FORCE_EVAL/SUBSYS/PRINT/CELL`, `ATOMIC_COORDINATES` and
`FORCE_EVAL/PRINT/FORCES`, as in the repository's reference template. TIPS needs
the printed geometry and forces to create labels; stress is optional.
The reader supports both CP2K 2025 and 2026 force tables. Avoid requiring a
processor-specific ELPA kernel in a portable input.

## Share one A100 with MPS

For three independent trajectories or training seeds, use **one A100, 16 CPU
cores, 64 GB RAM and four threads/client**. The helper reuses Arrhenius's MPS
lifecycle and precision settings, adapts the Berzelius GPU index mapping,
and gives clients disjoint physical CPU cores.

```bash
#!/bin/bash -l
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=berzelius
#SBATCH --constraint=thin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH --time=06:00:00
set -euo pipefail
source /proj/YOUR_ACCOUNT/your/path/berzelius-environment.sh
export BERZELIUS_ENGINE=pinn  # use mace for MACE MD
export BERZELIUS_REQUIRE_GPU=1
bash "$BERZELIUS_REPO/berzelius/with-mps-clients.sh" \
  3 4 "$PWD/mps-logs-$SLURM_JOB_ID" bash "$PWD/run-one-client.sh"
```

In `run-one-client.sh`, use `$PINNACLE_CLIENT_INDEX` (0, 1 or 2) to select
separate working directories, checkpoints, seeds and scientific parameters.
Run Python through `"$BERZELIUS_REPO/berzelius/bin/python"`. Do not add another
`srun` or reset `CUDA_VISIBLE_DEVICES` inside the client. The launcher records
client logs and exit statuses and stops the remaining clients if one fails.
It does not create independent scientific inputs or change directories for you.
Nextflow tasks are not automatically batched onto a shared GPU.

## Validation

The 1–2 December 2026 Au(100)/NaCl tests used 255 atoms, 1/2/3 ML clients with
and without MPS, repeated one-client and three-MPS endpoints, and larger
Arrhenius-style CPU layouts. All 34 performance runs passed numerical checks.
Three-client aggregate gains were 1.37× MACE MD, 2.50× PiNN MD and 2.16× PiNN
training; 8 threads/client for MACE and 23 for PiNN did not improve throughput
meaningfully. CP2K MPS 8 MPI × 8 threads took 243 s but cost more than the
1×16 GPU default; CPU64 was faster and cheaper for this input.

Actual Nextflow checks covered MACE/PiNN MD, resumed training, CPU/GPU CP2K
labels, and MPS CP2K labelling plus TIPS merge. Run a short check with your inputs:

```bash
nextflow -C "$BERZELIUS_REPO/nextflow.config" \
  run "$BERZELIUS_REPO/tests/berzelius/smoke.nf" -profile berzelius \
  --model /proj/ACCOUNT/user/model --geometry /proj/ACCOUNT/user/snapshot.xyz \
  --cp2k_input /proj/ACCOUNT/user/single-point.inp \
  --berzelius_gpu_time 15min --berzelius_cp2k_time 15min -with-trace
```

Omit `--model` or `--cp2k_input` to test one branch. In the PiNN environment,
run parser regressions with `python -m unittest discover -s tests -p 'test_cp2k*.py' -v`.
These short tests do not establish long-run stability or the resources needed
for other systems. Check the [NSC GPU guide](https://www.nsc.liu.se/support/systems/berzelius-gpu/)
for billing and GPU-efficiency requirements before scaling production jobs.
