# Arrhenius runtime helpers

Use the [resource table](../README.md#recommended-arrhenius-run-settings) as a
starting point and calibrate with a short pilot. Set your own account, environment
and paths. These helpers are opt-in; the `arrhen` profile does not invoke them.

## CUDA MPS

[with-mps.sh](with-mps.sh) runs a command through `srun` inside a **single-node,
single-GPU Slurm batch allocation**. It selects the allocated GPU by UUID, creates
private node-local MPS directories, starts/stops the daemon, and returns the
client command's exit status. It also sources [disable-tf32.sh](disable-tf32.sh).
Run it once from the batch shell, not once per rank or inside another `srun`.

Example batch script for three independent MACE trajectories:

```bash
#!/bin/bash
#SBATCH --account=YOUR_PROJECT-gpu
#SBATCH --partition=gpu
#SBATCH --ntasks=3
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=96G
#SBATCH --time=12:00:00
set -euo pipefail
# Load/activate your MACE environment here.
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
bash /path/to/PiNNAcLe-FT/arrhenius/with-mps.sh ./client.sh
```

`client.sh` is your executable driver; use `SLURM_PROCID` to choose each client's
trajectory, seed and separate output directory. Set PyTorch's thread count to
8 in the driver (`torch.set_num_threads(8)`). The helper pins Slurm tasks to CPU
cores and stops the job step if a client fails. MPS does not itself split a model
or distribute training across clients. A single PiNN client does not need MPS.
Separate Nextflow jobs do not share an allocation through `maxForks`.

For CP2K, change the batch request to `--ntasks=8 --ntasks-per-node=8
--cpus-per-task=8`, retain one GPU and 96 GB, and start with a 10-minute walltime
per single-point attempt. Load the CP2K 2026.2 environment, then launch:

```bash
export OMP_NUM_THREADS=8 OMP_PLACES=cores OMP_PROC_BIND=close
bash /path/to/PiNNAcLe-FT/arrhenius/with-mps.sh /path/to/cp2k.psmp -i input.inp
```

For three PiNN replicas or independent gen0 training seeds, start with 70–72
CPU cores and 128 GB RAM, assigning 23 cores per client. Long gen0 training can
be split into checkpointed allocations (e.g. 16 h); pilot-calibrated 3 × 1 ns MD
runs may need 9–24 h. Set TensorFlow intra-op threads to 23
and inter-op threads to 1–2 before runtime initialization. Use batch 1 for PiNN
training and keep float32 explicit for PiNN/MACE, with mixed precision off. CPU allocation alone
does not configure framework threads. A manually pinned layout can reserve
one extra CPU for the daemon; the helper uses Slurm's task binding.

### Containers and diagnostics

Pass the container command directly; the helper exports the MPS paths and adds
them to `APPTAINER_BINDPATH` and `SINGULARITY_BINDPATH` without replacing existing
binds. For example, inside a suitable allocation:

```bash
bash /path/to/PiNNAcLe-FT/arrhenius/with-mps.sh \
    apptainer exec --nv --bind /path/to/project:/path/to/project \
    /path/to/pinn-gpu-acle.sif python /path/to/project/client.py
```

Keep `--nv`, and keep the application files accessible inside the container.
Do not override the helper's MPS pipe or CUDA visibility settings in the client.
No fixed `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` cap is imposed by the helper.
While the job runs, use the pipe path printed in the batch log to inspect clients:

```bash
echo ps | CUDA_MPS_PIPE_DIRECTORY=/tmp/PRINTED-PATH/pipe nvidia-cuda-mps-control
```

The helper leaves logs in the printed node-local directory. Copy them to project
storage before the allocation ends if needed. See [NVIDIA's device mapping and
MPS environment](https://docs.nvidia.com/deploy/mps/latest/appendix-environment-variables.html)
and [Arrhenius Slurm guidance](https://user.naiss.se/arrhenius_hpc/job_management/scheduling/).

## Disable TF32

[disable-tf32.sh](disable-tf32.sh) exports `NVIDIA_TF32_OVERRIDE=0`, TensorFlow
memory growth, and flags disabling TensorFlow's automatic mixed-precision graph
rewrites. It forwards those settings to both Apptainer and Singularity, including
`--cleanenv` launches. Use either form **before starting Python**:

```bash
source /path/to/PiNNAcLe-FT/arrhenius/disable-tf32.sh
pinn train ...  # replace with your actual command and arguments

# Or affect just one command (its exit status is preserved):
bash /path/to/PiNNAcLe-FT/arrhenius/disable-tf32.sh python my_mace_md.py
```

The environment override disables TF32 in NVIDIA libraries for both TensorFlow
and PyTorch; no separate preflight Python process is needed. It does not choose
the model dtype or disable explicitly requested FP16/BF16 autocasting. Keep those
settings explicit in the driver. Memory growth lets TensorFlow clients share GPU
memory but does not impose a per-client memory quota. See [PyTorch's NVIDIA
override](https://docs.pytorch.org/docs/stable/cuda_environment_variables.html),
[TensorFlow TF32](https://www.tensorflow.org/api_docs/python/tf/config/experimental/enable_tensor_float_32_execution),
and [memory growth](https://www.tensorflow.org/guide/gpu).

### Nextflow integration

Source the precision helper in task setup so each Python process receives it:

```groovy
// Add to your site override; use the actual absolute repository path.
process {
    withLabel: 'pinn' {
        beforeScript = 'source /path/to/PiNNAcLe-FT/arrhenius/disable-tf32.sh'
    }
}
```

Merge this with any existing `beforeScript` environment/module setup; assigning a
new value replaces it. The helper must be readable from the task setup shell.
For MACE, likewise append the `source` command after the existing module/conda
setup. The helpers do not change resource requests. For CP2K, use a command such
as `bash /path/to/PiNNAcLe-FT/arrhenius/with-mps.sh /path/to/cp2k.psmp` for
`params.cp2k_cmd`, request the 8 × 8 allocation, and run the wrapper on the host
(`container = null`) after loading the CP2K modules.

## Practical run notes

- **Walltime and restart:** use `--adaptive_md_walltime true` for the workflow's duration-based MD estimate, then calibrate `--md_seconds_per_ps` from a short pilot. For long standalone MD, use a driver that checkpoints positions, momenta, thermostat/RNG state and model hashes, and stops before the scheduler limit. The walltime flag alone does not add checkpoint/restart support.
- **Labels and constraints:** store raw forces (`atoms.get_forces(apply_constraint=False)`), including constrained components, for labelling/training. Keep the full DFT template consistent across generations and omit Wannier/dipole output when only energy/force labels are needed.
- **Training reproducibility:** record model/checkpoint hashes, foundation-model head, dtype, dispersion, data split and seed. Fit atomic dress on training data only; use `--edress_target residual` when refitting a pretrained network's atomic dress. The optional [all-labels / 15,000-step profile](../README.md#retaining-all-labels-with-15000-step-retraining) retains all valid labels and increases retraining steps; allow 30 min per training job.
- **Nextflow and CP2K:** use Nextflow 23.10.1 and inspect the effective config and generated `.command.run` before production. An 8 × 8 CP2K launch needs both `--ntasks=8` and `--cpus-per-task=8`, plus an MPS-aware `params.cp2k_cmd`; the stock `arrhen` command uses 4 ranks. Apply labelling overrides to label `cp2k` (both `cp2kFirst` and `cp2kRetry`). Retain SCF-convergence checks and retry logs. If the CP2K module stack exposes CUDA `stubs` libraries, remove those entries from `LD_LIBRARY_PATH` and use the real driver NVML library (`/lib64/libnvidia-ml.so.1`).
