# PiNNAcLe-FT
PiNNAcLe (https://github.com/Teoroo-CMC/PiNNAcLe) was originally developed for active learn-on-the-fly tasks in machine learning interatomic potential (MLIPs). PiNNAcLe-FT is an extension of PiNNAcLe for efficient foundational model distillation and fine-tuning (FT) with DFT labels: A. van Hees, Z.-Y. Zhang, L. Andersson, and C. Zhang, _Advanced Science_ (**2026**): e78513. https://doi.org/10.1002/advs.78513.

<img src="/PiNNAcLe-FT.png" alt="pinnnacle-ft" style="height: 121px; width:598px;"/>

# What’s New
+ Eliminate the need to construct a large initial DFT dataset and ensure stable dynamics of gen0 model via foundation model distillation.
+ Enable workflows to start from a pre-trained model (gen0) via atomic dress matching between foundation model and DFT labeller.

# Motivation
+ The original PiNNAcLe workflow requires a large initial DFT dataset to build PiNet2-P3 models in the first generation, i.e., gen0 model.
+ Constructing a large DFT dataset is a time-consuming and inefficient process.
+ Insufficient initial DFT data or limited conformational diversity often leads to unstable gen0 model, thereby slowing down both subsequent DFT labelling and active learn-on-the-fly convergence in the PiNNAcLe.

# Approach
+ Construct a diverse dataset for target systems using low-cost (compared to DFT not to the distilled model!) foundation models, e.g., MACE-MP-0, https://github.com/ACEsuit/mace-foundations.
+ Pre-train PiNet2-P3 on this dataset for the gen0 model, i.e. foundation model distillation (see https://doi.org/10.1016/j.electacta.2026.149136).
+ Initiate the PiNNAcLe-FT workflow to fine-tune the gen0 model with DFT labels and the matched atomic dress.
  - In each generation, a number of new snapshots are collected from the MD trajectory.
  - The collected snapshots are then labeled using the CP2K package (https://www.cp2k.org) at the predefined DFT level and added to the DFT dataset.
  - The atomic dresses in the PiNet2-P3 are updated based on the new training set, followed by model fine-tuning for the next generation.
+ By default, the energy and force weights of outliers with _f_max_ values exceeding twice the tolerance threshold are set to zero to stabilize the fine-tuning process. Set `params.exclude_outliers = false` to retain unit weights.
+ A _start_idx_ option was added to params.collect_flags to skip the several initial snapshots when sampling the trajectory, thereby avoiding potential data leakage.


# Installation on Arrhenius

+ Description of the machine: https://www.naiss.se/resource/arrhenius/

+ Install Nextflow by following the documentation https://www.nextflow.io/docs/latest/install.html

+ Prepare the GPU environment for installation
```
srun -A naiss2026-3-693-gpu -p gpu --gres=gpu:nvidia_gh200_120gb:1 -t 2:00:00 --mem=120G --pty bash
module load GPU/Miniforge/26.3.2-2-eb
```

+ Download the PiNNAcLe-FT repo
```
git clone https://github.com/Teoroo-CMC/PiNNAcLe-FT.git
```
+ Create the conda environment
```
cd PiNNAcLe-FT
conda env create -f environment_arrhenius.yml -p /nobackup/proj/disk/snic2022-5-322/shared/zhanyun/conda_envs/pinnacle
conda activate /nobackup/proj/disk/snic2022-5-322/shared/zhanyun/conda_envs/pinnacle
```
+ Build the PiNN GPU docker image
```
git clone https://github.com/Teoroo-CMC/PiNN.git
cp ../pinn_modified/Singularity-acle* PiNN/
cp -r ../tips_modified PiNN
cd PiNN
mkdir apptainer-cache
mkdir apptainer-tmp
export APPTAINER_CACHEDIR=/nobackup/proj/disk/snic2022-5-322/shared/zhanyun/PiNNAcLe-FT/docker/PiNN/apptainer-cache
export APPTAINER_TMPDIR=/nobackup/proj/disk/snic2022-5-322/shared/zhanyun/PiNNAcLe-FT/docker/PiNN/apptainer-tmp
apptainer build pinn-gpu-acle.sif Singularity-acle.gpu
apptainer exec "pinn-gpu-acle.sif" pinn --help # check
```
+ Check if the tips package was updated correctly
```
apptainer exec "pinn-gpu-acle.sif" tips --help
apptainer exec pinn-gpu-acle.sif bash -c 'TIPS_DIR=$(python -c "import tips, os; print(os.path.dirname(tips.__file__))"); echo "tips: $TIPS_DIR"; cat "$TIPS_DIR/io/dataset.py"'
```

+ Press Ctrl+D to exit the GPU environment.

+ Build the PiNN CPU docker image
</br> Although tips can run on GPU nodes, using a GPU node is inconvenient and may unnecessarily consume GPU resources.
</br> Therefore, running tips on the CPU-only login node is a better way. For this purpose, we also need a CPU-only Docker image.
```
cd PiNN
apptainer build pinn-cpu-acle.sif Singularity-acle
apptainer exec "pinn-cpu-acle.sif" pinn --help # check pinn
apptainer exec "pinn-cpu-acle.sif" tips --help # check tips
```

## Recommended Arrhenius run settings

Recommended starting points for small systems; calibrate walltimes and memory
with a short pilot for your model and system size. All rows use the `gpu` partition
and **one GH200 per allocation**; memory is host RAM for the whole allocation.
Selecting `-profile arrhen` alone does not apply these settings or enable MPS.
Set your own account, paths and resource overrides.

| Task | CPU cores and host RAM | GPU sharing / runtime | Walltime guidance |
|---|---|---|---|
| MACE MD | 3 independent trajectories × 8 cores; 96 GB total | 3 CUDA MPS clients; PyTorch/OMP 8 threads per client, `OPENBLAS_NUM_THREADS=1`; float32, TF32 off | Start with 12 h per 200 ps/trajectory segment, then calibrate; checkpoint and resume longer runs |
| PiNN MD | 23 cores, 48 GB for one workflow process; 70–72 cores, 128 GB for 3 replicas | MPS for the 3-replica case, with 23 cores pinned per client; TensorFlow float32, TF32 off, memory growth on | Workflow starting estimate: 40 s/ps + 3 min, minimum 10 min; pilot-calibrated standalone 3 × 1 ns jobs may need 9–24 h |
| PiNN training | 23 cores, 48 GB for one fine-tuning process; 70 cores, 128 GB for 3 gen0 seeds | MPS for independent gen0 seeds (23 cores/client + 1 daemon core); batch 1, float32, TF32/mixed precision off, memory growth on | 10 min for 5,000-step FT; 30 min for 15,000-step FT. Split long gen0 training into checkpointed allocations (e.g. 16 h) |
| CP2K labelling | 8 MPI ranks × 8 OpenMP threads = 64 cores; 96 GB | CP2K 2026.2 `cp2k.psmp`; 8 ranks share the GPU through MPS; `OMP_NUM_THREADS=8`, `OMP_PLACES=cores`, `OMP_PROC_BIND=close` | 10 min **per single-point attempt**, including a separate SCF retry when needed |

For PiNN, set TensorFlow intra-op threads to the client's core budget (23 here)
and inter-op threads to 1–2; CPU allocation alone does not set framework threads.

### Sharing one GPU with CUDA MPS

MPS shares a GPU **within one Slurm allocation** among independent trajectories,
training seeds, or CP2K MPI ranks. Separate Nextflow jobs do not share an allocation
just because `maxForks` is increased. A single PiNN client does not need MPS.
Keep each replica/seed's output directory separate and pin clients to disjoint CPU
cores. Start without a fixed `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` cap and tune
only after measuring concurrent throughput.

The following Bash wrapper can be saved as `with-mps.sh` and called **inside a
one-GPU batch allocation** after loading the application's environment. For MACE,
request `--ntasks=3 --ntasks-per-node=3 --cpus-per-task=8 --gpus=1 --mem=96G`
and run `bash with-mps.sh ./client.sh`; `client.sh` selects its trajectory and
output directory using `SLURM_PROCID`. For CP2K, request `--ntasks=8 --ntasks-per-node=8 --cpus-per-task=8`
with `--gpus=1 --mem=96G`, then run `bash with-mps.sh /path/to/cp2k.psmp -i input.inp` with the
OpenMP settings in the table. Use your `-gpu` account and the `gpu` partition;
check current [Arrhenius Slurm guidance](https://user.naiss.se/arrhenius_hpc/job_management/scheduling/).

```bash
#!/bin/bash
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Run inside a Slurm allocation}"
: "${SLURM_JOB_GPUS:?Expected one allocated GPU}"
# Resolve the allocated physical GPU, not an arbitrary device on a shared node.
GPU_UUID=$(nvidia-smi --id="$SLURM_JOB_GPUS" --query-gpu=uuid --format=csv,noheader)
[[ "$GPU_UUID" == GPU-* && "$GPU_UUID" != *$'\n'* ]]
export CUDA_MPS_PIPE_DIRECTORY="/tmp/$USER/mps-$SLURM_JOB_ID/pipe"
export CUDA_MPS_LOG_DIRECTORY="/tmp/$USER/mps-$SLURM_JOB_ID/log"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
export NVIDIA_TF32_OVERRIDE=0
CUDA_VISIBLE_DEVICES="$GPU_UUID" nvidia-cuda-mps-control -d
trap 'echo quit | nvidia-cuda-mps-control >/dev/null 2>&1 || true' EXIT
# MPS remaps the device; do not reuse Slurm's numeric device mask in clients.
srun --ntasks="$SLURM_NTASKS" --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --cpu-bind=cores --gpu-bind=none env -u CUDA_VISIBLE_DEVICES "$@"
```

For container clients, use `apptainer exec --nv`, bind
`"$CUDA_MPS_PIPE_DIRECTORY:$CUDA_MPS_PIPE_DIRECTORY"`, and forward
`APPTAINERENV_CUDA_MPS_PIPE_DIRECTORY` / `APPTAINERENV_CUDA_MPS_LOG_DIRECTORY`
with the corresponding host values. While clients run, check `echo ps |
nvidia-cuda-mps-control`; save the client list and logs with the job provenance.
See NVIDIA's [MPS environment and device mapping](https://docs.nvidia.com/deploy/mps/latest/appendix-environment-variables.html).

### Disable TF32 explicitly

Set these **before launching Python**, including in Nextflow task environments
(e.g. `beforeScript`), and pass them into Apptainer:

```bash
export NVIDIA_TF32_OVERRIDE=0
export APPTAINERENV_NVIDIA_TF32_OVERRIDE=0
export TF_FORCE_GPU_ALLOW_GROWTH=true APPTAINERENV_TF_FORCE_GPU_ALLOW_GROWTH=true
export TF_ENABLE_AUTO_MIXED_PRECISION=0 APPTAINERENV_TF_ENABLE_AUTO_MIXED_PRECISION=0
export TF_ENABLE_AUTO_MIXED_PRECISION_GRAPH_REWRITE=0
export APPTAINERENV_TF_ENABLE_AUTO_MIXED_PRECISION_GRAPH_REWRITE=0
```

Also apply and check the relevant framework policy before creating models or
tensors. Add the appropriate block to your entry point;
a separate Python preflight does not configure subsequent Python processes:

```python
# PiNN / TensorFlow
import tensorflow as tf
tf.config.experimental.enable_tensor_float_32_execution(False)
for gpu in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(gpu, True)
assert not tf.config.experimental.tensor_float_32_execution_enabled()
```

```python
# MACE / PyTorch
import torch
torch.set_float32_matmul_precision('highest')
torch.backends.cudnn.allow_tf32 = False
assert torch.get_float32_matmul_precision() == 'highest'
assert not torch.backends.cudnn.allow_tf32
```

Disabling TF32 preserves full float32 operations; it does not select float64 or
disable FP16/BF16 autocasting. Keep the model dtype explicit and mixed precision
off. See [TensorFlow TF32](https://www.tensorflow.org/api_docs/python/tf/config/experimental/enable_tensor_float_32_execution),
[GPU memory growth](https://www.tensorflow.org/guide/gpu), and
[PyTorch's NVIDIA override](https://docs.pytorch.org/docs/stable/cuda_environment_variables.html).

### Practical run notes

- **Walltime and restart:** use `--adaptive_md_walltime true` for the workflow's duration-based MD estimate, then calibrate `--md_seconds_per_ps` from a short pilot. For long standalone MD, use a driver that checkpoints positions, momenta, thermostat/RNG state and model hashes, and stops before the scheduler limit. The walltime flag alone does not add checkpoint/restart support.
- **Labels and constraints:** store raw forces (`atoms.get_forces(apply_constraint=False)`), including constrained components, for labelling/training. Keep the full DFT template consistent across generations and omit Wannier/dipole output when only energy/force labels are needed.
- **Training reproducibility:** record model/checkpoint hashes, foundation-model head, dtype, dispersion, data split and seed. Fit atomic dress on training data only; use `--edress_target residual` when refitting a pretrained network's atomic dress. The optional [all-labels / 15,000-step profile](#retaining-all-labels-with-15000-step-retraining) retains all valid labels and increases retraining steps; allow 30 min per training job.
- **Nextflow and CP2K:** use Nextflow 23.10.1 and inspect the effective config and generated `.command.run` before production. An 8 × 8 CP2K launch needs both `--ntasks=8` and `--cpus-per-task=8`, plus an MPS-aware `params.cp2k_cmd`; the stock `arrhen` command uses 4 ranks. Apply labelling overrides to label `cp2k` (both `cp2kFirst` and `cp2kRetry`). Retain SCF-convergence checks and retry logs. If the CP2K module stack exposes CUDA `stubs` libraries, remove those entries from `LD_LIBRARY_PATH` and use the real driver NVML library (`/lib64/libnvidia-ml.so.1`).

# Installation on LUMI

+ Use the `lumi` profile for MACE and PiNN on LUMI-G and CP2K 2026.1 labelling on LUMI-C.

+ Download the repository into your project's scratch directory and prepare the environment file.

```bash
git clone https://github.com/Teoroo-CMC/PiNNAcLe-FT.git
cp PiNNAcLe-FT/lumi/environment.example.sh ./lumi-environment.sh
# Edit the account and paths in lumi-environment.sh, then source it from Bash.
source ./lumi-environment.sh
mkdir -p "$LUMI_ROOT"/{env,cache}
```

+ Reuse compatible environments by setting `LUMI_PINN_ENV` and `LUMI_MACE_ENV`, or create them inside the supplied LUMI containers using a short compute allocation.

```bash
binds=(--bind "/scratch/$LUMI_ACCOUNT" --bind "$(realpath "/scratch/$LUMI_ACCOUNT")")
singularity exec "${binds[@]}" \
  "$LUMI_PINN_IMAGE" bash "$LUMI_REPO/lumi/install-python.sh" pinn
singularity exec "${binds[@]}" \
  "$LUMI_MACE_IMAGE" bash "$LUMI_REPO/lumi/install-python.sh" mace
```

The setup uses TensorFlow-ROCm 2.15.1/Python 3.9 for PiNN and MACE 0.3.15 with PyTorch 2.7.1/ROCm 6.2.4 for MACE. The installer applies this repository's TIPS modifications and refuses to overwrite existing environments.

+ Install [Nextflow](https://www.nextflow.io/docs/latest/install.html) and Java. The environment file pins Nextflow 23.10.1; validation used Java 11. Check the installation:

```bash
"$LUMI_REPO/lumi/bin/pinn" --help
"$LUMI_REPO/lumi/bin/tips" --help
nextflow -C "$LUMI_REPO/nextflow.config" config -profile lumi
```

Run examples are provided in comments in [conf/lumi.config](conf/lumi.config), with short validation commands in [tests/lumi/smoke.nf](tests/lumi/smoke.nf).

Recommended starting configurations:

| Task | Partition | Allocation per task | Default walltime |
|---|---|---|---|
| MACE MD; PiNN MD/training | `small-g` | 1 GCD, 7 physical CPU cores, 60 GB; 4 software threads | 2 days |
| CP2K labelling | `small` | 64 physical CPU cores, 128 GB; 64 MPI ranks × 1 thread | 1 hour |
| TIPS conversion/extraction and dataset preparation | `small` | 4 CPU cores, 8 GB | 1 hour |

**Billing:** one GCD is half an MI250X card. With the allocations above, `small-g` costs **0.5 GPU-hours per elapsed hour**, and CP2K on `small` costs **64 CPU-hours per elapsed hour**. Billing uses the largest resource share implied by GPUs, CPU cores and memory; larger memory requests can increase the charge. `standard`/`standard-g` bill entire nodes. Include startup and preprocessing time when budgeting. See the [LUMI billing policy](https://docs.lumi-supercomputer.eu/runjobs/lumi_env/billing/) and [partition limits](https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/partitions/).

# Usage
+ Step 1: Run MD simulations using foundation models to construct a large and conformationally diverse dataset from the trajectories.
  - Conformational diversity can be enhanced by performing MD simulations at varying temperatures or concentrations.
+ Step 2: Pre-train PiNet2-P3 on the constructed dataset for the gen0 model.
  - For more usage details, please refer to the PiNN repo https://github.com/Teoroo-CMC/PiNN/ and our publication regarding this step: https://doi.org/10.1016/j.electacta.2026.149136.
+ Step 3: Prepare input and configuration files for PiNNAcLe-FT.
  - Modify the CP2K input parameters in _input/cp2k/r2SCAN-sp.inp_ to match your target system.
  - Copy the system XYZ file to _input/geo_ and the pre-trained models to _input/models_.
  - Update the environment path, PYTHONPATH, cp2k2023_2.sif path, GPU configuration, and SLURM account in the _nextflow.config_ file.
+ Step 4: Adjust the PiNNAcLe-FT hyperparameters in _nextflow/acle-cp2k-from-user-model.nf_ based on your specific task.
  - The _params.change_edress_ hyperparameter controls whether the e_dress in PiNet2-P3 is updated during fine-tuning.
  - If disk space is limited, uncomment **release_space** channel to remove some intermediate files.
  - For other hyperparameters, please refer to the original PiNNAcLe documentation: https://teoroo-cmc.github.io/PiNNAcLe/recipe/acle/
+ Step 5: Fine-tune the gen0 model according to the active learn-on-the-fly implemented in PiNNAcLe untill meeting the convergence criteria.
```
cd PiNNAcLe-FT
nextflow run main.nf -profile alvis -bg > log.out                  # on Alvis
NXF_VER=23.10.1 nextflow run main.nf -profile arrhen -bg > log.out # on Arrhenius
```

## Retaining all labels with 15,000-step retraining

The optional [all_labels_15000 profile](conf/all-labels-15000.config) retains all
valid labels and sets 15,000-step retraining. It can be combined with a site
profile; for the supplied H₃O⁺(sol) example, after the setup above:

```bash
NXF_VER=23.10.1 nextflow run main.nf -profile arrhen,all_labels_15000
```

The profile sets `params.exclude_outliers = false` (energy and every force
component receive weight 1 in both training and evaluation), `params.filters = ''`
(no post-label force-magnitude filter), and the existing `params.retrain_step = 15000`
(15,000 additional optimizer steps per retraining round). Converged generations
still skip retraining. The initial checkpoint target, atomic-dress settings,
convergence thresholds, pre-label geometry filter and DFT-label validity checks
are unchanged.

Without this profile, outlier exclusion remains enabled, `retrain_step` remains
5,000, and the post-label force filter remains active. The switches can also be
set independently, for example `--exclude_outliers false --retrain_step 15000`;
`--exclude_outliers true` restores zero weighting even with the profile selected.
Site resource settings still apply; custom short training walltimes should be
increased for the longer retraining rounds (e.g. 30 minutes instead of 10).

## Configuring trajectory extraction resources

Frame extraction can be scheduled independently of other TIPS processes using an optional configuration override. See [the extraction resource example](example/extraction/README.md) and [the synthetic integration regression](tests/extraction/README.md). Existing execution settings are unchanged unless an override is supplied.

### DFT labels

Unconverged CP2K single points are retried once using their own saved wavefunction
(no atomic-guess fallback). Each attempt uses the configured `cp2k` resources;
site overrides by process name must cover both `cp2kFirst` and `cp2kRetry`.
After all attempts finish, at least 90% of `sp_points` must have valid labels
(9 of the default 10). Only valid labels enter evaluation and training; all four
error thresholds still apply. Attempt logs and outcomes are published separately.
Launch failures and scheduler timeouts remain workflow errors. CP2K MD is unchanged.
