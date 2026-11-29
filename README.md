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
+ The energy and force weights of outliers with _f_max_ values exceeding twice the tolerance threshold were set to zero to stabilize the fine-tuning process.
+ A _start_idx_ option was added to params.collect_flags to skip the several initial snapshots when sampling the trajectory, thereby avoiding potential data leakage.

# Installation on Alvis (obsolete) 
+ Download the PiNNAcLe-FT repo
```
git clone https://github.com/Teoroo-CMC/PiNNAcLe-FT.git
```
+ Create the conda environment
```
cd PiNNAcLe-FT
conda env create -f environment.yml
conda activate pinnacle
```
+ Install Nextflow by following the documentation https://www.nextflow.io/docs/latest/install.html
+ Build singularity image of cp2k-2023.2
```
cd docker
apptainer build cp2k2023_2.sif cp2k-v2023.def
```
+ Install the PiNN package
```
cd ..
pip install git+https://github.com/Teoroo-CMC/PiNN.git --no-deps
cp PiNNAcLe-FT/pinn_modified/*.py {PINN_DIR}/models/
```
+ Install the tips package developed by Yunqi, and update the modifications
```
pip install git+https://github.com/yqshao-archive/tips.git
cp PiNNAcLe-FT/tips_modified/io/*.py {TIPS_DIR}/io/
cp PiNNAcLe-FT/tips_modified/cli/*.py {TIPS_DIR}/cli/
```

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

# Running on LUMI

Use the opt-in `lumi` profile for MACE MD, PiNN MD/training on **LUMI-G**, and native **CP2K 2026.1 on LUMI-C**. It reuses the existing workflow modules. Alvis and Arrhenius profiles remain separate. All runtime paths below must be in your project's `/scratch/project_…` or `/project/project_…` directories.

| Task | Production partition | Allocation per task | Default walltime |
|---|---|---|---|
| MACE MD; PiNN MD/training | `small-g` | 1 GCD, 7 physical CPU cores, 60 GB; 4 software threads | 2 days |
| CP2K labelling | `small` | 64 physical CPU cores, 128 GB; 64 MPI ranks × 1 thread | 1 hour |
| TIPS conversion/extraction and dataset preparation | `small` | 4 CPU cores, 8 GB | 1 hour |

One Slurm GPU on LUMI means one **GCD**, half an MI250X card. These single-process ML commands use one GCD; requesting more does not make them distributed. Four software threads are the default because the H₃O⁺ and Au/NaCl benchmarks showed no consistent improvement with seven. The allocation reserves seven cores while staying within one GCD's CPU/memory allowance.

**Accounting:** `small-g` bills the maximum resource share implied by GCDs, CPU cores and memory. With the allocation above, one hour costs **0.5 GPU-hours**. A 64-core/128-GB job on CPU `small` costs **64 CPU-hours per elapsed hour**. `standard`/`standard-g` reserve and bill entire nodes. Use elapsed allocation time, including startup and preprocessing, when budgeting. See the [LUMI billing policy](https://docs.lumi-supercomputer.eu/runjobs/lumi_env/billing/) and [partition limits](https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/partitions/). `small` and `small-g` currently allow three days; the profile requests two days for GPU jobs. Set a shorter walltime for tests.

## Runtime setup

1. Clone this repository in project storage. Copy `lumi/environment.example.sh` to a persistent environment file, edit its account and paths, then source it from Bash:

   ```bash
   cp PiNNAcLe-FT/lumi/environment.example.sh ./lumi-environment.sh
   # Edit LUMI_ACCOUNT, LUMI_ROOT, LUMI_REPO and environment paths.
   source ./lumi-environment.sh
   mkdir -p "$LUMI_ROOT"/{env,cache}
   ```

2. Reuse existing compatible environments by setting `LUMI_PINN_ENV`, `LUMI_MACE_ENV` and, if needed, `LUMI_PYTHONPATH`. Otherwise create them **inside their matching images**, using a short compute allocation for installation:

   ```bash
   binds=(--bind "/scratch/$LUMI_ACCOUNT" --bind "$(realpath "/scratch/$LUMI_ACCOUNT")")
   singularity exec "${binds[@]}" \
     "$LUMI_PINN_IMAGE" bash "$LUMI_REPO/lumi/install-python.sh" pinn
   singularity exec "${binds[@]}" \
     "$LUMI_MACE_IMAGE" bash "$LUMI_REPO/lumi/install-python.sh" mace
   ```

   The installer refuses to overwrite an environment. PiNN uses **Python 3.9 + AMD TensorFlow-ROCm 2.15.1**, because its Estimator API is absent from TensorFlow 2.16. The TensorFlow 2.16.1 base image supplies the ROCm libraries; the project environment supplies TensorFlow 2.15.1. MACE uses **MACE 0.3.15 + PyTorch 2.7.1/ROCm 6.2.4**, Python 3.12. The PiNN commit pinned in the installer includes legacy optimizer compatibility and the calculator fix that prevents stale forces after a geometry change. The TIPS source is pinned and overlaid with this repository's CP2K readers.

   Use the exact image names in the environment example. Do not add `--nv` or `--rocm` to the launcher: the tested images contain their ROCm libraries; injecting host libraries with `--rocm` caused a glibc mismatch. PyTorch still calls its ROCm device `cuda`. `lumi/runtime.sh` preserves Slurm's GPU visibility and binds both the scratch alias and its canonical path, so Nextflow's staged input symlinks remain readable.

   For an environment already packed as **gzip SquashFS**, set `LUMI_PINN_SQUASHFS` to that file and keep `LUMI_PINN_ENV` at the path where it was built. The launcher mounts it there read-only. See [LUMI's SquashFS guidance](https://docs.lumi-supercomputer.eu/storage/formats/FUSE/).

3. Install Nextflow and Java following the [Nextflow installation instructions](https://www.nextflow.io/docs/latest/install.html). The environment file pins **Nextflow 23.10.1**; validation used **Java 11**, reusing the reproduction project's versions. Keep `NXF_HOME` and caches in project storage, as in the environment file. Check the command interfaces:

   ```bash
   "$LUMI_REPO/lumi/bin/pinn" --help
   "$LUMI_REPO/lumi/bin/tips" --help
   nextflow -C "$LUMI_REPO/nextflow.config" config -profile lumi
   ```

## MACE MD

The existing dataset-generation example accepts a local model, geometry format, temperatures and duration. Download the model before submitting; compute jobs should not depend on a model download. For example, create `mace-run.config`:

```groovy
params.md_init = '/scratch/project_XXXXXXXXX/user/input/initial.xyz'
params.md_format = 'extxyz'
params.mace_model = '/scratch/project_XXXXXXXXX/user/models/MACE-matpes-r2scan-0.model'
params.temperatures = [330]
params.md_ps = 250
```

```bash
source ./lumi-environment.sh
nextflow -C "$LUMI_REPO/nextflow.config,$PWD/mace-run.config" \
  run "$LUMI_REPO/example/1_dataset/nvt_md_mace_r2scan.nf" \
  -profile lumi --lumi_gpu_time '2d' -with-trace
```

For a short MACE smoke test, set `params.md_ps = 0.01`, `params.md_log_steps = 1` and use `--lumi_gpu_queue dev-g --lumi_gpu_time 10min`.

For the Au/NaCl MACE-MH-1 model, set `params.mace_head = 'omat_pbe'` and point to that model and geometry. Dispersion is off in this example. Choose a duration that fits the measured speed: 1,000 ps of the Au/NaCl MACE benchmark would exceed `small-g`'s three-day limit. The example retains its original 0.5-fs Bussi NVT dynamics and 200-fs output interval; `params.md_log_steps` changes the output interval in steps. Preserve system-specific constraints in the input format where needed.

## PiNN workflow and CP2K labels

Prepare the same model, geometry, dataset and CP2K template used for the normal workflow. Put their **absolute paths** in a separate run configuration:

```groovy
params.init_model = '/scratch/project_XXXXXXXXX/user/models/gen0'
params.init_geo = '/scratch/project_XXXXXXXXX/user/input/initial.xyz'
params.ref_inp = '/scratch/project_XXXXXXXXX/user/input/r2SCAN-sp.inp'
params.publish = '/scratch/project_XXXXXXXXX/user/results/pinnacle'
// Set the remaining scientific parameters as described below in Usage.
```

```bash
source ./lumi-environment.sh
nextflow -C "$LUMI_REPO/nextflow.config,$PWD/run.config" \
  run "$LUMI_REPO/main.nf" -profile lumi -with-trace
```

The profile loads `cp2k/2026.1` from `/appl/local/csc/modulefiles`. Use absolute basis/potential file paths in the CP2K template, and retain its coordinate, cell, force and stress printing for TIPS. `lumi/cp2k.sh` divides the reserved cores into MPI ranks; `LUMI_CP2K_THREADS=2` gives 32 ranks × 2 threads with the default 64-core allocation. `--lumi_cp2k_cores 16` reserves 16 cores/32 GB instead. Retune for your system and memory requirements; the default is a starting point, not a universal optimum.

To validate your own files, the smoke workflow invokes the **actual PiNN MD and CP2K labelling/merge modules**, using 20 MD steps and one single-point label:

```bash
nextflow -C "$LUMI_REPO/nextflow.config" run "$LUMI_REPO/tests/lumi/smoke.nf" \
  -profile lumi --model /absolute/path/model --geometry /absolute/path/initial.xyz \
  --cp2k_input /absolute/path/complete-single-point.inp \
  --lumi_gpu_queue dev-g --lumi_gpu_time 10min \
  --lumi_cpu_queue debug --lumi_cpu_time 10min -with-trace
```

The complete single-point input must describe that geometry; this test does not generate its coordinates from the XYZ. Omit `--model` or `--cp2k_input` to test one branch. For training, reuse `tests/atomic_dress/smoke.nf` with a small dataset and a target global step one greater than the input checkpoint. Name the input `labels.{yml,tfr}`: `train` and `eval` are reserved output basenames in that process. `dev-g` is for short validation, subject to its per-user limits; production defaults remain `small-g` and `small`.

Validation reused the existing ROCm environments and H₃O⁺ inputs: 20-step MACE and PiNN MD, one PiNN training update, one converged CP2K label, TIPS input generation/merge, and the existing extraction/cache-resume regression all passed. Compute tests used `dev-g`/`debug`; the production `small-g`/`small` allocation directives were checked separately.

Keep the Nextflow driver alive while it submits and monitors jobs. Use `-resume` from the same launch directory to reuse **completed** tasks. This does not resume the molecular dynamics state inside an interrupted task: the current repository MD processes restart that segment. The short validation checks executable/workflow compatibility, not multi-day MD stability or scientific convergence.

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
