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

Starting points for small systems on **one GH200 in `gpu`**. RAM is per allocation;
adjust walltimes with a short pilot. Apply these settings through your site configuration.

| Task | CPU cores | RAM | Walltime |
|---|---|---|---|
| MACE MD, 3 trajectories | 8 per trajectory | 96 GB | 12 h for 200 ps per trajectory |
| PiNN MD, 1 replica | 23 | 48 GB | 40 s/ps + 3 min; minimum 10 min |
| PiNN training, 1 model | 23 | 48 GB | 10 min for 5,000 steps; 30 min for 15,000 steps |
| CP2K labelling | 8 MPI ranks × 8 threads | 96 GB | 10 min per attempt |

- **MPS** lets independent trajectories, training seeds or CP2K ranks share a GPU, improving utilization when one process cannot keep it busy. Use [with-mps.sh](arrhenius/with-mps.sh), which also disables TF32.
- **TF32** trades numerical precision for speed. Source [disable-tf32.sh](arrhenius/disable-tf32.sh) to preserve full float32 precision in energy and force calculations when running without MPS.

See the [setup guide](arrhenius/README.md) for examples and configuration details.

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

## Recommended starting configurations:

| Task | Partition | Allocation per task | Default walltime |
|---|---|---|---|
| MACE MD; PiNN MD/training | `small-g` | 1 GCD, 7 physical CPU cores, 60 GB; 4 software threads | 2 days |
| CP2K labelling | `small` | 64 physical CPU cores, 128 GB; 64 MPI ranks × 1 thread | 1 hour |
| TIPS conversion/extraction and dataset preparation | `small` | 4 CPU cores, 8 GB | 1 hour |

**Billing:** one GCD is half an MI250X card. With the allocations above, `small-g` costs **0.5 GPU-hours per elapsed hour**, and CP2K on `small` costs **64 CPU-hours per elapsed hour**. Billing uses the largest resource share implied by GPUs, CPU cores and memory; larger memory requests can increase the charge. `standard`/`standard-g` bill entire nodes. Include startup and preprocessing time when budgeting. See the [LUMI billing policy](https://docs.lumi-supercomputer.eu/runjobs/lumi_env/billing/) and [partition limits](https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/partitions/).

# Installation on Berzelius Ampere

+ Use `-profile berzelius` for MACE/PiNN on A100 and CP2K on GPU or CPU nodes.

+ Clone the repository into project storage and prepare the environment file.

```bash
git clone https://github.com/Teoroo-CMC/PiNNAcLe-FT.git
cp PiNNAcLe-FT/berzelius/environment.example.sh ./berzelius-environment.sh
# Edit the account and absolute ROOT/REPO paths, then source from Bash.
source ./berzelius-environment.sh
mkdir -p "$BERZELIUS_ROOT"/{env,images,cache}
module load Java/11.0.19-bdist
```

+ Install [Nextflow](https://www.nextflow.io/docs/latest/install.html); the environment pins version 23.10.1. Prepare the CUDA environments and CP2K images in CPU compute allocations:

```bash
for kind in pinn mace cp2k-gpu cp2k-cpu; do
  srun -A "$BERZELIUS_ACCOUNT" -p berzelius-cpu -N1 -n1 -c8 \
    --mem=32G -t 01:00:00 bash "$BERZELIUS_REPO/berzelius/setup.sh" "$kind"
done
# CP2K 2025.1 uses prebuilt images; no compilation or host CP2K module is needed.
# To load the images directly instead of using setup.sh:
# apptainer pull "$BERZELIUS_CP2K_GPU_IMAGE" docker://cp2k/cp2k:2025.1_mpich_generic_cuda_P100_psmp
# apptainer pull "$BERZELIUS_CP2K_CPU_IMAGE" docker://cp2k/cp2k:2025.1_mpich_generic_psmp
nextflow -C "$BERZELIUS_REPO/nextflow.config" config -profile berzelius
```

The setup uses TensorFlow 2.15 for PiNN and MACE 0.3.15 with PyTorch 2.7.1/CUDA 12.6.
It applies this repository's TIPS modifications and refuses to overwrite existing
Python environments. To reuse an installation, set the image/environment paths
in `berzelius-environment.sh`. The CP2K CUDA image's `P100` tag was tested on A100.

## Recommended Berzelius run settings

Measured starting points for **Au(100)/NaCl, 255 atoms**. RAM is per allocation;
use a short pilot to set production walltimes.

| Task | Partition | Allocation per task | Default walltime |
|---|---|---|---|
| MACE MD; PiNN MD/training | `berzelius`, `thin` | 1 A100, 16 CPU cores, 64 GB; 4 software threads | 2 days |
| CP2K, lower allocation cost | `berzelius`, `thin` | 1 A100, 16 CPU cores, 64 GB; 1 MPI rank × 16 threads | 1 hour |
| CP2K, shorter walltime (opt-in) | `berzelius-cpu` | 64 CPU cores, 64 GB; 32 MPI ranks × 2 threads | 1 hour |
| TIPS conversion/extraction | `berzelius-cpu` | 4 CPU cores, 8 GB | 1 hour |

- **MPS:** for three independent MD or training runs, use one A100, 16 CPU cores and 64 GB, with **3 clients × 4 threads**. The [sharing helper](berzelius/with-mps-clients.sh) gave aggregate gains of 1.37× for MACE, 2.50× for PiNN MD and 2.16× for training over one client. Each client takes longer; Nextflow does not group tasks automatically.
- **CP2K:** the GPU layout took about 281–286 s per single point; CPU64 took 124 s. Select CPU64 with `--berzelius_cp2k_mode cpu --berzelius_cp2k_cores 64 --berzelius_cp2k_threads 2`. MPS remains off by default for CP2K.
- **Precision:** the wrappers disable TF32. Additional threads did not improve the tested ML workloads enough to justify larger allocations.

Run examples are in comments in [conf/berzelius.config](conf/berzelius.config);
see the [setup guide](berzelius/README.md) for MPS, CP2K data paths and validation.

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

The optional [all_labels_15000 profile](conf/all-labels-15000.config) gives all
valid labels unit energy/force weights in training and evaluation, removes the
post-label force filter, and adds 15,000 optimizer steps per retraining round
(default: 5,000):

```bash
NXF_VER=23.10.1 nextflow run main.nf -profile arrhen,all_labels_15000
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
