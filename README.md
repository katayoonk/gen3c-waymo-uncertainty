# gen3c-waymo-uncertainty

Uncertainty-aware novel view synthesis for autonomous driving using [GEN3C](https://github.com/nv-tlabs/GEN3C) and Waymo Open Dataset clips.

This project reproduces GEN3C-style camera-controlled video generation on Waymo driving scenes, then studies whether uncertainty estimates can identify hallucinated or geometrically unreliable regions. The first uncertainty prototype will use features from GEN3C conditioning/cache tensors with dimensionality reduction and a sparse Gaussian Process.

## Project Goals

- Prepare Waymo Open Dataset parquet clips for GEN3C inference.
- Run GEN3C on selected Waymo driving clips, starting with the FRONT camera from three segments.
- Evaluate generated views with image and geometry-oriented metrics.
- Build a Gaussian Process uncertainty module and test whether uncertainty correlates with reconstruction or geometric error.

## Current Status

Completed:

- Created a clean project repo separate from the earlier GEN3C experiment folder.
- Added Waymo parquet exporters for this repo's `--waymo_path` input format.
- Prepared all downloaded Waymo clips:
  - `3` Waymo segments
  - `5` cameras per segment
  - `15` single-camera clips total
  - `121` frames per exported clip
  - output resolution `704x1280`

Prepared data is generated locally under:

```text
waymo_preprocessed/<segment>/<camera>/
```

These generated folders are intentionally ignored by git.

## Repository Layout

| Path | Purpose |
|---|---|
| `cosmos_predict1/` | GEN3C / Cosmos inference code used by this project |
| `scripts/export_waymo_parquet_to_waymo_path.py` | Convert one Waymo parquet segment/camera into `--waymo_path` layout |
| `scripts/export_all_waymo_parquet_clips.py` | Batch convert all downloaded Waymo segment/camera clips |
| `Data/` | Local Waymo parquet files; ignored by git |
| `waymo_preprocessed/` | Local converted clips; ignored by git |
| `report/` | Project report materials |
| `project_proposal-v1.pdf` | Original course project proposal |

## Data Format

GEN3C's `--waymo_path` branch expects one camera per folder:

```text
<clip>/
  videos/<CAMERA>.npy      # [T, H, W, 3] uint8 BGR
  poses/<CAMERA>.npy       # [T, 4, 4] float32 world-to-camera
  intrinsics/<CAMERA>.npy  # [3, 3] float32
  masks/<CAMERA>.npy       # [T, H, W] uint8
  metadata.json
```

For the prepared clips:

```text
T = 121
H = 704
W = 1280
```

## Setup

Create and activate the GEN3C/Cosmos environment:

```bash
conda env create --file cosmos-predict1.yaml
conda activate cosmos-predict1
pip install -r requirements.txt
```

If the environment already exists, activate it and install any missing project dependencies:

```bash
conda activate cosmos-predict1
pip install -r requirements.txt
```

Download GEN3C checkpoints after logging into Hugging Face:

```bash
huggingface-cli login
CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python scripts/download_gen3c_checkpoints.py --checkpoint_dir checkpoints
```

See `INSTALL.md` for lower-level GEN3C dependency notes.

## Preparing Waymo Clips

Convert one segment/camera:

```bash
CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python scripts/export_waymo_parquet_to_waymo_path.py \
  --data-dir Data \
  --output-root waymo_preprocessed \
  --camera 1 \
  --num-frames 121 \
  --overwrite
```

Convert all downloaded segment/camera clips:

```bash
CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python scripts/export_all_waymo_parquet_clips.py \
  --data-dir Data \
  --output-root waymo_preprocessed \
  --num-frames 121 \
  --overwrite
```

The converter writes `.npy` files incrementally to reduce memory usage on CPU-only or low-memory instances.

## Planned Inference Workflow

Use an A100/H100-class GPU for GEN3C inference.

1. Pick the three FRONT-camera clips:

```text
waymo_preprocessed/10203656353524179475_7625_000_7645_000/FRONT
waymo_preprocessed/1024360143612057520_3580_000_3600_000/FRONT
waymo_preprocessed/10247954040621004675_2180_000_2200_000/FRONT
```

2. Run the rendering stage to produce GEN3C conditioning tensors:

```text
rendered_warp_images.pt
rendered_warp_masks.pt
```

3. Run `cosmos_predict1/diffusion/inference/diffusion_only.py` using those tensors to generate novel-view videos.

4. Save outputs, logs, rendered tensors, and run metadata under `outputs/`.

## Metrics Plan

Initial metrics will run mostly on CPU:

- PSNR / SSIM for frame-level reconstruction where a target frame is available.
- Mask coverage and warp validity statistics from rendered conditioning tensors.
- Depth or geometry error where LiDAR/depth supervision can be aligned.
- For the GP phase: uncertainty-error correlation, AUC, and calibration-style binning.

## GP Uncertainty Plan

The first Gaussian Process prototype will use a small, CPU-friendly setup:

- Extract features from rendered conditioning tensors or GEN3C intermediate/cache outputs.
- Sample patch-level examples rather than every pixel.
- Reduce features using PCA.
- Fit a sparse GP with a limited number of inducing points.
- Compare predicted uncertainty against image or geometric error.

This keeps the GP work feasible on the cheaper CPU instance after GPU inference outputs have been saved.

## Git / Storage Notes

Large generated or local-only data is ignored:

- `Data/`
- `waymo_preprocessed*/`
- `checkpoints/`
- `outputs/`
- `logs/`
- `*.pt`, `*.pth`, `*.ckpt`

Do not commit Waymo data, checkpoints, generated videos, or rendered tensors to GitHub.

## Attribution

This project builds on [GEN3C](https://github.com/nv-tlabs/GEN3C) and NVIDIA Cosmos Predict. GEN3C source files retain their original license headers. See `LICENSE` and `ATTRIBUTIONS.md` for licensing and attribution details.
