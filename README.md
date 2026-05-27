# gen3c-waymo-uncertainty

Uncertainty-aware novel view synthesis for autonomous driving using [GEN3C](https://github.com/nv-tlabs/GEN3C), NVIDIA Cosmos Predict, Waymo Open Dataset clips, and a sparse Gaussian Process uncertainty layer.

## Project Summary

This Track 1 project reproduces GEN3C-style camera-controlled video generation on Waymo driving scenes, then extends the reproduction with a sparse Gaussian Process uncertainty analysis. The final pipeline:

1. Converts Waymo parquet files into GEN3C's `--waymo_path` folder format.
2. Runs GEN3C rendering and diffusion on FRONT-camera driving clips.
3. Computes reconstruction-style PSNR, SSIM, MSE, MAE, and warp-mask coverage.
4. Extracts patch-level conditioning features and generated-vs-real errors.
5. Trains a sparse GP to predict patch error and uncertainty.
6. Applies the GP to a left-shift novel-view generation and saves uncertainty overlays.

## Results

The final quantitative run uses three Waymo FRONT-camera clips, 121 frames each, for 363 evaluated frames.

| Metric | Value |
|---|---:|
| PSNR mean | 23.52 dB |
| SSIM mean | 0.847 |
| MAE mean | 12.78 / 255 |
| Mean warp-mask coverage | 0.868 |

Sparse GP uncertainty model:

| Metric | Value |
|---|---:|
| Patch examples | 79,860 |
| Train / test examples | 12,000 / 8,000 |
| PCA dimensions | 8 |
| Inducing points | 256 |
| Patch-error RMSE | 0.0206 |
| Patch-error MAE | 0.0129 |
| Uncertainty-residual Spearman correlation | 0.317 |
| Top-10% high-error AUC | 0.680 |

Baseline comparison:

| Model / score | RMSE | MAE | Top-10% high-error AUC |
|---|---:|---:|---:|
| Mean error predictor | 0.0353 | 0.0258 | n/a |
| Ridge regression | 0.0294 | 0.0197 | n/a |
| Random uncertainty score | n/a | n/a | 0.501 |
| Mask uncertainty `1 - coverage` | n/a | n/a | 0.487 |
| Sparse GP | 0.0206 | 0.0129 | 0.680 |

Selected small figures are in:

```text
report/figures/
```

Large generated outputs are intentionally excluded from git and stored locally under `outputs/`.

## Repository Layout

| Path | Purpose |
|---|---|
| `cosmos_predict1/` | GEN3C / Cosmos inference code used by this project |
| `scripts/export_waymo_parquet_to_waymo_path.py` | Convert one Waymo parquet segment/camera into `--waymo_path` layout |
| `scripts/export_all_waymo_parquet_clips.py` | Batch convert all downloaded Waymo segment/camera clips |
| `scripts/compute_waymo_front_metrics.py` | Compute PSNR, SSIM, MAE, MSE, and mask coverage for generated FRONT clips |
| `scripts/extract_waymo_gp_patch_dataset.py` | Build patch-level GP feature/error dataset |
| `scripts/train_sparse_gp_patch_uncertainty.py` | Train sparse GP and save reusable model/preprocessing artifacts |
| `scripts/evaluate_gp_uncertainty_baselines.py` | Compare sparse GP against mean, ridge, mask-only, and random baselines |
| `scripts/predict_gp_uncertainty_maps.py` | Generate GP uncertainty maps and overlays for a generated clip |
| `report/` | Small selected figures used for reporting/presentation |
| `Data/` | Local Waymo parquet files; ignored by git |
| `waymo_preprocessed/` | Converted `.npy` clips; ignored by git |
| `outputs/` | Generated videos, tensors, metrics, GP artifacts; ignored by git |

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

For this project:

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

If the environment already exists:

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

## Reproducing The Pipeline

### 1. Prepare Waymo Clips

Convert all downloaded segment/camera clips:

```bash
CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python scripts/export_all_waymo_parquet_clips.py \
  --data-dir Data \
  --output-root waymo_preprocessed \
  --num-frames 121 \
  --overwrite
```

Convert one segment/camera:

```bash
CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python scripts/export_waymo_parquet_to_waymo_path.py \
  --data-dir Data \
  --output-root waymo_preprocessed \
  --camera 1 \
  --num-frames 121 \
  --overwrite
```

The exporter writes `.npy` files incrementally to reduce memory use.

### 2. Run GEN3C Rendering And Diffusion

For the initial smoke test and full reconstruction-style run, use the project helper scripts:

```bash
bash scripts/run_waymo_front_smoke.sh <segment_id> <gpu_id> 10
bash scripts/run_waymo_front_diffusion_from_rendered.sh <segment_id> <gpu_id> 35
```

These scripts create:

```text
outputs/waymo_front_3clips/<segment>/
  anchor/
  rendered/
  generated/
  logs/
```

For the novel-view example, render a left-shift target trajectory and run `diffusion_only.py` from the rendered tensors. The generated demo video is:

```text
outputs/waymo_front_3clips/10203656353524179475_7625_000_7645_000/novel_left/front_novel_left_steps35.mp4
```

### 3. Compute Reconstruction Metrics

```bash
python scripts/compute_waymo_front_metrics.py \
  --generated-name front_steps35.npy \
  --output-dir outputs/waymo_front_3clips/metrics
```

Outputs:

```text
outputs/waymo_front_3clips/metrics/frame_metrics.csv
outputs/waymo_front_3clips/metrics/summary_by_segment.csv
outputs/waymo_front_3clips/metrics/summary_overall.json
outputs/waymo_front_3clips/metrics/metrics_timeseries.png
```

### 4. Extract GP Patch Dataset

```bash
python scripts/extract_waymo_gp_patch_dataset.py \
  --generated-name front_steps35.npy \
  --output-dir outputs/waymo_front_3clips/gp_data \
  --patch-size 32 \
  --stride 64
```

Outputs:

```text
outputs/waymo_front_3clips/gp_data/patch_ps32_stride64_front_steps35.npz
outputs/waymo_front_3clips/gp_data/patch_ps32_stride64_front_steps35_metadata.csv
outputs/waymo_front_3clips/gp_data/patch_ps32_stride64_front_steps35_summary.json
```

### 5. Train Sparse GP

```bash
python scripts/train_sparse_gp_patch_uncertainty.py \
  --device cuda \
  --iters 120 \
  --train-size 12000 \
  --test-size 8000 \
  --batch-size 1024
```

Outputs:

```text
outputs/waymo_front_3clips/gp_results/sparse_gp_metrics.json
outputs/waymo_front_3clips/gp_results/sparse_gp_predictions.csv
outputs/waymo_front_3clips/gp_results/sparse_gp_diagnostics.png
outputs/waymo_front_3clips/gp_results/sparse_gp_model.pt
outputs/waymo_front_3clips/gp_results/sparse_gp_preprocess.pkl
```

### 6. Evaluate Baselines

```bash
python scripts/evaluate_gp_uncertainty_baselines.py
```

Output:

```text
outputs/waymo_front_3clips/gp_results/baseline_metrics.json
```

### 7. Predict Novel-View Uncertainty Maps

```bash
python scripts/predict_gp_uncertainty_maps.py --device cuda
```

Outputs:

```text
outputs/waymo_front_3clips/10203656353524179475_7625_000_7645_000/novel_left/gp_uncertainty/
  uncertainty_contact_sheet.jpg
  frame_000_uncertainty_overlay.jpg
  frame_*_pred_mae.npy
  frame_*_pred_std.npy
  patch_uncertainty_predictions.csv
  uncertainty_summary.json
```

## Storage And Git Notes

Large generated or local-only data is ignored:

- `Data/`
- `waymo_preprocessed*/`
- `checkpoints/`
- `outputs/`
- `logs/`
- `*.pt`, `*.pth`, `*.ckpt`

Do not commit Waymo data, checkpoints, generated videos, rendered tensors, GP checkpoints, or full output folders to GitHub. Commit only code, documentation, report source, and small selected report figures.

## Attribution

This project builds on [GEN3C](https://github.com/nv-tlabs/GEN3C), NVIDIA Cosmos Predict, the Waymo Open Dataset, GPyTorch, and standard image-quality metrics from scikit-image. GEN3C source files retain their original license headers. See `LICENSE` and `ATTRIBUTIONS.md` for licensing and attribution details.
