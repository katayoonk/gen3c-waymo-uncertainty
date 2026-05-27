#!/usr/bin/env python3
"""Compute image reconstruction metrics for generated Waymo FRONT clips."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm


DEFAULT_SEGMENTS = [
    "10203656353524179475_7625_000_7645_000",
    "1024360143612057520_3580_000_3600_000",
    "10247954040621004675_2180_000_2200_000",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments", nargs="*", default=DEFAULT_SEGMENTS)
    parser.add_argument("--data-root", type=Path, default=Path("waymo_preprocessed"))
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs/waymo_front_3clips"))
    parser.add_argument("--generated-name", default="front_steps35.npy")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/waymo_front_3clips/metrics"))
    parser.add_argument("--metric-width", type=int, default=320, help="Resize width for PSNR/SSIM speed.")
    parser.add_argument("--metric-height", type=int, default=176, help="Resize height for PSNR/SSIM speed.")
    parser.add_argument("--camera", default="FRONT")
    return parser.parse_args()


def resize_rgb(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def load_mask_coverage(outputs_root: Path, segment: str) -> np.ndarray | None:
    mask_path = outputs_root / segment / "rendered" / "rendered_warp_masks.pt"
    if not mask_path.exists():
        return None
    import torch

    masks = torch.load(mask_path, map_location="cpu").numpy()
    # Expected [1, T, 1, 1, H, W].
    masks = masks[0, :, 0, 0]
    return masks.mean(axis=(1, 2))


def make_error_contact_sheet(
    real_rgb: np.ndarray,
    gen_rgb: np.ndarray,
    output_path: Path,
    metric_width: int,
    metric_height: int,
    num_frames: int = 6,
) -> None:
    indices = np.linspace(0, real_rgb.shape[0] - 1, num_frames).astype(int)
    panels = []
    for idx in indices:
        real_small = resize_rgb(real_rgb[idx], metric_width, metric_height)
        gen_small = resize_rgb(gen_rgb[idx], metric_width, metric_height)
        err = np.abs(gen_small.astype(np.float32) - real_small.astype(np.float32)).mean(axis=2)
        err_norm = np.clip(err / max(float(np.percentile(err, 95)), 1.0), 0, 1)
        err_color = cv2.applyColorMap((err_norm * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
        err_color = cv2.cvtColor(err_color, cv2.COLOR_BGR2RGB)
        for image, label in [(real_small, f"real f{idx}"), (gen_small, f"gen f{idx}"), (err_color, f"err f{idx}")]:
            image = image.copy()
            cv2.putText(image, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            panels.append(image)

    rows = []
    for start in range(0, len(panels), 3):
        rows.append(np.hstack(panels[start : start + 3]))
    sheet = np.vstack(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def compute_segment_metrics(args: argparse.Namespace, segment: str) -> pd.DataFrame:
    real_path = args.data_root / segment / args.camera / "videos" / f"{args.camera}.npy"
    gen_path = args.outputs_root / segment / "generated" / args.generated_name
    if not real_path.exists():
        raise FileNotFoundError(real_path)
    if not gen_path.exists():
        raise FileNotFoundError(gen_path)

    real_bgr = np.load(real_path, mmap_mode="r")
    gen_rgb = np.load(gen_path, mmap_mode="r")
    frame_count = min(real_bgr.shape[0], gen_rgb.shape[0])
    mask_coverage = load_mask_coverage(args.outputs_root, segment)

    rows = []
    for frame_idx in tqdm(range(frame_count), desc=f"Metrics {segment}"):
        real_rgb = real_bgr[frame_idx][..., ::-1]
        gen_frame = gen_rgb[frame_idx]
        real_small = resize_rgb(real_rgb, args.metric_width, args.metric_height)
        gen_small = resize_rgb(gen_frame, args.metric_width, args.metric_height)

        diff = gen_small.astype(np.float32) - real_small.astype(np.float32)
        mse = float(np.mean(diff**2))
        mae = float(np.mean(np.abs(diff)))
        psnr = float(peak_signal_noise_ratio(real_small, gen_small, data_range=255))
        ssim = float(structural_similarity(real_small, gen_small, channel_axis=2, data_range=255))
        coverage = float(mask_coverage[frame_idx]) if mask_coverage is not None else np.nan
        rows.append(
            {
                "segment": segment,
                "frame": frame_idx,
                "mse": mse,
                "mae": mae,
                "psnr": psnr,
                "ssim": ssim,
                "warp_mask_coverage": coverage,
            }
        )

    # Build a qualitative error sheet at metric resolution.
    real_rgb_subset = np.asarray(real_bgr[:frame_count][..., ::-1])
    gen_rgb_subset = np.asarray(gen_rgb[:frame_count])
    make_error_contact_sheet(
        real_rgb_subset,
        gen_rgb_subset,
        args.output_dir / f"{segment}_error_contact_sheet.jpg",
        args.metric_width,
        args.metric_height,
    )
    return pd.DataFrame(rows)


def save_summary(df: pd.DataFrame, output_dir: Path) -> None:
    summary = (
        df.groupby("segment")
        .agg(
            frames=("frame", "count"),
            mse_mean=("mse", "mean"),
            mae_mean=("mae", "mean"),
            psnr_mean=("psnr", "mean"),
            psnr_std=("psnr", "std"),
            ssim_mean=("ssim", "mean"),
            ssim_std=("ssim", "std"),
            warp_mask_coverage_mean=("warp_mask_coverage", "mean"),
        )
        .reset_index()
    )
    overall = {
        "frames": int(len(df)),
        "mse_mean": float(df["mse"].mean()),
        "mae_mean": float(df["mae"].mean()),
        "psnr_mean": float(df["psnr"].mean()),
        "psnr_std": float(df["psnr"].std()),
        "ssim_mean": float(df["ssim"].mean()),
        "ssim_std": float(df["ssim"].std()),
        "warp_mask_coverage_mean": float(df["warp_mask_coverage"].mean()),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "summary_by_segment.csv", index=False)
    with (output_dir / "summary_overall.json").open("w", encoding="utf-8") as f:
        json.dump(overall, f, indent=2)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for segment, group in df.groupby("segment"):
        axes[0].plot(group["frame"], group["psnr"], label=segment[:8])
        axes[1].plot(group["frame"], group["ssim"], label=segment[:8])
    axes[0].set_ylabel("PSNR")
    axes[1].set_ylabel("SSIM")
    axes[1].set_xlabel("Frame")
    axes[0].grid(True, alpha=0.3)
    axes[1].grid(True, alpha=0.3)
    axes[0].legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "metrics_timeseries.png", dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frames = [compute_segment_metrics(args, segment) for segment in args.segments]
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(args.output_dir / "frame_metrics.csv", index=False)
    save_summary(df, args.output_dir)
    print(f"Saved metrics to {args.output_dir}")


if __name__ == "__main__":
    main()
