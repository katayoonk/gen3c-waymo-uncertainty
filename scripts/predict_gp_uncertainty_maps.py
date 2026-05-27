#!/usr/bin/env python3
"""Predict GP patch uncertainty maps for generated GEN3C clips."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import cv2
import gpytorch
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from train_sparse_gp_patch_uncertainty import SparsePatchGP


DEFAULT_SEGMENT = "10203656353524179475_7625_000_7645_000"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segment", default=DEFAULT_SEGMENT)
    parser.add_argument(
        "--rendered-dir",
        type=Path,
        default=Path(f"outputs/waymo_front_3clips/{DEFAULT_SEGMENT}/novel_left"),
        help="Directory containing rendered_warp_images.pt and rendered_warp_masks.pt.",
    )
    parser.add_argument(
        "--generated-video",
        type=Path,
        default=Path(f"outputs/waymo_front_3clips/{DEFAULT_SEGMENT}/novel_left/front_novel_left_steps35.npy"),
        help="Generated RGB video .npy used as the visualization background.",
    )
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/waymo_front_3clips/gp_results"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(f"outputs/waymo_front_3clips/{DEFAULT_SEGMENT}/novel_left/gp_uncertainty"),
    )
    parser.add_argument("--patch-size", type=int, default=32)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--frames", nargs="*", type=int, default=[0, 20, 40, 60, 80, 100, 120])
    return parser.parse_args()


def patch_grid(height: int, width: int, patch_size: int, stride: int) -> tuple[list[int], list[int]]:
    ys = list(range(0, height - patch_size + 1, stride))
    xs = list(range(0, width - patch_size + 1, stride))
    return ys, xs


def load_model(args: argparse.Namespace):
    checkpoint = torch.load(args.model_dir / "sparse_gp_model.pt", map_location="cpu", weights_only=False)
    with (args.model_dir / "sparse_gp_preprocess.pkl").open("rb") as f:
        preprocess = pickle.load(f)

    model = SparsePatchGP(checkpoint["inducing_points"])
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    model.load_state_dict(checkpoint["model_state_dict"])
    likelihood.load_state_dict(checkpoint["likelihood_state_dict"])

    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    likelihood = likelihood.to(device).eval()
    return model, likelihood, preprocess["scaler"], preprocess["pca"], checkpoint, device


def build_frame_features(render_chw: np.ndarray, mask: np.ndarray, frame_idx: int, frame_count: int, patch_size: int, stride: int):
    height, width = mask.shape
    ys, xs = patch_grid(height, width, patch_size, stride)
    render = np.moveaxis(render_chw.astype(np.float32), 0, -1)
    render = (render + 1.0) * 0.5

    features = []
    rows = []
    frame_norm = frame_idx / max(frame_count - 1, 1)
    for grid_y, y0 in enumerate(ys):
        for grid_x, x0 in enumerate(xs):
            y1 = y0 + patch_size
            x1 = x0 + patch_size
            render_patch = render[y0:y1, x0:x1]
            mask_patch = mask[y0:y1, x0:x1]
            render_mean = render_patch.mean(axis=(0, 1))
            render_std = render_patch.std(axis=(0, 1))
            mask_coverage = float(mask_patch.mean())
            x_norm = (x0 + x1) / (2.0 * width)
            y_norm = (y0 + y1) / (2.0 * height)
            features.append(
                [
                    frame_norm,
                    x_norm,
                    y_norm,
                    float(render_mean[0]),
                    float(render_mean[1]),
                    float(render_mean[2]),
                    float(render_std[0]),
                    float(render_std[1]),
                    float(render_std[2]),
                    mask_coverage,
                ]
            )
            rows.append({"frame": frame_idx, "grid_x": grid_x, "grid_y": grid_y, "x0": x0, "y0": y0, "x1": x1, "y1": y1})
    return np.asarray(features, dtype=np.float32), rows, (len(ys), len(xs))


def predict_patches(args: argparse.Namespace, model, likelihood, scaler, pca, checkpoint: dict, device, features: np.ndarray):
    x = scaler.transform(features)
    x = pca.transform(x).astype(np.float32)
    x_t = torch.from_numpy(x).to(device)
    means = []
    variances = []
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        for start in range(0, x_t.shape[0], args.batch_size):
            pred = likelihood(model(x_t[start : start + args.batch_size]))
            means.append(pred.mean.cpu().numpy())
            variances.append(pred.variance.cpu().numpy())
    mean = np.concatenate(means) * float(checkpoint["y_std"]) + float(checkpoint["y_mean"])
    var = np.concatenate(variances) * (float(checkpoint["y_std"]) ** 2)
    std = np.sqrt(np.maximum(var, 1e-12))
    return mean.astype(np.float32), std.astype(np.float32)


def grid_to_full_map(values: np.ndarray, grid_shape: tuple[int, int], height: int, width: int) -> np.ndarray:
    grid = values.reshape(grid_shape)
    return cv2.resize(grid, (width, height), interpolation=cv2.INTER_CUBIC)


def normalize_map(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if hi <= lo:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def color_overlay(rgb_frame: np.ndarray, norm_map: np.ndarray) -> np.ndarray:
    heat_bgr = cv2.applyColorMap((norm_map * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
    frame_bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
    return cv2.addWeighted(frame_bgr, 0.62, heat_bgr, 0.38, 0)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model, likelihood, scaler, pca, checkpoint, device = load_model(args)
    rendered = torch.load(args.rendered_dir / "rendered_warp_images.pt", map_location="cpu").numpy()[0, :, 0]
    masks = torch.load(args.rendered_dir / "rendered_warp_masks.pt", map_location="cpu").numpy()[0, :, 0, 0]
    generated = np.load(args.generated_video, mmap_mode="r")
    frame_count = min(rendered.shape[0], masks.shape[0], generated.shape[0])
    height, width = masks.shape[1:3]

    all_rows = []
    frame_outputs = []
    selected_frames = [frame for frame in args.frames if 0 <= frame < frame_count]
    for frame_idx in tqdm(selected_frames, desc="Predicting uncertainty maps"):
        features, rows, grid_shape = build_frame_features(
            rendered[frame_idx],
            masks[frame_idx],
            frame_idx,
            frame_count,
            args.patch_size,
            args.stride,
        )
        pred_mean, pred_std = predict_patches(args, model, likelihood, scaler, pca, checkpoint, device, features)
        for row, mean, std in zip(rows, pred_mean, pred_std):
            row.update({"pred_patch_mae": float(mean), "pred_uncertainty_std": float(std)})
        all_rows.extend(rows)
        mean_map = grid_to_full_map(pred_mean, grid_shape, height, width)
        std_map = grid_to_full_map(pred_std, grid_shape, height, width)
        frame_outputs.append((frame_idx, mean_map, std_map))

    all_std = np.concatenate([std_map.reshape(-1) for _, _, std_map in frame_outputs])
    std_lo = float(np.percentile(all_std, 2))
    std_hi = float(np.percentile(all_std, 98))
    pd.DataFrame(all_rows).to_csv(args.output_dir / "patch_uncertainty_predictions.csv", index=False)

    panels = []
    summary = {"segment": args.segment, "frames": selected_frames, "std_percentile_2": std_lo, "std_percentile_98": std_hi}
    for frame_idx, mean_map, std_map in frame_outputs:
        np.save(args.output_dir / f"frame_{frame_idx:03d}_pred_mae.npy", mean_map.astype(np.float32))
        np.save(args.output_dir / f"frame_{frame_idx:03d}_pred_std.npy", std_map.astype(np.float32))

        rgb = np.asarray(generated[frame_idx])
        norm_std = normalize_map(std_map, std_lo, std_hi)
        overlay = color_overlay(rgb, norm_std)
        overlay_small = cv2.resize(overlay, (320, 176), interpolation=cv2.INTER_AREA)
        cv2.putText(overlay_small, f"uncertainty f{frame_idx}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imwrite(str(args.output_dir / f"frame_{frame_idx:03d}_uncertainty_overlay.jpg"), overlay)
        panels.append(overlay_small)

    if panels:
        while len(panels) % 4 != 0:
            panels.append(np.zeros_like(panels[0]))
        rows = [np.hstack(panels[start : start + 4]) for start in range(0, len(panels), 4)]
        cv2.imwrite(str(args.output_dir / "uncertainty_contact_sheet.jpg"), np.vstack(rows))

    with (args.output_dir / "uncertainty_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved uncertainty maps to {args.output_dir}")


if __name__ == "__main__":
    main()
