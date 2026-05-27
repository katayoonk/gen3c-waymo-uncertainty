#!/usr/bin/env python3
"""Extract patch-level features/errors for the GP uncertainty prototype.

Features are computed only from conditioning information available before
generation: rendered warp image statistics, mask coverage, frame index, and
patch location. Targets are generated-vs-real RGB patch errors.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


DEFAULT_SEGMENTS = [
    "10203656353524179475_7625_000_7645_000",
    "1024360143612057520_3580_000_3600_000",
    "10247954040621004675_2180_000_2200_000",
]


FEATURE_COLUMNS = [
    "frame_norm",
    "x_norm",
    "y_norm",
    "render_mean_r",
    "render_mean_g",
    "render_mean_b",
    "render_std_r",
    "render_std_g",
    "render_std_b",
    "mask_coverage",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments", nargs="*", default=DEFAULT_SEGMENTS)
    parser.add_argument("--data-root", type=Path, default=Path("waymo_preprocessed"))
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs/waymo_front_3clips"))
    parser.add_argument("--generated-name", default="front_steps35.npy")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/waymo_front_3clips/gp_data"))
    parser.add_argument("--patch-size", type=int, default=32)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--camera", default="FRONT")
    return parser.parse_args()


def patch_slices(height: int, width: int, patch_size: int, stride: int):
    for y in range(0, height - patch_size + 1, stride):
        for x in range(0, width - patch_size + 1, stride):
            yield y, x, y + patch_size, x + patch_size


def extract_segment(args: argparse.Namespace, segment: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    real_path = args.data_root / segment / args.camera / "videos" / f"{args.camera}.npy"
    gen_path = args.outputs_root / segment / "generated" / args.generated_name
    rendered_path = args.outputs_root / segment / "rendered" / "rendered_warp_images.pt"
    masks_path = args.outputs_root / segment / "rendered" / "rendered_warp_masks.pt"
    for path in [real_path, gen_path, rendered_path, masks_path]:
        if not path.exists():
            raise FileNotFoundError(path)

    real_bgr = np.load(real_path, mmap_mode="r")
    gen_rgb = np.load(gen_path, mmap_mode="r")
    rendered = torch.load(rendered_path, map_location="cpu").numpy()[0, :, 0]  # [T, 3, H, W], [-1, 1]
    masks = torch.load(masks_path, map_location="cpu").numpy()[0, :, 0, 0]  # [T, H, W]

    frame_count = min(real_bgr.shape[0], gen_rgb.shape[0], rendered.shape[0], masks.shape[0])
    height, width = real_bgr.shape[1:3]

    features: list[list[float]] = []
    targets: list[float] = []
    meta_rows: list[dict] = []
    slices = list(patch_slices(height, width, args.patch_size, args.stride))

    for frame_idx in tqdm(range(frame_count), desc=f"Patch data {segment}"):
        real_rgb = real_bgr[frame_idx][..., ::-1].astype(np.float32) / 255.0
        gen = gen_rgb[frame_idx].astype(np.float32) / 255.0
        # Rendered conditioning is RGB CHW in [-1, 1]. Convert to HWC [0, 1].
        render = np.moveaxis(rendered[frame_idx], 0, -1).astype(np.float32)
        render = (render + 1.0) * 0.5
        mask = masks[frame_idx].astype(np.float32)

        frame_norm = frame_idx / max(frame_count - 1, 1)
        for y0, x0, y1, x1 in slices:
            render_patch = render[y0:y1, x0:x1]
            mask_patch = mask[y0:y1, x0:x1]
            err_patch = np.abs(gen[y0:y1, x0:x1] - real_rgb[y0:y1, x0:x1])
            target_mae = float(err_patch.mean())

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
            targets.append(target_mae)
            meta_rows.append(
                {
                    "segment": segment,
                    "frame": frame_idx,
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                    "target_mae": target_mae,
                    "mask_coverage": mask_coverage,
                }
            )

    return np.asarray(features, dtype=np.float32), np.asarray(targets, dtype=np.float32), pd.DataFrame(meta_rows)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_x = []
    all_y = []
    all_meta = []
    for segment in args.segments:
        x, y, meta = extract_segment(args, segment)
        all_x.append(x)
        all_y.append(y)
        all_meta.append(meta)

    x_all = np.concatenate(all_x, axis=0)
    y_all = np.concatenate(all_y, axis=0)
    meta_all = pd.concat(all_meta, ignore_index=True)

    stem = f"patch_ps{args.patch_size}_stride{args.stride}_{Path(args.generated_name).stem}"
    np.savez_compressed(
        args.output_dir / f"{stem}.npz",
        x=x_all,
        y=y_all,
        feature_columns=np.asarray(FEATURE_COLUMNS),
    )
    meta_all.to_csv(args.output_dir / f"{stem}_metadata.csv", index=False)

    summary = {
        "rows": int(len(y_all)),
        "features": FEATURE_COLUMNS,
        "target": "patch_mean_absolute_error_rgb_0_to_1",
        "target_mean": float(y_all.mean()),
        "target_std": float(y_all.std()),
        "target_p50": float(np.percentile(y_all, 50)),
        "target_p90": float(np.percentile(y_all, 90)),
        "target_p95": float(np.percentile(y_all, 95)),
        "patch_size": args.patch_size,
        "stride": args.stride,
        "generated_name": args.generated_name,
        "segments": args.segments,
    }
    with (args.output_dir / f"{stem}_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved GP patch dataset to {args.output_dir / f'{stem}.npz'}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
