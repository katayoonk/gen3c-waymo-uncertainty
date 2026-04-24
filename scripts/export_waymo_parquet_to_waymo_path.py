#!/usr/bin/env python3
"""Export Waymo v2 parquet segments into this repo's --waymo_path layout.

The GEN3C helper expects a single-camera folder containing:
  videos/<camera>.npy      [T, H, W, 3] uint8 BGR
  poses/<camera>.npy       [T, 4, 4] float32 world-to-camera
  intrinsics/<camera>.npy  [3, 3] float32
  masks/<camera>.npy       [T, H, W] uint8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm


CAMERA_NAMES = {
    1: "FRONT",
    2: "FRONT_LEFT",
    3: "FRONT_RIGHT",
    4: "SIDE_LEFT",
    5: "SIDE_RIGHT",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("Data"), help="Directory with Waymo parquet files.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("waymo_preprocessed"),
        help="Root directory for exported --waymo_path clips.",
    )
    parser.add_argument(
        "--segment",
        type=str,
        default=None,
        help="Segment suffix, e.g. 10203656353524179475_7625_000_7645_000. Defaults to first segment.",
    )
    parser.add_argument("--camera", type=int, default=1, choices=sorted(CAMERA_NAMES), help="Waymo camera id.")
    parser.add_argument("--start-frame", type=int, default=0, help="Starting frame index within the selected camera.")
    parser.add_argument("--num-frames", type=int, default=121, help="Number of frames to export.")
    parser.add_argument("--height", type=int, default=704, help="Output video height.")
    parser.add_argument("--width", type=int, default=1280, help="Output video width.")
    parser.add_argument(
        "--pose-mode",
        choices=["invert_camera_pose", "as_is"],
        default="invert_camera_pose",
        help="Camera image pose is treated as camera-to-world by default, then inverted to world-to-camera.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing output clip directory.")
    return parser.parse_args()


def discover_segment(data_dir: Path, segment: str | None) -> str:
    if segment:
        return segment
    image_files = sorted(data_dir.glob("validation_camera_image_*.parquet"))
    if not image_files:
        raise FileNotFoundError(f"No validation_camera_image_*.parquet files found in {data_dir}")
    return image_files[0].stem.removeprefix("validation_camera_image_")


def segment_file(data_dir: Path, component: str, segment: str) -> Path:
    path = data_dir / f"validation_{component}_{segment}.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def load_intrinsics(calibration_path: Path, camera: int, out_height: int, out_width: int) -> tuple[np.ndarray, dict]:
    rows = pq.read_table(calibration_path).to_pylist()
    row = next((item for item in rows if item["key.camera_name"] == camera), None)
    if row is None:
        raise ValueError(f"Camera {camera} not found in {calibration_path}")

    src_width = int(row["[CameraCalibrationComponent].width"])
    src_height = int(row["[CameraCalibrationComponent].height"])
    scale_x = out_width / src_width
    scale_y = out_height / src_height

    k = np.array(
        [
            [row["[CameraCalibrationComponent].intrinsic.f_u"] * scale_x, 0.0, row["[CameraCalibrationComponent].intrinsic.c_u"] * scale_x],
            [0.0, row["[CameraCalibrationComponent].intrinsic.f_v"] * scale_y, row["[CameraCalibrationComponent].intrinsic.c_v"] * scale_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    metadata = {
        "source_width": src_width,
        "source_height": src_height,
        "output_width": out_width,
        "output_height": out_height,
        "camera_extrinsic_transform": row["[CameraCalibrationComponent].extrinsic.transform"],
    }
    return k, metadata


def iter_selected_camera_rows(image_path: Path, camera: int, start_frame: int, num_frames: int):
    columns = [
        "key.camera_name",
        "key.frame_timestamp_micros",
        "[CameraImageComponent].image",
        "[CameraImageComponent].pose.transform",
    ]
    camera_frame_idx = 0
    yielded = 0
    parquet_file = pq.ParquetFile(image_path)
    for batch in parquet_file.iter_batches(batch_size=32, columns=columns):
        for row in batch.to_pylist():
            if row["key.camera_name"] != camera:
                continue
            if camera_frame_idx >= start_frame:
                yield row
                yielded += 1
                if yielded == num_frames:
                    return
            camera_frame_idx += 1


def decode_and_resize(image_bytes: bytes, height: int, width: int) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Failed to decode JPEG image bytes")
    if image.shape[:2] != (height, width):
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return image


def transform_to_w2c(transform_values: list[float], pose_mode: str) -> np.ndarray:
    transform = np.asarray(transform_values, dtype=np.float64).reshape(4, 4)
    if pose_mode == "invert_camera_pose":
        transform = np.linalg.inv(transform)
    return transform.astype(np.float32)


def main() -> None:
    args = parse_args()
    segment = discover_segment(args.data_dir, args.segment)
    camera_label = CAMERA_NAMES[args.camera]

    image_path = segment_file(args.data_dir, "camera_image", segment)
    calibration_path = segment_file(args.data_dir, "camera_calibration", segment)

    clip_dir = args.output_root / segment / camera_label
    if clip_dir.exists() and not args.overwrite:
        raise FileExistsError(f"{clip_dir} already exists. Pass --overwrite to replace files.")
    for subdir in ["videos", "poses", "intrinsics", "masks"]:
        (clip_dir / subdir).mkdir(parents=True, exist_ok=True)

    intrinsics, calibration_metadata = load_intrinsics(calibration_path, args.camera, args.height, args.width)
    video_path = clip_dir / "videos" / f"{camera_label}.npy"
    poses_path = clip_dir / "poses" / f"{camera_label}.npy"
    masks_path = clip_dir / "masks" / f"{camera_label}.npy"
    intrinsics_path = clip_dir / "intrinsics" / f"{camera_label}.npy"

    videos = np.lib.format.open_memmap(video_path, mode="w+", dtype=np.uint8, shape=(args.num_frames, args.height, args.width, 3))
    poses = np.lib.format.open_memmap(poses_path, mode="w+", dtype=np.float32, shape=(args.num_frames, 4, 4))
    masks = np.lib.format.open_memmap(masks_path, mode="w+", dtype=np.uint8, shape=(args.num_frames, args.height, args.width))
    masks[:] = 1
    timestamps: list[int] = []

    rows = iter_selected_camera_rows(image_path, args.camera, args.start_frame, args.num_frames)
    frame_count = 0
    for idx, row in enumerate(tqdm(rows, total=args.num_frames, desc=f"Exporting {segment} {camera_label}")):
        videos[idx] = decode_and_resize(row["[CameraImageComponent].image"], args.height, args.width)
        poses[idx] = transform_to_w2c(row["[CameraImageComponent].pose.transform"], args.pose_mode)
        timestamps.append(int(row["key.frame_timestamp_micros"]))
        frame_count += 1

    if frame_count != args.num_frames:
        raise ValueError(f"Requested {args.num_frames} frames from {args.start_frame}, but only found {frame_count}")

    videos.flush()
    poses.flush()
    masks.flush()
    np.save(intrinsics_path, intrinsics)

    metadata = {
        "segment": segment,
        "camera_id": args.camera,
        "camera_label": camera_label,
        "start_frame": args.start_frame,
        "num_frames": args.num_frames,
        "pose_mode": args.pose_mode,
        "timestamps_micros": timestamps,
        **calibration_metadata,
    }
    with (clip_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Exported --waymo_path clip: {clip_dir}")


if __name__ == "__main__":
    main()
