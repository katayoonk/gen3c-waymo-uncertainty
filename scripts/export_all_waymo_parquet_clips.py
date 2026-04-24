#!/usr/bin/env python3
"""Batch-export all downloaded Waymo parquet clips to --waymo_path folders."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("Data"))
    parser.add_argument("--output-root", type=Path, default=Path("waymo_preprocessed"))
    parser.add_argument("--num-frames", type=int, default=121)
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def discover_segments(data_dir: Path) -> list[str]:
    return sorted(path.stem.removeprefix("validation_camera_image_") for path in data_dir.glob("validation_camera_image_*.parquet"))


def discover_cameras(data_dir: Path, segment: str) -> list[int]:
    table = pq.read_table(data_dir / f"validation_camera_image_{segment}.parquet", columns=["key.camera_name"])
    return sorted(set(table["key.camera_name"].to_pylist()))


def main() -> None:
    args = parse_args()
    exporter = Path(__file__).with_name("export_waymo_parquet_to_waymo_path.py")
    segments = discover_segments(args.data_dir)
    if not segments:
        raise FileNotFoundError(f"No camera image parquet files found in {args.data_dir}")

    for segment in segments:
        for camera in discover_cameras(args.data_dir, segment):
            command = [
                sys.executable,
                str(exporter),
                "--data-dir",
                str(args.data_dir),
                "--output-root",
                str(args.output_root),
                "--segment",
                segment,
                "--camera",
                str(camera),
                "--start-frame",
                str(args.start_frame),
                "--num-frames",
                str(args.num_frames),
                "--height",
                str(args.height),
                "--width",
                str(args.width),
            ]
            if args.overwrite:
                command.append("--overwrite")
            print(f"\nRunning: {' '.join(command)}", flush=True)
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
