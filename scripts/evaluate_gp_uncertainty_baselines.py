#!/usr/bin/env python3
"""Evaluate simple baselines against the sparse GP patch uncertainty model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("outputs/waymo_front_3clips/gp_data/patch_ps32_stride64_front_steps35.npz"),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("outputs/waymo_front_3clips/gp_data/patch_ps32_stride64_front_steps35_metadata.csv"),
    )
    parser.add_argument(
        "--gp-predictions",
        type=Path,
        default=Path("outputs/waymo_front_3clips/gp_results/sparse_gp_predictions.csv"),
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/waymo_front_3clips/gp_results/baseline_metrics.json"))
    parser.add_argument("--train-size", type=int, default=12000)
    parser.add_argument("--test-size", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    return parser.parse_args()


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def uncertainty_metrics(y_true: np.ndarray, score: np.ndarray) -> dict[str, float]:
    high_error = y_true >= np.percentile(y_true, 90)
    return {
        "spearman_with_target_error": float(pd.Series(score).corr(pd.Series(y_true), method="spearman")),
        "high_error_auc_p90": float(roc_auc_score(high_error.astype(int), score)),
    }


def main() -> None:
    args = parse_args()
    data = np.load(args.dataset, allow_pickle=True)
    x = data["x"].astype(np.float32)
    y = data["y"].astype(np.float32)
    metadata = pd.read_csv(args.metadata)

    rng = np.random.default_rng(args.seed)
    sample_size = min(args.train_size + args.test_size, len(y))
    sample_idx = rng.choice(len(y), size=sample_size, replace=False)

    train_idx, test_idx = train_test_split(
        sample_idx,
        train_size=min(args.train_size, sample_size - 1),
        test_size=min(args.test_size, sample_size - min(args.train_size, sample_size - 1)),
        random_state=args.seed,
    )

    x_train = x[train_idx]
    x_test = x[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]

    gp_predictions = pd.read_csv(args.gp_predictions)
    if len(gp_predictions) != len(y_test):
        raise ValueError(f"Expected {len(y_test)} GP predictions, found {len(gp_predictions)}")

    mean_pred = np.full_like(y_test, fill_value=float(y_train.mean()), dtype=np.float32)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    ridge = Ridge(alpha=args.ridge_alpha)
    ridge.fit(x_train_scaled, y_train)
    ridge_pred = ridge.predict(x_test_scaled).astype(np.float32)

    mask_coverage = metadata.iloc[test_idx]["mask_coverage"].to_numpy(dtype=np.float32)
    mask_uncertainty = 1.0 - mask_coverage
    random_score = np.random.default_rng(args.seed).random(len(y_test))

    gp_mean = gp_predictions["pred_mean"].to_numpy(dtype=np.float32)
    gp_std = gp_predictions["pred_std"].to_numpy(dtype=np.float32)
    gp_residual = np.abs(gp_mean - y_test)

    metrics = {
        "test_rows": int(len(y_test)),
        "target_mean": float(y_test.mean()),
        "target_p90": float(np.percentile(y_test, 90)),
        "mean_error_predictor": regression_metrics(y_test, mean_pred),
        "ridge_regression": regression_metrics(y_test, ridge_pred),
        "sparse_gp": {
            **regression_metrics(y_test, gp_mean),
            "uncertainty_residual_spearman": float(pd.Series(gp_std).corr(pd.Series(gp_residual), method="spearman")),
            "uncertainty_high_error_auc_p90": float(
                roc_auc_score((y_test >= np.percentile(y_test, 90)).astype(int), gp_std)
            ),
        },
        "mask_uncertainty_baseline": uncertainty_metrics(y_test, mask_uncertainty),
        "random_uncertainty_baseline": uncertainty_metrics(y_test, random_score),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
