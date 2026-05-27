#!/usr/bin/env python3
"""Train a first sparse GP uncertainty model on patch-level GEN3C errors."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import gpytorch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from tqdm import trange


class SparsePatchGP(gpytorch.models.ApproximateGP):
    def __init__(self, inducing_points: torch.Tensor):
        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(inducing_points.size(0))
        variational_strategy = gpytorch.variational.VariationalStrategy(
            self,
            inducing_points,
            variational_distribution,
            learn_inducing_locations=True,
        )
        super().__init__(variational_strategy)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("outputs/waymo_front_3clips/gp_data/patch_ps32_stride64_front_steps35.npz"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/waymo_front_3clips/gp_results"))
    parser.add_argument("--train-size", type=int, default=12000)
    parser.add_argument("--test-size", type=int, default=8000)
    parser.add_argument("--pca-dims", type=int, default=8)
    parser.add_argument("--inducing-points", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--iters", type=int, default=120)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return parser.parse_args()


def prepare_data(args: argparse.Namespace):
    data = np.load(args.dataset, allow_pickle=True)
    x = data["x"].astype(np.float32)
    y = data["y"].astype(np.float32)
    feature_columns = [str(item) for item in data["feature_columns"]]

    rng = np.random.default_rng(args.seed)
    sample_size = min(args.train_size + args.test_size, len(y))
    sample_idx = rng.choice(len(y), size=sample_size, replace=False)
    x_sample = x[sample_idx]
    y_sample = y[sample_idx]

    x_train, x_test, y_train, y_test = train_test_split(
        x_sample,
        y_sample,
        train_size=min(args.train_size, sample_size - 1),
        test_size=min(args.test_size, sample_size - min(args.train_size, sample_size - 1)),
        random_state=args.seed,
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    pca_dims = min(args.pca_dims, x_train_scaled.shape[1])
    pca = PCA(n_components=pca_dims, random_state=args.seed)
    x_train_pca = pca.fit_transform(x_train_scaled).astype(np.float32)
    x_test_pca = pca.transform(x_test_scaled).astype(np.float32)

    y_mean = float(y_train.mean())
    y_std = float(y_train.std() + 1e-8)
    y_train_std = ((y_train - y_mean) / y_std).astype(np.float32)

    return x_train_pca, x_test_pca, y_train_std, y_test.astype(np.float32), y_mean, y_std, feature_columns, scaler, pca


def train_gp(args: argparse.Namespace, x_train: np.ndarray, y_train: np.ndarray):
    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    x_train_t = torch.from_numpy(x_train).to(device)
    y_train_t = torch.from_numpy(y_train).to(device)

    inducing_count = min(args.inducing_points, x_train_t.shape[0])
    inducing_points = x_train_t[:inducing_count].clone()
    model = SparsePatchGP(inducing_points).to(device)
    likelihood = gpytorch.likelihoods.GaussianLikelihood().to(device)

    model.train()
    likelihood.train()
    optimizer = torch.optim.Adam([{"params": model.parameters()}, {"params": likelihood.parameters()}], lr=args.lr)
    mll = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=x_train_t.shape[0])

    loader = DataLoader(TensorDataset(x_train_t, y_train_t), batch_size=args.batch_size, shuffle=True)
    losses = []
    iterator = trange(args.iters, desc="Training sparse GP")
    for _ in iterator:
        epoch_loss = 0.0
        for x_batch, y_batch in loader:
            optimizer.zero_grad()
            output = model(x_batch)
            loss = -mll(output, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * x_batch.size(0)
        epoch_loss /= x_train_t.shape[0]
        losses.append(epoch_loss)
        iterator.set_postfix(loss=f"{epoch_loss:.4f}")

    return model, likelihood, np.asarray(losses, dtype=np.float32), device


def evaluate(args: argparse.Namespace, model, likelihood, device, x_test: np.ndarray, y_test: np.ndarray, y_mean: float, y_std: float):
    model.eval()
    likelihood.eval()
    means = []
    variances = []
    x_test_t = torch.from_numpy(x_test).to(device)
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        for start in range(0, x_test_t.shape[0], args.batch_size):
            pred = likelihood(model(x_test_t[start : start + args.batch_size]))
            means.append(pred.mean.cpu().numpy())
            variances.append(pred.variance.cpu().numpy())
    pred_mean = np.concatenate(means) * y_std + y_mean
    pred_var = np.concatenate(variances) * (y_std**2)
    pred_std = np.sqrt(np.maximum(pred_var, 1e-12))

    residual = np.abs(pred_mean - y_test)
    high_error = y_test >= np.percentile(y_test, 90)
    auc = float(roc_auc_score(high_error.astype(int), pred_std))
    metrics = {
        "test_rows": int(len(y_test)),
        "target_mean": float(y_test.mean()),
        "target_std": float(y_test.std()),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred_mean))),
        "mae": float(mean_absolute_error(y_test, pred_mean)),
        "uncertainty_residual_spearman": float(pd.Series(pred_std).corr(pd.Series(residual), method="spearman")),
        "uncertainty_high_error_auc_p90": auc,
        "pred_std_mean": float(pred_std.mean()),
        "pred_std_p90": float(np.percentile(pred_std, 90)),
    }
    return metrics, pred_mean, pred_std


def save_outputs(args: argparse.Namespace, metrics: dict, losses: np.ndarray, y_test: np.ndarray, pred_mean: np.ndarray, pred_std: np.ndarray):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "sparse_gp_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    pd.DataFrame({"target": y_test, "pred_mean": pred_mean, "pred_std": pred_std}).to_csv(
        args.output_dir / "sparse_gp_predictions.csv", index=False
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(losses)
    axes[0].set_title("Training loss")
    axes[0].set_xlabel("Iteration")
    axes[0].grid(True, alpha=0.3)
    axes[1].scatter(y_test, pred_mean, c=pred_std, s=6, alpha=0.4)
    axes[1].set_xlabel("Target patch MAE")
    axes[1].set_ylabel("Predicted patch MAE")
    axes[1].set_title("Sparse GP predictions")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.output_dir / "sparse_gp_diagnostics.png", dpi=160)
    plt.close(fig)


def save_artifacts(args: argparse.Namespace, model, likelihood, metrics: dict, scaler: StandardScaler, pca: PCA, y_mean: float, y_std: float) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model_state_dict": model.cpu().state_dict(),
        "likelihood_state_dict": likelihood.cpu().state_dict(),
        "inducing_points": model.variational_strategy.inducing_points.detach().cpu(),
        "y_mean": y_mean,
        "y_std": y_std,
        "pca_dims": int(pca.n_components_),
        "feature_columns": metrics["feature_columns"],
        "train_args": vars(args),
    }
    torch.save(artifact, args.output_dir / "sparse_gp_model.pt")
    with (args.output_dir / "sparse_gp_preprocess.pkl").open("wb") as f:
        pickle.dump({"scaler": scaler, "pca": pca}, f)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    x_train, x_test, y_train_std, y_test, y_mean, y_std, feature_columns, scaler, pca = prepare_data(args)
    model, likelihood, losses, device = train_gp(args, x_train, y_train_std)
    metrics, pred_mean, pred_std = evaluate(args, model, likelihood, device, x_test, y_test, y_mean, y_std)
    metrics.update(
        {
            "dataset": str(args.dataset),
            "feature_columns": feature_columns,
            "pca_dims": int(pca.n_components_),
            "pca_explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
            "train_size": int(x_train.shape[0]),
            "inducing_points": int(min(args.inducing_points, x_train.shape[0])),
            "iters": int(args.iters),
            "device": str(device),
        }
    )
    save_outputs(args, metrics, losses, y_test, pred_mean, pred_std)
    save_artifacts(args, model, likelihood, metrics, scaler, pca, y_mean, y_std)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
