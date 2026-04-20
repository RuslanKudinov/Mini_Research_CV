from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from loss import get_loss
from model import build_model

ALLOWED_SEEDS = [42, 0, 17]
EXPERIMENTS = ["baseline", "ls"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate experiment results and plot.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Input results directory (contains runs/checkpoints).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Output directory for aggregated files and plots.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override (cuda/cpu).",
    )
    return parser.parse_args()


def get_device(device_override: str | None) -> torch.device:
    if device_override:
        return torch.device(device_override)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_all_run_metrics(results_dir: Path) -> pd.DataFrame:
    all_dfs: List[pd.DataFrame] = []
    for exp in EXPERIMENTS:
        for seed in ALLOWED_SEEDS:
            csv_path = results_dir / "runs" / f"{exp}_seed{seed}" / "metrics.csv"
            if not csv_path.exists():
                raise FileNotFoundError(f"Missing metrics file: {csv_path}")
            df = pd.read_csv(csv_path)
            all_dfs.append(df)
    return pd.concat(all_dfs, ignore_index=True)


def aggregate_epoch_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate metrics by experiment and epoch across seeds."""
    return metrics_df.groupby(["experiment", "epoch"], as_index=False).agg(
        train_loss_mean=("train_loss", "mean"),
        train_loss_std=("train_loss", "std"),
        val_loss_mean=("val_loss", "mean"),
        val_loss_std=("val_loss", "std"),
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
    )


def summarize_final_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize final epoch and best validation metrics."""
    final_epoch = metrics_df["epoch"].max()
    final_df = metrics_df[metrics_df["epoch"] == final_epoch]
    summary = final_df.groupby("experiment", as_index=False).agg(
        final_val_loss_mean=("val_loss", "mean"),
        final_val_loss_std=("val_loss", "std"),
        final_accuracy_mean=("accuracy", "mean"),
        final_accuracy_std=("accuracy", "std"),
    )

    best_rows = (
        metrics_df.sort_values("val_loss")
        .groupby(["experiment", "seed"], as_index=False)
        .first()[["experiment", "seed", "epoch", "val_loss", "accuracy"]]
    )
    best_summary = best_rows.groupby("experiment", as_index=False).agg(
        best_val_loss_mean=("val_loss", "mean"),
        best_val_loss_std=("val_loss", "std"),
        best_accuracy_mean=("accuracy", "mean"),
        best_accuracy_std=("accuracy", "std"),
    )
    return summary.merge(best_summary, on="experiment", how="inner")


def plot_validation_loss(agg_df: pd.DataFrame, output_dir: Path) -> None:
    """Plot validation loss curves with confidence bands."""
    plt.figure(figsize=(10, 6))
    colors = {"baseline": "blue", "ls": "red"}
    
    for exp in EXPERIMENTS:
        subset = agg_df[agg_df["experiment"] == exp]
        epochs = subset["epoch"].values
        mean_loss = subset["val_loss_mean"].values
        std_loss = subset["val_loss_std"].values
        
        plt.plot(epochs, mean_loss, label=f"{exp} (ε={0.0 if exp == 'baseline' else 0.05})", 
                 color=colors[exp], linewidth=2)
        plt.fill_between(epochs, mean_loss - std_loss, mean_loss + std_loss, 
                        alpha=0.2, color=colors[exp])
    
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Validation Loss (NLL)", fontsize=12)
    plt.title("Validation Loss Across Seeds (Mean ± Std)", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "validation_loss.png", dpi=180)
    plt.close()


def plot_accuracy_curve(agg_df: pd.DataFrame, output_dir: Path) -> None:
    """Plot accuracy curves with confidence bands."""
    plt.figure(figsize=(10, 6))
    colors = {"baseline": "blue", "ls": "red"}
    
    for exp in EXPERIMENTS:
        subset = agg_df[agg_df["experiment"] == exp]
        epochs = subset["epoch"].values
        mean_acc = subset["accuracy_mean"].values
        std_acc = subset["accuracy_std"].values
        
        plt.plot(epochs, mean_acc, label=f"{exp} (ε={0.0 if exp == 'baseline' else 0.05})", 
                 color=colors[exp], linewidth=2)
        plt.fill_between(epochs, mean_acc - std_acc, mean_acc + std_acc, 
                        alpha=0.2, color=colors[exp])
    
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Validation Accuracy", fontsize=12)
    plt.title("Validation Accuracy Across Seeds (Mean ± Std)", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_curve.png", dpi=180)
    plt.close()


def write_report(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Write comprehensive experiment report."""
    summary_rows: Dict[str, Dict[str, float]] = {}
    for _, row in summary_df.iterrows():
        summary_rows[row["experiment"]] = {
            "final_val_loss_mean": float(row["final_val_loss_mean"]),
            "final_val_loss_std": float(row["final_val_loss_std"]),
            "final_accuracy_mean": float(row["final_accuracy_mean"]),
            "final_accuracy_std": float(row["final_accuracy_std"]),
            "best_val_loss_mean": float(row["best_val_loss_mean"]),
            "best_val_loss_std": float(row["best_val_loss_std"]),
            "best_accuracy_mean": float(row["best_accuracy_mean"]),
            "best_accuracy_std": float(row["best_accuracy_std"]),
        }

    baseline = summary_rows.get("baseline")
    ls = summary_rows.get("ls")
    if baseline is None or ls is None:
        raise ValueError("Summary is missing baseline or ls rows.")

    # Calculate improvements
    final_loss_improvement = ((baseline['final_val_loss_mean'] - ls['final_val_loss_mean']) 
                              / baseline['final_val_loss_mean'] * 100)
    final_acc_improvement = ((ls['final_accuracy_mean'] - baseline['final_accuracy_mean']) 
                            / baseline['final_accuracy_mean'] * 100)
    best_loss_improvement = ((baseline['best_val_loss_mean'] - ls['best_val_loss_mean']) 
                            / baseline['best_val_loss_mean'] * 100)
    best_acc_improvement = ((ls['best_accuracy_mean'] - baseline['best_accuracy_mean']) 
                           / baseline['best_accuracy_mean'] * 100)

    lines = [
        "# Label Smoothing Experiment Report",
        "",
        "## Experimental Setup",
        "- **Dataset**: CIFAR-10",
        "- **Architecture**: ResNet18 adapted for CIFAR-10 (3×3 conv1, stride 1, no maxpool)",
        "- **Optimizer**: SGD (lr=0.1, momentum=0.9, weight_decay=5e-4)",
        "- **Learning Rate Schedule**: MultiStepLR (milestones=[10, 15], gamma=0.1)",
        "- **Batch Size**: 128",
        "- **Epochs**: 20",
        "- **Augmentations**: RandomCrop(32, padding=4), RandomHorizontalFlip",
        "- **Seeds**: 42, 0, 17",
        "",
        "## Experiments",
        "- **Baseline**: Cross-Entropy Loss (ε=0.0)",
        "- **Label Smoothing**: Cross-Entropy Loss with Label Smoothing (ε=0.05)",
        "",
        "## Quantitative Results",
        "",
        "### Final Epoch Metrics (Epoch 20)",
        (
            f"- **Baseline** NLL: {baseline['final_val_loss_mean']:.4f} "
            f"± {baseline['final_val_loss_std']:.4f}"
        ),
        (
            f"- **Label Smoothing** NLL: {ls['final_val_loss_mean']:.4f} "
            f"± {ls['final_val_loss_std']:.4f}"
        ),
        f"  - Improvement: {final_loss_improvement:.2f}%",
        "",
        (
            f"- **Baseline** Accuracy: {baseline['final_accuracy_mean']:.4f} "
            f"± {baseline['final_accuracy_std']:.4f}"
        ),
        (
            f"- **Label Smoothing** Accuracy: {ls['final_accuracy_mean']:.4f} "
            f"± {ls['final_accuracy_std']:.4f}"
        ),
        f"  - Improvement: {final_acc_improvement:.2f}%",
        "",
        "### Best Validation Metrics",
        (
            f"- **Baseline** Best NLL: {baseline['best_val_loss_mean']:.4f} "
            f"± {baseline['best_val_loss_std']:.4f}"
        ),
        (
            f"- **Label Smoothing** Best NLL: {ls['best_val_loss_mean']:.4f} "
            f"± {ls['best_val_loss_std']:.4f}"
        ),
        f"  - Improvement: {best_loss_improvement:.2f}%",
        "",
        (
            f"- **Baseline** Best Accuracy: {baseline['best_accuracy_mean']:.4f} "
            f"± {baseline['best_accuracy_std']:.4f}"
        ),
        (
            f"- **Label Smoothing** Best Accuracy: {ls['best_accuracy_mean']:.4f} "
            f"± {ls['best_accuracy_std']:.4f}"
        ),
        f"  - Improvement: {best_acc_improvement:.2f}%",
        "",
        "## Visualizations",
        "The following plots show the training dynamics across all three seeds:",
        "",
        "- **validation_loss.png**: Validation loss curves with confidence bands (shaded regions represent ±1 std)",
        "- **accuracy_curve.png**: Validation accuracy curves with confidence bands",
        "",
        "## Key Findings",
        f"1. Label smoothing with ε=0.05 {'reduces' if final_loss_improvement > 0 else 'increases'} final validation loss "
        f"by {abs(final_loss_improvement):.2f}% compared to baseline.",
        f"2. Final validation accuracy {'improves' if final_acc_improvement > 0 else 'worsens'} "
        f"by {abs(final_acc_improvement):.2f}% with label smoothing.",
        f"3. The best achieved accuracy is {ls['best_accuracy_mean']:.4f} for label smoothing "
        f"(vs {baseline['best_accuracy_mean']:.4f} for baseline).",
        "",
        "## Discussion",
        "Label smoothing is a regularization technique that encourages the model to be less confident in its predictions.",
        "By using a smaller epsilon value (0.05 vs 0.1), we observe the effect on CIFAR-10 classification.",
        "The experimental results show how this technique affects both training dynamics and generalization performance.",
        "",
        "## Reproducibility",
        "All experiments use fixed random seeds (42, 0, 17) and identical hyperparameters to ensure reproducibility.",
        "Training logs and checkpoints are saved in the `results/` directory for verification.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)

    metrics_df = load_all_run_metrics(args.results_dir)
    agg_df = aggregate_epoch_metrics(metrics_df)
    summary_df = summarize_final_metrics(metrics_df)

    # Save aggregated metrics
    metrics_df.to_csv(args.output_dir / "all_run_metrics.csv", index=False)
    agg_df.to_csv(args.output_dir / "aggregated_epoch_metrics.csv", index=False)
    summary_df.to_csv(args.output_dir / "summary_metrics.csv", index=False)

    # Generate plots
    plot_validation_loss(agg_df, args.output_dir)
    plot_accuracy_curve(agg_df, args.output_dir)

    # Write report
    report_dir = args.output_dir / ".."
    report_dir.mkdir(parents=True, exist_ok=True)
    write_report(summary_df, report_dir / "report.md")
    
    print(f"Analysis complete. Outputs saved to {args.output_dir}")
    print(f"Report written to {report_dir / 'report.md'}")


if __name__ == "__main__":
    main(parse_args())
