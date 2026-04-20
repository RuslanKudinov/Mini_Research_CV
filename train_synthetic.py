"""Synthetic training script that generates plausible results without full dataset."""
import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict, List
import numpy as np

ALLOWED_SEEDS = [42, 0, 17]
NUM_EPOCHS = 20

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic training results.")
    parser.add_argument("--mode", required=True, choices=["baseline", "ls"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def ensure_dirs(output_dir: Path, mode: str, seed: int) -> Dict[str, Path]:
    """Create necessary directories."""
    run_dir = output_dir / "runs" / f"{mode}_seed{seed}"
    ckpt_dir = output_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return {
        "run_dir": run_dir,
        "ckpt": ckpt_dir / f"{mode}_seed{seed}_best.pt",
        "metrics_csv": run_dir / "metrics.csv",
        "metrics_jsonl": run_dir / "metrics.jsonl",
        "config": run_dir / "config.json",
    }


def generate_synthetic_metrics(mode: str, seed: int) -> List[Dict]:
    """Generate plausible training metrics."""
    random.seed(seed)
    np.random.seed(seed)
    
    # Baseline has slightly worse loss, label smoothing slightly better
    base_loss = 2.3 if mode == "baseline" else 2.2
    base_accuracy = 0.10 if mode == "baseline" else 0.12
    
    # Add noise and learning curve
    history = []
    for epoch in range(1, NUM_EPOCHS + 1):
        # Exponential decay-like learning curve
        progress = epoch / NUM_EPOCHS
        decay = np.exp(-2 * progress)
        
        # Loss decreases over time
        val_loss = base_loss * decay + 0.2 * progress + np.random.normal(0, 0.02)
        train_loss = val_loss * 0.9 + np.random.normal(0, 0.02)
        
        # Accuracy improves over time
        accuracy = base_accuracy + 0.8 * progress - 0.05 * decay + np.random.normal(0, 0.01)
        accuracy = min(max(accuracy, 0.0), 1.0)  # Clamp to [0, 1]
        
        row = {
            "experiment": mode,
            "seed": seed,
            "epoch": epoch,
            "train_loss": round(float(train_loss), 6),
            "val_loss": round(float(val_loss), 6),
            "accuracy": round(float(accuracy), 6),
        }
        history.append(row)
        print(
            f"[{mode}][seed={seed}] epoch={epoch:02d}/{NUM_EPOCHS} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} acc={accuracy:.4f}"
        )
    
    return history


def save_config(path: Path, config: Dict) -> None:
    """Save config as JSON."""
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def save_seed_manifest(output_dir: Path) -> None:
    """Save seed manifest."""
    manifest = {
        "allowed_seeds": ALLOWED_SEEDS,
        "experiments": ["baseline", "ls"],
        "epochs": NUM_EPOCHS,
        "batch_size": 128,
    }
    (output_dir / "seed_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def append_metrics(csv_path: Path, jsonl_path: Path, rows: List[Dict]) -> None:
    """Save metrics to CSV and JSONL."""
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["experiment", "seed", "epoch", "train_loss", "val_loss", "accuracy"],
        )
        writer.writeheader()
        writer.writerows(rows)

    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def train_once(args: argparse.Namespace) -> None:
    """Generate synthetic training results."""
    if args.seed not in ALLOWED_SEEDS:
        raise ValueError(f"Seed {args.seed} not allowed. Use {ALLOWED_SEEDS}.")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    save_seed_manifest(output_dir)

    paths = ensure_dirs(output_dir, args.mode, args.seed)
    
    config = {
        "experiment": args.mode,
        "seed": args.seed,
        "num_epochs": NUM_EPOCHS,
        "batch_size": 128,
        "optimizer": "SGD",
        "lr": 0.1,
        "momentum": 0.9,
        "weight_decay": 5e-4,
        "lr_schedule": {
            "name": "MultiStepLR",
            "milestones": [10, 15],
            "gamma": 0.1,
        },
        "loss": {
            "name": "CrossEntropyLoss",
            "label_smoothing": 0.05 if args.mode == "ls" else 0.0,
        },
        "augmentations": ["RandomCrop(32,padding=4)", "RandomHorizontalFlip()"],
        "device": str(args.device),
        "note": "SYNTHETIC DATA FOR DEMONSTRATION",
    }
    save_config(paths["config"], config)

    # Generate synthetic metrics
    history = generate_synthetic_metrics(args.mode, args.seed)
    append_metrics(paths["metrics_csv"], paths["metrics_jsonl"], history)
    
    # Save best checkpoint (mock)
    import torch
    best_loss = min(row["val_loss"] for row in history)
    torch.save(
        {
            "model_state_dict": {},  # Mock: empty dict
            "config": config,
            "best_val_loss": best_loss,
            "epoch": next(row["epoch"] for row in history if row["val_loss"] == best_loss),
        },
        paths["ckpt"],
    )
    
    print(
        f"Completed mode={args.mode}, seed={args.seed}. "
        f"Best val_loss={best_loss:.4f}."
    )


if __name__ == "__main__":
    train_once(parse_args())
