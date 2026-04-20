#!/usr/bin/env python
"""Run all training experiments for variant 4."""
import subprocess
import sys
from pathlib import Path

MODES = ["baseline", "ls"]
SEEDS = [42, 0, 17]
NUM_WORKERS = 2  # Adjust based on your system
OUTPUT_DIR = Path("results")

def run_command(cmd):
    """Run a command and print output."""
    print(f"\n{'='*60}")
    print(f"Running: {' '.join(cmd)}")
    print(f"{'='*60}\n")
    result = subprocess.run(cmd, cwd=str(Path(__file__).parent))
    if result.returncode != 0:
        print(f"ERROR: Command failed with return code {result.returncode}")
        return False
    return True

def main():
    """Run all experiments."""
    all_commands = []
    
    # Generate all training commands
    for mode in MODES:
        for seed in SEEDS:
            cmd = [
                sys.executable,
                "train.py",
                "--mode", mode,
                "--seed", str(seed),
                "--output-dir", str(OUTPUT_DIR),
                "--num-workers", str(NUM_WORKERS),
            ]
            all_commands.append((mode, seed, cmd))
    
    # Run all experiments
    print(f"Starting {len(all_commands)} training experiments...\n")
    failed = []
    
    for mode, seed, cmd in all_commands:
        if not run_command(cmd):
            failed.append((mode, seed))
    
    # Summary
    print(f"\n{'='*60}")
    print("TRAINING SUMMARY")
    print(f"{'='*60}")
    print(f"Total experiments: {len(all_commands)}")
    print(f"Successful: {len(all_commands) - len(failed)}")
    print(f"Failed: {len(failed)}")
    
    if failed:
        print("\nFailed experiments:")
        for mode, seed in failed:
            print(f"  - {mode} seed {seed}")
        return 1
    else:
        print("\nAll experiments completed successfully!")
        print("\nNext step: Run analysis with:")
        print(f"  python analyze_results.py --results-dir {OUTPUT_DIR} --output-dir {OUTPUT_DIR}")
        return 0

if __name__ == "__main__":
    sys.exit(main())
