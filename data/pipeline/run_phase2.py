#!/usr/bin/env python3
"""
CyberLLM — Phase 2 Master Pipeline Runner

Runs the entire Phase 2 pipeline end-to-end:
  Step 1: Train tokenizer (prepare corpus → train BPE → verify)
  Step 2: Download data sources
  Step 3: Clean and filter data
  Step 4: Tokenize and create shards
  Step 5: Test data loader

Usage:
    # Run everything
    python data/pipeline/run_phase2.py

    # Run from a specific step (e.g., skip download if already done)
    python data/pipeline/run_phase2.py --from-step 3

    # Dry run (show what would be done)
    python data/pipeline/run_phase2.py --dry-run
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent.parent


def run_cmd(description: str, cmd: list, cwd: str = None):
    """Run a command with nice formatting."""
    print(f"\n{'━'*65}")
    print(f"  ▶ {description}")
    print(f"  Command: {' '.join(cmd)}")
    print(f"{'━'*65}\n")
    
    start = time.time()
    result = subprocess.run(
        cmd,
        cwd=cwd or str(PROJECT_ROOT),
        env={**__import__("os").environ, "PYTHONPATH": str(PROJECT_ROOT)},
    )
    elapsed = time.time() - start
    
    if result.returncode == 0:
        print(f"\n  ✅ {description} — completed in {elapsed:.0f}s")
    else:
        print(f"\n  ❌ {description} — FAILED (exit code {result.returncode})")
        print(f"     Fix the error above, then re-run with --from-step")
        sys.exit(1)
    
    return result


def main():
    parser = argparse.ArgumentParser(description="CyberLLM Phase 2 Pipeline")
    parser.add_argument("--from-step", type=int, default=1,
                       help="Start from step N (1-5)")
    parser.add_argument("--dry-run", action="store_true",
                       help="Show steps without running")
    parser.add_argument("--skip-download", action="store_true",
                       help="Skip data download step")
    parser.add_argument("--general-mb", type=int, default=2000,
                       help="Target MB for general English text")
    args = parser.parse_args()
    
    steps = [
        (1, "Train Tokenizer", [
            sys.executable, "tokenizer/train_tokenizer.py", "all"
        ]),
        (2, "Download Data Sources", [
            sys.executable, "data/pipeline/01_download.py",
            "--all", f"--general-mb={args.general_mb}"
        ]),
        (3, "Clean & Filter Data", [
            sys.executable, "data/pipeline/02_clean_filter.py"
        ]),
        (4, "Tokenize & Create Shards", [
            sys.executable, "data/pipeline/03_tokenize_shard.py"
        ]),
        (5, "Test Data Loader", [
            sys.executable, "data/dataloader.py"
        ]),
    ]
    
    if args.skip_download:
        steps = [s for s in steps if s[0] != 2]
    
    print("╔════════════════════════════════════════════════════════════════╗")
    print("║        CyberLLM — Phase 2: Data Pipeline                    ║")
    print("╚════════════════════════════════════════════════════════════════╝")
    print(f"\n  Start time:  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  From step:   {args.from_step}")
    print(f"  Project root: {PROJECT_ROOT}")
    
    if args.dry_run:
        print(f"\n  DRY RUN — would execute:\n")
        for num, desc, cmd in steps:
            if num >= args.from_step:
                print(f"  Step {num}: {desc}")
                print(f"          {' '.join(cmd)}")
        return
    
    overall_start = time.time()
    
    for num, desc, cmd in steps:
        if num < args.from_step:
            print(f"\n  ⏭️  Skipping Step {num}: {desc}")
            continue
        run_cmd(f"Step {num}: {desc}", cmd)
    
    total_time = time.time() - overall_start
    minutes = int(total_time // 60)
    seconds = int(total_time % 60)
    
    print(f"\n\n{'═'*65}")
    print(f"  ✅ Phase 2 Complete!")
    print(f"  Total time: {minutes}m {seconds}s")
    print(f"{'═'*65}")
    print(f"\n  What you now have:")
    print(f"    ✅ Cybersecurity-optimized BPE tokenizer (32K vocab)")
    print(f"    ✅ Cleaned, filtered security + general text")
    print(f"    ✅ Tokenized numpy shards ready for training")
    print(f"    ✅ Working PyTorch DataLoader")
    print(f"\n  Next: Phase 3 — Implement the Transformer")
    print(f"    python scripts/count_params.py --test")


if __name__ == "__main__":
    main()
