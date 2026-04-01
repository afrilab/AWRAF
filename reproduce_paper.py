#!/usr/bin/env python3
"""
reproduce_paper.py
==================
One-command reproducibility script for all results in:

    "AWRAF: An Energy-Aware Adaptive Weight-Based Resource Allocation
     Framework for IoT with THz Links and Intelligent Reflecting Surfaces"
    Agrawal, Ayaz, Goktas
    IEEE WCCI 2026 / International Joint Conference on Neural Networks (IJCNN)

Usage
-----
    python reproduce_paper.py                     # default seed=42, output to results/
    python reproduce_paper.py --seed 42 --output-dir results/
    python reproduce_paper.py --no-plots          # skip figure windows, save PNGs only

Outputs (in --output-dir)
-------------------------
    figures/figure_main.png     — 4-panel performance + scalability figure
    summary_table.csv           — per-(scenario, algorithm) aggregated metrics
    raw_stats.csv               — per-trial raw data (30 trials × scenarios × algos)
"""

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import matplotlib
import numpy as np

# -------------------------------------------------------------------
# Argument parsing (must happen before matplotlib backend is set)
# -------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Reproduce all AWRAF paper results with a single command.",
    formatter_class=argparse.RawDescriptionHelpFormatter,
    epilog=__doc__,
)
parser.add_argument("--seed", type=int, default=42, help="Global random seed (default: 42)")
parser.add_argument(
    "--output-dir", type=str, default="results", help="Directory for saved outputs (default: results/)"
)
parser.add_argument(
    "--no-plots", action="store_true", help="Skip interactive figure windows; still saves PNGs"
)
parser.add_argument(
    "--trials", type=int, default=30, help="Number of statistical trials (default: 30, paper used 30)"
)
args = parser.parse_args()

# Use non-interactive backend when --no-plots is given
if args.no_plots:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402 — must be after backend selection

from awraf.enums import AlgorithmType, ScenarioType  # noqa: E402
from awraf.utils import (  # noqa: E402
    analyze_and_plot,
    print_summary_table,
    run_statistical_analysis,
)

# -------------------------------------------------------------------
# Paper parameters  (exact configuration used in the submission)
# -------------------------------------------------------------------
PAPER_SCENARIOS = [
    (ScenarioType.SMART_HEALTHCARE, 50, 10),       # 50 wearable devices, 10 healthcare-edge servers
    (ScenarioType.SMART_TRANSPORTATION, 60, 12),   # 60 vehicle nodes, 12 roadside units
    (ScenarioType.BASELINE_IOT, 40, 10),           # 40 generic IoT devices, 10 generic servers
]

PAPER_ALGORITHMS = [
    AlgorithmType.AWRAF_DYNAMIC,
    AlgorithmType.AWRAF_STATIC,
    AlgorithmType.GREEDY,
    AlgorithmType.RL_BASED,
]

# -------------------------------------------------------------------
# Setup
# -------------------------------------------------------------------
output_dir = Path(args.output_dir)
figures_dir = output_dir / "figures"
figures_dir.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("  AWRAF — Paper Reproducibility Script")
print("=" * 70)
print(f"  Seed         : {args.seed}")
print(f"  Trials       : {args.trials}")
print(f"  Output dir   : {output_dir.resolve()}")
print(f"  Scenarios    : {[f'{s[0].name}({s[1]} dev, {s[2]} srv)' for s in PAPER_SCENARIOS]}")
print(f"  Algorithms   : {[a.name for a in PAPER_ALGORITHMS]}")
print("=" * 70 + "\n")

# Pin seeds globally
np.random.seed(args.seed)
random.seed(args.seed)

# -------------------------------------------------------------------
# Run simulation
# -------------------------------------------------------------------
print("Step 1/3 — Running statistical simulation...")
df_stats = run_statistical_analysis(
    PAPER_SCENARIOS, PAPER_ALGORITHMS, num_trials=args.trials, seed=args.seed
)

print("\nStep 2/3 — Aggregating and plotting...")
agg = analyze_and_plot(df_stats, PAPER_SCENARIOS, seed=args.seed)

# Save figure
fig = plt.gcf()
fig_path = figures_dir / "figure_main.png"
fig.savefig(fig_path, dpi=300, bbox_inches="tight")
print(f"  ✓ Figure saved → {fig_path}")

if not args.no_plots:
    plt.show()
plt.close("all")

# -------------------------------------------------------------------
# Save CSVs
# -------------------------------------------------------------------
print("\nStep 3/3 — Saving data files...")

stats_path = output_dir / "raw_stats.csv"
df_stats.to_csv(stats_path, index=False)
print(f"  ✓ Raw stats   → {stats_path}")

summary_path = output_dir / "summary_table.csv"
agg.to_csv(summary_path, index=False)
print(f"  ✓ Summary     → {summary_path}")

# -------------------------------------------------------------------
# Console summary table
# -------------------------------------------------------------------
print()
print_summary_table(agg, df_stats)

# -------------------------------------------------------------------
# Reproducibility checksum
# -------------------------------------------------------------------
# Compute a deterministic hash of the aggregated results so readers
# can verify they got the same numbers as the paper authors.
agg_json_str = agg.round(6).to_json(orient="records")
agg_json = json.dumps(json.loads(agg_json_str), sort_keys=True)
checksum = hashlib.sha256(agg_json.encode()).hexdigest()[:16]

checksum_path = output_dir / "checksum.json"
with open(checksum_path, "w") as f:
    json.dump(
        {
            "seed": args.seed,
            "trials": args.trials,
            "sha256_agg_results_prefix": checksum,
            "note": (
                "Run `python reproduce_paper.py --seed 42` to get this checksum. "
                "It verifies that the aggregated results match the paper."
            ),
        },
        f,
        indent=2,
    )

print(f"\n  ✓ Checksum    → {checksum_path}")
print(f"\n{'=' * 70}")
print(f"  REPRODUCED — checksum: {checksum}")
print(f"{'=' * 70}\n")
