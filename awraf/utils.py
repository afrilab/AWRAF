"""
awraf/utils.py
--------------
Statistical analysis and plotting utilities — mirroring the paper's 4 figures.

Figure mapping (matches paper)
-------------------------------
Fig 1 → Device Utility with 95% CI          (bar chart, all algorithms × scenarios)
Fig 2 → Jain's Fairness Index               (bar chart, all algorithms × scenarios)
Fig 3 → Scalability: Utility vs Devices     (line chart)
Fig 4 → Energy Efficiency (MB/mJ)           (bar chart, all algorithms × scenarios)
"""

import random
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from tabulate import tabulate

from awraf.enums import AlgorithmType, ScenarioType

plt.rcParams.update({
    "font.size": 14,
    "figure.figsize": (18, 16),
    "axes.titlesize": 16,
    "axes.labelsize": 14,
})


# ── Statistical simulation runner ──────────────────────────────────────────────

def run_statistical_analysis(
    scenarios: List[Tuple[ScenarioType, int, int]],
    algorithms: List[AlgorithmType],
    num_trials: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Run simulations *num_trials* times for statistical validation.
    Each trial uses seed+trial for independence while remaining reproducible.
    """
    if num_trials < 1:
        raise ValueError("num_trials must be ≥ 1")

    all_results: List[Dict] = []
    print(f"\nRunning Statistical Validation ({num_trials} trials)...\n")

    for trial in range(num_trials):
        print(f"  Trial {trial + 1}/{num_trials}...")
        trial_seed = seed + trial
        np.random.seed(trial_seed)
        random.seed(trial_seed)

        for scenario_type, n_dev, n_serv in scenarios:
            for algo in algorithms:
                from awraf.simulator import AWRAFSimulator
                sim = AWRAFSimulator(scenario_type, algo, n_dev, n_serv)
                history = sim.run_simulation(max_iterations=50)

                all_results.append({
                    "Trial":               trial,
                    "Scenario":            scenario_type.value,
                    "Algorithm":           algo.value,
                    "Device_Utility":      np.mean(history["device_utility"]),
                    "Server_Load":         np.mean(history["server_load"]),
                    "Allocation_Success":  history["allocation_success_rate"][-1],
                    "Communication_Delay": np.mean(history["communication_delay"]),
                    "Jains_Fairness":      np.mean(history["jains_fairness"]),
                    "Energy_Efficiency":   np.mean(history["energy_efficiency"]),
                })

    return pd.DataFrame(all_results)


# ── Plotting helpers ────────────────────────────────────────────────────────────

def _safe_errorbar(ax, agg_df: pd.DataFrame, n_scenarios: int,
                   y_col: str, ci_col: str) -> None:
    """Add error bars without dimension-mismatch crashes."""
    algos = agg_df["Algorithm"].unique().tolist()
    n_algos = len(algos)
    bar_width = 0.8 / n_algos
    for i, algo_val in enumerate(algos):
        d = agg_df[agg_df["Algorithm"] == algo_val].reset_index(drop=True)
        if d.empty:
            continue
        x_pos = np.arange(len(d)) - 0.4 + bar_width * (i + 0.5)
        ax.errorbar(x_pos, d[y_col], yerr=d[ci_col],
                    fmt="none", c="black", capsize=4, linewidth=1)


# ── Main analysis + plot ────────────────────────────────────────────────────────

def analyze_and_plot(
    df_stats: pd.DataFrame,
    scenarios_config: List[Tuple[ScenarioType, int, int]],
    seed: int = 42,
) -> pd.DataFrame:
    """
    Aggregate results and produce the paper's 4-panel figure.
    Returns aggregated DataFrame.
    """
    agg = (
        df_stats.groupby(["Scenario", "Algorithm"])
        .agg(
            Mean_Utility=("Device_Utility", "mean"),
            CI_Utility=("Device_Utility", lambda x: 1.96 * x.std() / np.sqrt(len(x))),
            Mean_Load=("Server_Load", "mean"),
            CI_Load=("Server_Load", lambda x: 1.96 * x.std() / np.sqrt(len(x))),
            Mean_Success_Rate=("Allocation_Success", "mean"),
            Mean_Fairness=("Jains_Fairness", "mean"),
            CI_Fairness=("Jains_Fairness", lambda x: 1.96 * x.std() / np.sqrt(len(x))),
            Mean_Energy_Eff=("Energy_Efficiency", "mean"),
            CI_Energy_Eff=("Energy_Efficiency", lambda x: 1.96 * x.std() / np.sqrt(len(x))),
        )
        .reset_index()
    )

    # ── T-tests ─────────────────────────────────────────────────────────────
    print("\n--- T-Test Results (p-value for Device Utility: AWRAF Dynamic vs others) ---")
    for scenario in df_stats["Scenario"].unique():
        print(f"\nScenario: {scenario}")
        awraf_data = df_stats[
            (df_stats["Scenario"] == scenario) &
            (df_stats["Algorithm"] == AlgorithmType.AWRAF_DYNAMIC.value)
        ]["Device_Utility"]
        for algo in [AlgorithmType.AWRAF_STATIC, AlgorithmType.GREEDY, AlgorithmType.RL_BASED]:
            base_data = df_stats[
                (df_stats["Scenario"] == scenario) &
                (df_stats["Algorithm"] == algo.value)
            ]["Device_Utility"]
            if base_data.empty or awraf_data.empty:
                continue
            _, p = stats.ttest_ind(awraf_data, base_data, equal_var=False)
            sig = "(Significant)" if p < 0.05 else ""
            print(f"  vs {algo.value.split('(')[0].strip()}: p={p:.4f} {sig}")

    # ── 4-panel figure (matches paper Figs 1-4) ──────────────────────────────
    sns.set_palette("tab10")
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    fig.suptitle(
        "AWRAF: Comprehensive Performance Analysis (WCCI 2026 / IJCNN)",
        fontsize=22, weight="bold"
    )
    scenario_labels = [s[0].value.split("(")[0].strip() for s in scenarios_config]

    # ── Fig 1: Device Utility ─────────────────────────────────────────────────
    ax1 = axes[0, 0]
    sns.barplot(data=agg, x="Scenario", y="Mean_Utility", hue="Algorithm", ax=ax1)
    _safe_errorbar(ax1, agg, len(scenarios_config), "Mean_Utility", "CI_Utility")
    ax1.set_title("Fig 1 — Average Device Utility (95% CI)", fontsize=16)
    ax1.set_ylabel("Device Utility (Normalised)")
    ax1.set_xticks(range(len(scenario_labels)))
    ax1.set_xticklabels(scenario_labels, rotation=10, ha="right")
    ax1.legend(title="Algorithm", bbox_to_anchor=(1.02, 1), loc="upper left")

    # ── Fig 2: Jain's Fairness Index ──────────────────────────────────────────
    ax2 = axes[0, 1]
    sns.barplot(data=agg, x="Scenario", y="Mean_Fairness", hue="Algorithm", ax=ax2)
    _safe_errorbar(ax2, agg, len(scenarios_config), "Mean_Fairness", "CI_Fairness")
    ax2.set_title("Fig 2 — Jain's Fairness Index (95% CI)", fontsize=16)
    ax2.set_ylabel("Jain's Fairness Index (1.0 = perfect)")
    ax2.set_ylim(0, 1.1)
    ax2.set_xticks(range(len(scenario_labels)))
    ax2.set_xticklabels(scenario_labels, rotation=10, ha="right")
    ax2.legend(title="Algorithm").set_visible(False)

    # ── Fig 3: Scalability ────────────────────────────────────────────────────
    print("\nRunning Scalability Analysis (Fig 3)...")
    device_counts = [50, 100, 200, 300, 400, 500]
    scalability_rows: List[Dict] = []
    for idx, n_dev in enumerate(device_counts):
        np.random.seed(seed + idx)
        random.seed(seed + idx)
        n_serv = max(1, int(n_dev / 5))
        for algo in AlgorithmType:
            from awraf.simulator import AWRAFSimulator
            sim = AWRAFSimulator(ScenarioType.SMART_TRANSPORTATION, algo, n_dev, n_serv)
            h = sim.run_simulation(max_iterations=20)
            scalability_rows.append({
                "Devices":   n_dev,
                "Algorithm": algo.value,
                "Utility":   np.mean(h["device_utility"]),
            })
    scalability_df = pd.DataFrame(scalability_rows)
    sns.lineplot(
        data=scalability_df, x="Devices", y="Utility",
        hue="Algorithm", style="Algorithm",
        markers=True, dashes=False, ax=axes[1, 0], linewidth=2.5,
    )
    axes[1, 0].set_title("Fig 3 — Scalability: Utility vs Number of Devices", fontsize=16)
    axes[1, 0].set_xlabel("Number of Devices")
    axes[1, 0].set_ylabel("Device Utility (Normalised)")
    axes[1, 0].legend(title="Algorithm")

    # ── Fig 4: Energy Efficiency ──────────────────────────────────────────────
    ax4 = axes[1, 1]
    sns.barplot(data=agg, x="Scenario", y="Mean_Energy_Eff", hue="Algorithm", ax=ax4)
    _safe_errorbar(ax4, agg, len(scenarios_config), "Mean_Energy_Eff", "CI_Energy_Eff")
    ax4.set_title("Fig 4 — Energy Efficiency (MB/mJ)", fontsize=16)
    ax4.set_ylabel("Energy Efficiency (MB per mJ)")
    ax4.set_xticks(range(len(scenario_labels)))
    ax4.set_xticklabels(scenario_labels, rotation=10, ha="right")
    ax4.legend(title="Algorithm").set_visible(False)

    for ax in axes.flat:
        ax.grid(True, which="both", linestyle="--", linewidth=0.5)

    plt.tight_layout(rect=[0, 0.03, 0.9, 0.95])
    plt.show()
    return agg


# ── Summary table ───────────────────────────────────────────────────────────────

def print_summary_table(df_agg: pd.DataFrame, df_stats: pd.DataFrame) -> None:
    """Print formatted performance-comparison table (matches paper Table I)."""
    print("\n" + "=" * 140)
    print("AWRAF COMPREHENSIVE PERFORMANCE COMPARISON SUMMARY")
    print("=" * 140)

    df_agg = df_agg.copy()
    df_agg["Device Utility (μ ± CI)"] = df_agg.apply(
        lambda r: f"{r['Mean_Utility']:.3f} ± {r['CI_Utility']:.3f}", axis=1
    )
    df_agg["Jain's Fairness (μ)"] = df_agg["Mean_Fairness"].apply(lambda x: f"{x:.3f}")
    df_agg["Success Rate (%)"] = df_agg["Mean_Success_Rate"].apply(
        lambda x: f"{x * 100:.1f}%"
    )
    df_agg["Energy Eff. (MB/mJ)"] = df_agg["Mean_Energy_Eff"].apply(
        lambda x: f"{x:.4f}"
    )

    comm_agg = (
        df_stats.groupby(["Scenario", "Algorithm"])
        .agg(
            Mean_Delay=("Communication_Delay", "mean"),
            CI_Delay=("Communication_Delay",
                       lambda x: 1.96 * x.std() / np.sqrt(len(x))),
        )
        .reset_index()
    )
    comm_agg["Comm. Delay (ms)"] = comm_agg.apply(
        lambda r: f"{r['Mean_Delay']:.2f} ± {r['CI_Delay']:.2f}", axis=1
    )

    summary = df_agg.merge(
        comm_agg[["Scenario", "Algorithm", "Comm. Delay (ms)"]],
        on=["Scenario", "Algorithm"],
    )
    pivot = summary.pivot(
        index="Scenario", columns="Algorithm",
        values=[
            "Device Utility (μ ± CI)", "Jain's Fairness (μ)",
            "Success Rate (%)", "Comm. Delay (ms)", "Energy Eff. (MB/mJ)",
        ],
    )
    print(tabulate(pivot, headers="keys", tablefmt="grid"))
    print("=" * 140)
