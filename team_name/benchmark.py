"""
benchmark.py — Benchmarking Classical vs Quantum Solvers
=========================================================
Runs all experiments and generates four plots to the `plots/` directory:

  1. solution_quality.png    — Risk reduction comparison (bar chart)
  2. runtime_comparison.png  — Wall-clock runtime comparison (bar chart)
  3. scaling_experiment.png  — Risk reduction vs problem size n (line chart)
  4. qaoa_depth_experiment.png — QAOA approximation ratio vs depth p (line chart)

Usage
-----
    python benchmark.py

Results are printed to stdout and plots saved to ./plots/
"""

import os
import time
import warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

# ── Project imports ───────────────────────────────────────────────────────
from dataset          import generate_dataset, print_dataset
from classical_solver import (
    brute_force, simulated_annealing, greedy,
    SolverResult, print_comparison, approx_ratio,
)
from quantum_solver   import run_qaoa

# ---------------------------------------------------------------------------
# Output directory
# ---------------------------------------------------------------------------
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Global plot style
# ---------------------------------------------------------------------------
COLORS = {
    "BruteForce"       : "#4C9BE8",
    "SimulatedAnnealing": "#F4A261",
    "Greedy"           : "#2A9D8F",
    "QAOA"             : "#E76F51",
    "quantum"          : "#9B5DE5",
    "classical"        : "#00BBF9",
}

def _style() -> None:
    """Apply a shared, publication-quality style to all plots."""
    plt.rcParams.update({
        "figure.facecolor"  : "#0F1117",
        "axes.facecolor"    : "#1A1D2A",
        "axes.edgecolor"    : "#444455",
        "axes.labelcolor"   : "#CCCCDD",
        "axes.titlecolor"   : "#EEEEFF",
        "xtick.color"       : "#AAAACC",
        "ytick.color"       : "#AAAACC",
        "grid.color"        : "#2A2D3A",
        "grid.linestyle"    : "--",
        "grid.alpha"        : 0.7,
        "text.color"        : "#EEEEFF",
        "font.family"       : "DejaVu Sans",
        "font.size"         : 11,
        "axes.titlesize"    : 13,
        "axes.labelsize"    : 11,
        "legend.facecolor"  : "#1A1D2A",
        "legend.edgecolor"  : "#444455",
        "legend.fontsize"   : 10,
        "figure.dpi"        : 150,
    })


# ---------------------------------------------------------------------------
# Experiment 1 – Solution Quality Comparison
# ---------------------------------------------------------------------------

def experiment_solution_quality(n: int = 8, seed: int = 42) -> dict:
    """
    Compare all four solvers on the same problem instance.

    Returns a dict mapping solver name → SolverResult.
    """
    print(f"\n{'='*60}")
    print(f"  EXPERIMENT 1 — Solution Quality  (n={n}, seed={seed})")
    print(f"{'='*60}")

    data    = generate_dataset(n=n, seed=seed, budget_ratio=0.40)
    print_dataset(data)

    bf  = brute_force(data)
    sa  = simulated_annealing(data, seed=seed)
    gr  = greedy(data)
    qa  = run_qaoa(data, p=1, shots=4096, verbose=True)

    results = {"BruteForce": bf, "SimulatedAnnealing": sa, "Greedy": gr, "QAOA": qa}
    print_comparison(list(results.values()), data)
    return results, data


def plot_solution_quality(results: dict, data) -> None:
    """Bar chart: risk reduction of each solver."""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f"Solution Quality Comparison  (n={data.n}, Budget={data.budget:.0f})",
        fontsize=14, y=1.01
    )

    names  = list(results.keys())
    colors = [COLORS.get(n, "#888888") for n in names]

    # Left: risk reduction
    ax = axes[0]
    risks  = [results[n].risk_reduction for n in names]
    best   = max(r for r in risks if results[n].feasible for n, r in zip(names, risks) if results[n].feasible)
    bars   = ax.bar(names, risks, color=colors, alpha=0.85, edgecolor="#888", linewidth=0.8)
    ax.axhline(best, color="#FFD60A", linestyle="--", linewidth=1.5, label=f"Optimal = {best:.1f}")
    ax.set_ylabel("Risk Reduction")
    ax.set_title("Risk Reduction by Solver")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    ax.grid(axis="y")
    # Label bars
    for bar, val, nm in zip(bars, risks, names):
        feas = "✓" if results[nm].feasible else "✗"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{val:.1f} {feas}",
            ha="center", va="bottom", fontsize=9, color="white"
        )

    # Right: approximation ratio vs optimal (brute-force)
    ax = axes[1]
    opt_risk = results["BruteForce"].risk_reduction
    ratios   = [approx_ratio(results[n], opt_risk) for n in names]
    bars2    = ax.bar(names, [r * 100 for r in ratios], color=colors, alpha=0.85, edgecolor="#888", linewidth=0.8)
    ax.axhline(100, color="#FFD60A", linestyle="--", linewidth=1.5, label="Optimal = 100%")
    ax.set_ylabel("Approximation Ratio (%)")
    ax.set_title("Approximation Ratio vs Optimal")
    ax.set_ylim(0, 115)
    ax.legend()
    ax.grid(axis="y")
    for bar, r in zip(bars2, ratios):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{r*100:.1f}%",
            ha="center", va="bottom", fontsize=9, color="white"
        )

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "solution_quality.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved: {path}")


# ---------------------------------------------------------------------------
# Experiment 2 – Runtime Comparison
# ---------------------------------------------------------------------------

def plot_runtime_comparison(results: dict) -> None:
    """Horizontal bar chart: wall-clock runtime of each solver."""
    _style()
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle("Runtime Comparison", fontsize=14)

    names    = list(results.keys())
    runtimes = [results[n].runtime_s * 1000 for n in names]   # ms
    colors   = [COLORS.get(n, "#888888") for n in names]

    bars = ax.barh(names, runtimes, color=colors, alpha=0.85, edgecolor="#888", linewidth=0.8)
    ax.set_xlabel("Runtime (ms) — log scale")
    ax.set_xscale("log")
    ax.grid(axis="x")

    for bar, val in zip(bars, runtimes):
        ax.text(
            val * 1.05, bar.get_y() + bar.get_height() / 2,
            f"{val:.2f} ms", va="center", fontsize=9, color="white"
        )

    ax.invert_yaxis()
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "runtime_comparison.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved: {path}")


# ---------------------------------------------------------------------------
# Experiment 3 – Scaling: Risk Reduction vs Problem Size n
# ---------------------------------------------------------------------------

def experiment_scaling(
    sizes: list = None,
    seed: int   = 42,
) -> dict:
    """
    Compare QAOA (p=1) vs classical (brute-force / greedy) across problem sizes.

    For each n:
      - Run brute-force (ground truth)
      - Run greedy (fast classical baseline)
      - Run QAOA (p=1)
      - Record approximation ratio

    Returns dict of lists: {solver: [approx_ratio_at_each_n]}
    """
    if sizes is None:
        sizes = [4, 5, 6, 7, 8]   # kept small for QAOA to finish in <5 min

    print(f"\n{'='*60}")
    print(f"  EXPERIMENT 3 — Scaling  (sizes={sizes})")
    print(f"{'='*60}")

    ratios = {"BruteForce": [], "Greedy": [], "QAOA": []}
    runtimes = {"BruteForce": [], "Greedy": [], "QAOA": []}

    for n in sizes:
        print(f"\n  n = {n}")
        data = generate_dataset(n=n, seed=seed, budget_ratio=0.40)

        bf  = brute_force(data)
        gr  = greedy(data)
        qa  = run_qaoa(data, p=1, shots=2048, verbose=False)

        opt = bf.risk_reduction if bf.risk_reduction > 0 else 1.0
        ratios["BruteForce"].append(approx_ratio(bf, opt))
        ratios["Greedy"].append(approx_ratio(gr, opt))
        ratios["QAOA"].append(approx_ratio(qa, opt))

        runtimes["BruteForce"].append(bf.runtime_s)
        runtimes["Greedy"].append(gr.runtime_s)
        runtimes["QAOA"].append(qa.runtime_s)

        print(f"    BruteForce: risk={bf.risk_reduction:.1f}  time={bf.runtime_s*1000:.2f}ms")
        print(f"    Greedy    : risk={gr.risk_reduction:.1f}  time={gr.runtime_s*1000:.2f}ms  ratio={approx_ratio(gr, opt):.3f}")
        print(f"    QAOA(p=1) : risk={qa.risk_reduction:.1f}  time={qa.runtime_s:.2f}s  ratio={approx_ratio(qa, opt):.3f}")

    return sizes, ratios, runtimes


def plot_scaling(sizes: list, ratios: dict, runtimes: dict) -> None:
    """Line charts: approximation ratio and runtime vs n."""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Scaling Experiment — Performance vs Problem Size n", fontsize=14)

    # Left: approximation ratio
    ax = axes[0]
    ax.plot(sizes, [r * 100 for r in ratios["BruteForce"]],
            "o--", color=COLORS["BruteForce"], label="BruteForce (optimal)", linewidth=2)
    ax.plot(sizes, [r * 100 for r in ratios["Greedy"]],
            "s-", color=COLORS["Greedy"], label="Greedy", linewidth=2, markersize=6)
    ax.plot(sizes, [r * 100 for r in ratios["QAOA"]],
            "^-", color=COLORS["QAOA"], label="QAOA (p=1)", linewidth=2, markersize=6)
    ax.set_xlabel("Number of Protections n")
    ax.set_ylabel("Approximation Ratio (%)")
    ax.set_title("Approximation Ratio vs n")
    ax.set_ylim(0, 115)
    ax.legend()
    ax.grid()

    # Right: runtime
    ax = axes[1]
    ax.plot(sizes, [r * 1000 for r in runtimes["BruteForce"]],
            "o--", color=COLORS["BruteForce"], label="BruteForce", linewidth=2)
    ax.plot(sizes, [r * 1000 for r in runtimes["Greedy"]],
            "s-", color=COLORS["Greedy"], label="Greedy", linewidth=2, markersize=6)
    ax.plot(sizes, [r * 1000 for r in runtimes["QAOA"]],
            "^-", color=COLORS["QAOA"], label="QAOA (p=1)", linewidth=2, markersize=6)
    ax.set_xlabel("Number of Protections n")
    ax.set_ylabel("Runtime (ms)")
    ax.set_title("Runtime vs n")
    ax.set_yscale("log")
    ax.legend()
    ax.grid()

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "scaling_experiment.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved: {path}")


# ---------------------------------------------------------------------------
# Experiment 4 – QAOA Approximation Ratio vs Depth p
# ---------------------------------------------------------------------------

def experiment_qaoa_depth(
    n: int         = 6,
    seed: int      = 42,
    depths: list   = None,
) -> dict:
    """
    Run QAOA with increasing circuit depth p and measure approximation ratio.

    Deeper circuits (larger p) should approximate the optimal solution better,
    at the cost of more gates and circuit depth.
    """
    if depths is None:
        depths = [1, 2, 3, 4]

    print(f"\n{'='*60}")
    print(f"  EXPERIMENT 4 — QAOA Depth  (n={n}, depths={depths})")
    print(f"{'='*60}")

    data    = generate_dataset(n=n, seed=seed, budget_ratio=0.40)
    bf      = brute_force(data)
    opt     = bf.risk_reduction if bf.risk_reduction > 0 else 1.0

    results_by_depth = {}
    for p in depths:
        print(f"\n  QAOA p = {p}")
        qa = run_qaoa(data, p=p, shots=2048, verbose=False)
        results_by_depth[p] = qa
        ratio = approx_ratio(qa, opt)
        print(f"    Risk={qa.risk_reduction:.2f} / optimal={opt:.2f}  →  ratio={ratio:.3f}  ({ratio*100:.1f}%)")

    return depths, results_by_depth, opt


def plot_qaoa_depth(depths: list, results_by_depth: dict, optimal_risk: float, n: int) -> None:
    """Line chart: approximation ratio and runtime vs QAOA depth p."""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"QAOA Performance vs Circuit Depth p  (n={n})", fontsize=14)

    ratios   = [approx_ratio(results_by_depth[p], optimal_risk) * 100 for p in depths]
    runtimes = [results_by_depth[p].runtime_s for p in depths]
    risks    = [results_by_depth[p].risk_reduction for p in depths]

    # Left: approximation ratio
    ax = axes[0]
    ax.plot(depths, ratios, "^-", color=COLORS["QAOA"], linewidth=2.5, markersize=8, label="QAOA")
    ax.axhline(100, color="#FFD60A", linestyle="--", linewidth=1.5, label=f"Optimal ({optimal_risk:.1f})")
    ax.set_xlabel("QAOA Depth p")
    ax.set_ylabel("Approximation Ratio (%)")
    ax.set_title("Approximation Ratio vs p")
    ax.set_xticks(depths)
    ax.set_ylim(0, 115)
    ax.legend()
    ax.grid()
    for x, y in zip(depths, ratios):
        ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9, color="white")

    # Right: runtime growth
    ax = axes[1]
    ax.plot(depths, runtimes, "o-", color="#F4A261", linewidth=2.5, markersize=8, label="Wall-clock time")
    ax.set_xlabel("QAOA Depth p")
    ax.set_ylabel("Runtime (s)")
    ax.set_title("Runtime vs p")
    ax.set_xticks(depths)
    ax.legend()
    ax.grid()
    for x, y in zip(depths, runtimes):
        ax.annotate(f"{y:.1f}s", (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9, color="white")

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "qaoa_depth_experiment.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved: {path}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  REINSURANCE OPTIMIZATION — FULL BENCHMARK")
    print("=" * 60)
    print()
    print("  This script runs four experiments and saves plots to ./plots/")
    print("  Estimated runtime: 5–15 minutes (QAOA on Aer simulator)")
    print()

    # ── Experiment 1: Solution quality on a fixed instance ────────────────
    results, data = experiment_solution_quality(n=8, seed=42)
    plot_solution_quality(results, data)
    plot_runtime_comparison(results)

    # ── Experiment 3: Scaling with problem size ────────────────────────────
    sizes, ratios, runtimes = experiment_scaling(sizes=[4, 5, 6, 7, 8], seed=42)
    plot_scaling(sizes, ratios, runtimes)

    # ── Experiment 4: QAOA depth ───────────────────────────────────────────
    depths, depth_results, opt_risk = experiment_qaoa_depth(n=6, seed=42, depths=[1, 2, 3])
    plot_qaoa_depth(depths, depth_results, opt_risk, n=6)

    print(f"\n{'='*60}")
    print(f"  All plots saved to: {PLOTS_DIR}")
    print(f"  Files: solution_quality.png, runtime_comparison.png,")
    print(f"         scaling_experiment.png, qaoa_depth_experiment.png")
    print(f"{'='*60}\n")
