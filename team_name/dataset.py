"""
dataset.py — Reinsurance Dataset Generator
===========================================
Generates a reproducible toy dataset for the Reinsurance Allocation problem.

Each catastrophe protection i is characterised by:
  - cost c_i      : monetary cost of purchasing the protection
  - risk r_i      : risk reduction achieved if protection is purchased

The budget B is set as a fraction of the total cost so that only a subset
of protections can be afforded simultaneously.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class ReinsuranceDataset:
    """Holds all parameters for one problem instance."""
    n: int                          # number of catastrophe protections
    costs: np.ndarray               # shape (n,)  — cost of each protection
    risks: np.ndarray               # shape (n,)  — risk reduction of each protection
    budget: float                   # total budget available
    seed: int                       # RNG seed used for reproducibility

    # Derived helpers (populated after __post_init__)
    names: List[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.names:
            self.names = [f"P{i+1:02d}" for i in range(self.n)]

    # -----------------------------------------------------------------------
    # Convenience properties
    # -----------------------------------------------------------------------
    @property
    def total_cost(self) -> float:
        return float(np.sum(self.costs))

    @property
    def total_risk(self) -> float:
        return float(np.sum(self.risks))

    @property
    def budget_ratio(self) -> float:
        return self.budget / self.total_cost

    def cost_of(self, bitstring: str) -> float:
        """Cost of a binary solution (string of '0'/'1' or list/array of 0/1)."""
        x = np.array([int(b) for b in bitstring])
        return float(self.costs @ x)

    def risk_of(self, bitstring: str) -> float:
        """Risk reduction of a binary solution."""
        x = np.array([int(b) for b in bitstring])
        return float(self.risks @ x)

    def is_feasible(self, bitstring: str) -> bool:
        """Returns True iff the solution satisfies the budget constraint."""
        return self.cost_of(bitstring) <= self.budget


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

def generate_dataset(
    n: int = 10,
    seed: int = 42,
    budget_ratio: float = 0.40,
    cost_range: tuple = (5, 25),
    risk_range: tuple = (10, 50),
) -> ReinsuranceDataset:
    """
    Generate a random reinsurance dataset.

    Parameters
    ----------
    n            : number of catastrophe protections
    seed         : numpy RNG seed (for reproducibility)
    budget_ratio : budget = budget_ratio × sum(all costs)
                   0.40 means we can afford ~40 % of the protections
    cost_range   : (min, max) integer cost for each protection
    risk_range   : (min, max) integer risk reduction for each protection

    Returns
    -------
    ReinsuranceDataset
    """
    rng = np.random.default_rng(seed)

    costs = rng.integers(cost_range[0], cost_range[1] + 1, size=n).astype(float)
    risks = rng.integers(risk_range[0], risk_range[1] + 1, size=n).astype(float)
    budget = budget_ratio * float(np.sum(costs))

    return ReinsuranceDataset(n=n, costs=costs, risks=risks, budget=budget, seed=seed)


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def print_dataset(data: ReinsuranceDataset) -> None:
    """Pretty-print the dataset as an ASCII table."""
    sep = "─" * 52
    print(f"\n{'─'*52}")
    print(f"  Reinsurance Dataset  (n={data.n}, seed={data.seed})")
    print(sep)
    print(f"  {'ID':<6} {'Cost':>8} {'Risk Reduction':>16} {'Risk/Cost':>10}")
    print(sep)
    for i in range(data.n):
        ratio = data.risks[i] / data.costs[i]
        print(
            f"  {data.names[i]:<6} {data.costs[i]:>8.1f} {data.risks[i]:>16.1f} {ratio:>10.3f}"
        )
    print(sep)
    print(f"  {'TOTAL':<6} {data.total_cost:>8.1f} {data.total_risk:>16.1f}")
    print(sep)
    print(f"  Budget : {data.budget:.1f}  ({data.budget_ratio*100:.0f}% of total cost)")
    print(f"  Search space: 2^{data.n} = {2**data.n:,} possible solutions")
    print(f"{'─'*52}\n")


def dataset_summary(data: ReinsuranceDataset) -> dict:
    """Return a dict summarising key dataset properties."""
    return {
        "n": data.n,
        "seed": data.seed,
        "budget": data.budget,
        "total_cost": data.total_cost,
        "total_risk": data.total_risk,
        "budget_ratio": data.budget_ratio,
        "search_space": 2 ** data.n,
    }


# ---------------------------------------------------------------------------
# Standalone demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  REINSURANCE DATASET — DEMO")
    print("=" * 60)

    for n in [10, 12, 15]:
        data = generate_dataset(n=n, seed=42)
        print_dataset(data)

    # Detailed view for n=10
    data10 = generate_dataset(n=10, seed=42)
    print("Example bitstring '1100101010':")
    bs = "1100101010"
    print(f"  Cost           : {data10.cost_of(bs):.1f}  (Budget: {data10.budget:.1f})")
    print(f"  Risk reduction : {data10.risk_of(bs):.1f}")
    print(f"  Feasible       : {data10.is_feasible(bs)}")
