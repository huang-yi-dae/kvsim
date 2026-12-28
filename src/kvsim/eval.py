"""Cross-policy x cross-capacity matrix runner and pp-error accuracy evaluator."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from kvsim.simulator import SimulationResult, SimulatorConfig, run_simulation
from kvsim.trace import TraceRecord

DEFAULT_POLICIES: Tuple[str, ...] = ("lru", "slru", "tlru", "priority")


@dataclass(slots=True)
class MatrixResult:
    """Results across all (policy, capacity_pages) combinations."""

    results: Dict[Tuple[str, int], SimulationResult]

    def hit_rate_map(self, level: str = "token") -> Dict[Tuple[str, int], float]:
        if level == "token":
            return {k: v.token_hit_rate for k, v in self.results.items()}
        if level == "page":
            return {k: v.page_hit_rate for k, v in self.results.items()}
        raise ValueError("level must be 'token' or 'page'")


@dataclass(slots=True)
class ComparisonRow:
    policy: str
    capacity_pages: int
    simulated_hit_rate: float
    ground_truth_hit_rate: float
    abs_error_pp: float


@dataclass(slots=True)
class AccuracySummary:
    """AIHT 2027 Track 3.2 evaluation summary (pass: avg<=2pp & max<=5pp, excellent: avg<=1pp)."""

    rows: List[ComparisonRow]
    avg_error_pp: float
    max_error_pp: float
    passed: bool
    excellent: bool


def run_policy_capacity_matrix(
    records: Sequence[TraceRecord],
    policies: Sequence[str] = DEFAULT_POLICIES,
    capacities: Sequence[int] = (64, 128, 256, 512),
    base_config: Optional[SimulatorConfig] = None,
) -> MatrixResult:
    """Run simulations over every (policy, capacity_pages) combination."""
    base = base_config or SimulatorConfig()
    results: Dict[Tuple[str, int], SimulationResult] = {}
    for pol in policies:
        for cap in capacities:
            cfg = replace(base, policy=pol, capacity_pages=cap)
            results[(pol, cap)] = run_simulation(records, cfg)
    return MatrixResult(results=results)


def compare_hit_rates(
    simulated: Mapping[Tuple[str, int], float],
    ground_truth: Mapping[Tuple[str, int], float],
    *,
    pass_avg_pp: float = 2.0,
    pass_max_pp: float = 5.0,
    excellent_avg_pp: float = 1.0,
) -> AccuracySummary:
    """Compare simulated vs ground-truth hit rates in percentage points (pp)."""
    common_keys = sorted(set(simulated.keys()) & set(ground_truth.keys()))
    if not common_keys:
        raise ValueError("No overlapping (policy, capacity) keys between simulated and ground_truth")

    rows: List[ComparisonRow] = []
    for pol, cap in common_keys:
        sim_hr = float(simulated[(pol, cap)])
        gt_hr = float(ground_truth[(pol, cap)])
        err_pp = abs(sim_hr - gt_hr) * 100.0
        rows.append(
            ComparisonRow(
                policy=pol,
                capacity_pages=cap,
                simulated_hit_rate=sim_hr,
                ground_truth_hit_rate=gt_hr,
                abs_error_pp=err_pp,
            )
        )

    avg_err = sum(r.abs_error_pp for r in rows) / len(rows)
    max_err = max(r.abs_error_pp for r in rows)
    passed = avg_err <= pass_avg_pp and max_err <= pass_max_pp
    excellent = passed and avg_err <= excellent_avg_pp

    return AccuracySummary(
        rows=rows,
        avg_error_pp=avg_err,
        max_error_pp=max_err,
        passed=passed,
        excellent=excellent,
    )
