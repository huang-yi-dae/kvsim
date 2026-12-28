"""kvsim: Pure-CPU discrete-event KV Cache simulator for SGLang RadixCache."""

from kvsim.diff import DiffReport, RequestDiff, audit_simulation_vs_replay
from kvsim.eval import (
    AccuracySummary,
    ComparisonRow,
    MatrixResult,
    compare_hit_rates,
    run_policy_capacity_matrix,
)
from kvsim.policies import (
    EvictionPolicy,
    LRUPolicy,
    PriorityPolicy,
    SLRUPolicy,
    TLRUPolicy,
    create_policy,
)
from kvsim.radix import RadixCache, RadixNode
from kvsim.replayer import (
    ClosedLoopReplayer,
    ReplayRecord,
    aggregate_replay_hit_rate,
    load_replay_jsonl,
    replay_mock,
    save_replay_jsonl,
)
from kvsim.simulator import RequestMetrics, SimulationResult, SimulatorConfig, run_simulation
from kvsim.trace import (
    TraceRecord,
    generate_synthetic_trace,
    load_trace_jsonl,
    save_trace_jsonl,
    validate_trace,
)

__all__ = [
    "AccuracySummary",
    "ClosedLoopReplayer",
    "ComparisonRow",
    "DiffReport",
    "EvictionPolicy",
    "LRUPolicy",
    "MatrixResult",
    "PriorityPolicy",
    "RadixCache",
    "RadixNode",
    "ReplayRecord",
    "RequestDiff",
    "RequestMetrics",
    "SLRUPolicy",
    "SimulationResult",
    "SimulatorConfig",
    "TLRUPolicy",
    "TraceRecord",
    "aggregate_replay_hit_rate",
    "audit_simulation_vs_replay",
    "compare_hit_rates",
    "create_policy",
    "generate_synthetic_trace",
    "load_replay_jsonl",
    "load_trace_jsonl",
    "replay_mock",
    "run_policy_capacity_matrix",
    "run_simulation",
    "save_replay_jsonl",
    "save_trace_jsonl",
    "validate_trace",
]

__version__ = "0.1.0"
