"""Command-line interface for kvsim."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from kvsim.diff import audit_simulation_vs_replay
from kvsim.eval import DEFAULT_POLICIES, run_policy_capacity_matrix
from kvsim.replayer import (
    ClosedLoopReplayer,
    aggregate_replay_hit_rate,
    load_replay_jsonl,
    replay_mock,
    save_replay_jsonl,
)
from kvsim.simulator import SimulatorConfig, run_simulation
from kvsim.trace import (
    generate_synthetic_trace,
    load_trace_jsonl,
    save_trace_jsonl,
    validate_trace,
)


def _cmd_generate(args: argparse.Namespace) -> int:
    records = generate_synthetic_trace(
        num_sessions=args.sessions,
        turns_per_session=args.turns,
        shared_sys_tokens=args.shared_sys_tokens,
        turn_delta_tokens=args.turn_delta_tokens,
        num_sys_templates=args.templates,
        seed=args.seed,
    )
    save_trace_jsonl(records, args.out)
    print(f"Generated {len(records)} trace records -> {args.out}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    records = load_trace_jsonl(args.trace)
    errors = validate_trace(records)
    if errors:
        print(f"Validation FAILED with {len(errors)} error(s):")
        for err in errors[:20]:
            print(f"  - {err}")
        return 1
    print(f"Validation PASSED: {len(records)} records in {args.trace}")
    return 0


def _policy_config_from_args(args: argparse.Namespace, *, policy: str = "lru", capacity_pages: int = 256) -> SimulatorConfig:
    return SimulatorConfig(
        policy=getattr(args, "policy", policy),
        capacity_pages=getattr(args, "capacity_pages", capacity_pages),
        page_size=args.page_size,
        include_partial_page=getattr(args, "include_partial_page", False),
        enable_pinning=not getattr(args, "no_pinning", False),
        protected_threshold=args.protected_threshold,
        tlru_threshold=args.tlru_threshold,
        tlru_next_prompt_estimate=args.tlru_next_prompt_estimate,
        low_priority_values_first=args.low_priority_values_first,
    )


def _add_policy_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--protected-threshold", type=int, default=2)
    parser.add_argument("--tlru-threshold", type=int, default=64)
    parser.add_argument("--tlru-next-prompt-estimate", type=int, default=0)
    parser.add_argument("--low-priority-values-first", action="store_true")


def _cmd_sim(args: argparse.Namespace) -> int:
    records = load_trace_jsonl(args.trace)
    cfg = _policy_config_from_args(args)
    res = run_simulation(records, cfg)
    print(
        f"policy={res.policy} capacity_pages={res.capacity_pages} "
        f"page_size={res.page_size} requests={res.num_requests}"
    )
    print(
        f"token_hit_rate={res.token_hit_rate * 100:.2f}% "
        f"({res.total_matched_tokens}/{res.total_prompt_tokens}) | "
        f"page_hit_rate={res.page_hit_rate * 100:.2f}% "
        f"({res.total_matched_pages}/{res.total_prompt_pages})"
    )
    print(
        f"evicted_pages={res.evicted_pages} "
        f"oversubscribed_inserts={res.oversubscribed_inserts}"
    )
    return 0


def _cmd_matrix(args: argparse.Namespace) -> int:
    records = load_trace_jsonl(args.trace)
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    capacities = [int(c.strip()) for c in args.capacities.split(",") if c.strip()]
    base_cfg = _policy_config_from_args(args)
    matrix = run_policy_capacity_matrix(
        records,
        policies=policies,
        capacities=capacities,
        base_config=base_cfg,
    )
    print(f"{'Policy':<10} {'Cap(pages)':>10} {'TokenHit%':>10} {'PageHit%':>10} {'Evicted':>10}")
    print("-" * 54)
    for pol in policies:
        for cap in capacities:
            r = matrix.results[(pol, cap)]
            print(
                f"{pol:<10} {cap:>10d} {r.token_hit_rate * 100:>9.2f}% "
                f"{r.page_hit_rate * 100:>9.2f}% {r.evicted_pages:>10d}"
            )
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    records = load_trace_jsonl(args.trace)
    if args.mock:
        cfg = _policy_config_from_args(args)
        replayed = replay_mock(records, config=cfg, cached_token_bias=args.mock_bias)
    else:
        replayer = ClosedLoopReplayer(
            base_url=args.base_url,
            speedup=args.speedup,
            max_concurrency=args.max_concurrency,
        )
        replayed = replayer.replay(records)
    save_replay_jsonl(replayed, args.out)
    hr = aggregate_replay_hit_rate(replayed)
    print(f"Replayed {len(replayed)} requests -> {args.out} | real_token_hit_rate={hr * 100:.2f}%")
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    records = load_trace_jsonl(args.trace)
    replayed = load_replay_jsonl(args.replay_log)
    cfg = _policy_config_from_args(args)
    sim_res = run_simulation(records, cfg)
    report = audit_simulation_vs_replay(sim_res, replayed)
    print(
        f"Compared={report.num_compared} | sim={report.sim_overall_hit_rate * 100:.2f}% "
        f"| real={report.real_overall_hit_rate * 100:.2f}% "
        f"| overall_err={report.overall_error_pp:.3f}pp | max_req_err={report.max_req_error_pp:.2f}pp"
    )
    if report.first_divergence:
        fd = report.first_divergence
        print(
            f"First divergence: req={fd.request_id} (sess={fd.session_id}, turn={fd.turn_idx}) "
            f"sim={fd.sim_cached_tokens} vs real={fd.real_cached_tokens} "
            f"(delta={fd.delta_tokens:+d} tok, {fd.abs_error_pp:.2f}pp)"
        )
    print(f"Hint: {report.diagnostic_hint}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kvsim",
        description="Pure-CPU discrete-event KV Cache simulator for SGLang RadixCache",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Generate a synthetic multi-turn trace JSONL")
    p_gen.add_argument("--out", required=True, help="Output JSONL path")
    p_gen.add_argument("--sessions", type=int, default=24)
    p_gen.add_argument("--turns", type=int, default=5)
    p_gen.add_argument("--shared-sys-tokens", type=int, default=64)
    p_gen.add_argument("--turn-delta-tokens", type=int, default=48)
    p_gen.add_argument("--templates", type=int, default=3)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.set_defaults(func=_cmd_generate)

    p_val = sub.add_parser("validate", help="Validate a trace JSONL file")
    p_val.add_argument("trace", help="Path to trace JSONL")
    p_val.set_defaults(func=_cmd_validate)

    p_sim = sub.add_parser("sim", help="Run a single KV Cache simulation")
    p_sim.add_argument("trace", help="Path to trace JSONL")
    p_sim.add_argument("--policy", default="lru", choices=list(DEFAULT_POLICIES))
    p_sim.add_argument("--capacity-pages", type=int, default=256)
    p_sim.add_argument("--page-size", type=int, default=16)
    p_sim.add_argument("--include-partial-page", action="store_true")
    p_sim.add_argument("--no-pinning", action="store_true")
    _add_policy_args(p_sim)
    p_sim.set_defaults(func=_cmd_sim)

    p_mat = sub.add_parser("matrix", help="Run 4 policies x multiple capacities benchmark")
    p_mat.add_argument("trace", help="Path to trace JSONL")
    p_mat.add_argument("--policies", default="lru,slru,tlru,priority")
    p_mat.add_argument("--capacities", default="64,128,256,512")
    p_mat.add_argument("--page-size", type=int, default=16)
    p_mat.add_argument("--include-partial-page", action="store_true")
    p_mat.add_argument("--no-pinning", action="store_true")
    _add_policy_args(p_mat)
    p_mat.set_defaults(func=_cmd_matrix)

    p_rep = sub.add_parser("replay", help="Replay trace against SGLang server or local mock")
    p_rep.add_argument("trace", help="Path to trace JSONL")
    p_rep.add_argument("--out", required=True, help="Output replay metrics JSONL")
    p_rep.add_argument("--base-url", default="http://127.0.0.1:30000")
    p_rep.add_argument("--speedup", type=float, default=1.0)
    p_rep.add_argument("--max-concurrency", type=int, default=16)
    p_rep.add_argument("--mock", action="store_true", help="Run offline mock replay without GPU")
    p_rep.add_argument("--mock-bias", type=int, default=0)
    p_rep.add_argument("--policy", default="lru", choices=list(DEFAULT_POLICIES))
    p_rep.add_argument("--capacity-pages", type=int, default=256)
    p_rep.add_argument("--page-size", type=int, default=16)
    _add_policy_args(p_rep)
    p_rep.set_defaults(func=_cmd_replay)

    p_diff = sub.add_parser("diff", help="White-box per-request diff between simulation and replay")
    p_diff.add_argument("trace", help="Path to trace JSONL")
    p_diff.add_argument("replay_log", help="Path to replay metrics JSONL")
    p_diff.add_argument("--policy", default="lru", choices=list(DEFAULT_POLICIES))
    p_diff.add_argument("--capacity-pages", type=int, default=256)
    p_diff.add_argument("--page-size", type=int, default=16)
    p_diff.add_argument("--include-partial-page", action="store_true")
    p_diff.add_argument("--no-pinning", action="store_true")
    _add_policy_args(p_diff)
    p_diff.set_defaults(func=_cmd_diff)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
