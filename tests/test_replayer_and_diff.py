"""Tests for closed-loop replayer and per-request white-box diff auditor."""

from pathlib import Path

from kvsim.cli import main as cli_main
from kvsim.diff import audit_simulation_vs_replay
from kvsim.replayer import (
    ClosedLoopReplayer,
    ReplayRecord,
    load_replay_jsonl,
    replay_mock,
    save_replay_jsonl,
)
from kvsim.simulator import SimulatorConfig, run_simulation
from kvsim.trace import generate_synthetic_trace, save_trace_jsonl


def test_mock_replay_and_exact_diff_zero_pp(tmp_path: Path) -> None:
    records = generate_synthetic_trace(num_sessions=8, turns_per_session=3, seed=11)
    cfg = SimulatorConfig(policy="lru", capacity_pages=128, page_size=16)
    sim_res = run_simulation(records, cfg)
    replayed = replay_mock(records, config=cfg, cached_token_bias=0)

    log_path = tmp_path / "replay.jsonl"
    save_replay_jsonl(replayed, log_path)
    loaded = load_replay_jsonl(log_path)
    assert len(loaded) == len(records)

    report = audit_simulation_vs_replay(sim_res, loaded)
    assert report.overall_error_pp == 0.0
    assert report.first_divergence is None


def test_diff_auditor_detects_overestimation() -> None:
    records = generate_synthetic_trace(num_sessions=8, turns_per_session=3, seed=21)
    cfg = SimulatorConfig(policy="lru", capacity_pages=256, page_size=16)
    sim_res = run_simulation(records, cfg)
    # Real server cached fewer tokens -> simulator overestimates
    replayed = replay_mock(records, config=cfg, cached_token_bias=-16)
    report = audit_simulation_vs_replay(sim_res, replayed)
    assert report.overall_error_pp > 0.0
    assert report.first_divergence is not None
    assert "OVERESTIMATES" in report.diagnostic_hint


def test_closed_loop_replayer_custom_transport() -> None:
    records = generate_synthetic_trace(num_sessions=3, turns_per_session=2, seed=5)

    def fake_transport(rec) -> ReplayRecord:
        tok_len = len(rec.prompt_token_ids or [])
        return ReplayRecord(
            request_id=rec.request_id,
            session_id=rec.session_id,
            turn_idx=rec.turn_idx,
            send_ts_ms=rec.arrival_ts_ms,
            finish_ts_ms=rec.arrival_ts_ms + 5.0,
            prompt_tokens=tok_len,
            cached_tokens=min(32, tok_len),
            output_tokens=rec.output_len,
            status="ok",
        )

    replayer = ClosedLoopReplayer(speedup=100_000.0, max_concurrency=4, transport=fake_transport)
    out = replayer.replay(records)
    assert len(out) == len(records)
    assert [r.request_id for r in out] == [r.request_id for r in records]


def test_cli_replay_and_diff(tmp_path: Path) -> None:
    trace_path = tmp_path / "t.jsonl"
    replay_path = tmp_path / "r.jsonl"
    save_trace_jsonl(generate_synthetic_trace(num_sessions=5, turns_per_session=3, seed=3), trace_path)
    assert (
        cli_main(
            [
                "replay",
                str(trace_path),
                "--out",
                str(replay_path),
                "--mock",
                "--policy",
                "slru",
                "--capacity-pages",
                "128",
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "diff",
                str(trace_path),
                str(replay_path),
                "--policy",
                "slru",
                "--capacity-pages",
                "128",
            ]
        )
        == 0
    )
