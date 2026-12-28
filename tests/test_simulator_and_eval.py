"""Tests for discrete-event simulator, matrix evaluator, accuracy checker, and CLI."""

from pathlib import Path

from kvsim.cli import main as cli_main
from kvsim.eval import compare_hit_rates, run_policy_capacity_matrix
from kvsim.simulator import SimulatorConfig, run_simulation
from kvsim.trace import TraceRecord, generate_synthetic_trace


def test_simulation_deterministic_and_capacity_scales() -> None:
    records = generate_synthetic_trace(num_sessions=12, turns_per_session=4, seed=123)
    cfg_small = SimulatorConfig(policy="lru", capacity_pages=32, page_size=16)
    cfg_large = SimulatorConfig(policy="lru", capacity_pages=2048, page_size=16)

    res1 = run_simulation(records, cfg_small)
    res2 = run_simulation(records, cfg_small)
    res_large = run_simulation(records, cfg_large)

    assert res1.token_hit_rate == res2.token_hit_rate
    assert res1.evicted_pages == res2.evicted_pages
    assert res_large.token_hit_rate >= res1.token_hit_rate
    assert res_large.evicted_pages == 0


def test_concurrent_arrival_does_not_hit_uncomputed_kv_and_finish_caches_output() -> None:
    p_toks = list(range(1, 17))
    out_toks = list(range(101, 117))
    records = [
        # Request A runs from t=0 to t=100
        TraceRecord(
            "rA",
            "s1",
            0,
            arrival_ts_ms=0.0,
            finish_ts_ms=100.0,
            prompt_token_ids=p_toks,
            output_token_ids=out_toks,
            output_len=16,
        ),
        # Request B arrives at t=50 (while A is still in-flight!) -> must NOT hit A's uncomputed KV
        TraceRecord(
            "rB",
            "s2",
            0,
            arrival_ts_ms=50.0,
            finish_ts_ms=150.0,
            prompt_token_ids=p_toks,
            output_len=16,
        ),
        # Request C (turn 1 of s1) arrives at t=120 (after A finished at t=100) -> hits BOTH prompt + A's output!
        TraceRecord(
            "rC",
            "s1",
            1,
            arrival_ts_ms=120.0,
            finish_ts_ms=200.0,
            prompt_token_ids=p_toks + out_toks + list(range(201, 217)),
            output_len=16,
        ),
    ]
    res = run_simulation(records, SimulatorConfig(policy="lru", capacity_pages=32, page_size=16))
    by_id = {m.request_id: m for m in res.per_request}
    assert by_id["rB"].matched_tokens == 0
    assert by_id["rC"].matched_tokens == 32


def test_block_hashes_trace_supported() -> None:
    records = [
        TraceRecord("r1", "s1", 0, 0.0, block_hashes=[101, 102, 103], output_len=4),
        TraceRecord("r2", "s1", 1, 500.0, block_hashes=[101, 102, 104], output_len=4),
    ]
    res = run_simulation(records, SimulatorConfig(policy="lru", capacity_pages=16, page_size=16))
    assert res.total_prompt_pages == 6
    assert res.total_matched_pages == 2
    assert res.per_request[1].page_hit_rate == 2 / 3


def test_matrix_and_accuracy_evaluator() -> None:
    records = generate_synthetic_trace(num_sessions=10, turns_per_session=4, seed=99)
    matrix = run_policy_capacity_matrix(
        records,
        policies=("lru", "slru", "tlru", "priority"),
        capacities=(64, 256),
    )
    assert len(matrix.results) == 8

    sim_map = matrix.hit_rate_map("token")
    # Simulate ground truth within 0.5pp -> should be both passed and excellent
    gt_close = {k: max(0.0, v - 0.005) for k, v in sim_map.items()}
    summary_ok = compare_hit_rates(sim_map, gt_close)
    assert summary_ok.passed is True
    assert summary_ok.excellent is True
    assert summary_ok.avg_error_pp <= 0.51

    # Simulate one bad combination off by 6pp -> must fail max_pp<=5pp gate
    gt_bad = dict(sim_map)
    gt_bad[("lru", 64)] = max(0.0, gt_bad[("lru", 64)] - 0.06)
    summary_bad = compare_hit_rates(sim_map, gt_bad)
    assert summary_bad.passed is False
    assert summary_bad.max_error_pp >= 5.99


def test_cli_end_to_end(tmp_path: Path) -> None:
    trace_file = tmp_path / "cli_trace.jsonl"
    assert cli_main(["generate", "--out", str(trace_file), "--sessions", "6", "--turns", "3"]) == 0
    assert cli_main(["validate", str(trace_file)]) == 0
    assert cli_main(["sim", str(trace_file), "--policy", "slru", "--capacity-pages", "64"]) == 0
    assert (
        cli_main(
            [
                "matrix",
                str(trace_file),
                "--policies",
                "lru,slru,tlru,priority",
                "--capacities",
                "32,128",
            ]
        )
        == 0
    )
