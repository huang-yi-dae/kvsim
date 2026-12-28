"""Tests for trace schema, JSONL I/O, validation, and synthetic generation."""

from pathlib import Path

from kvsim.trace import (
    TraceRecord,
    generate_synthetic_trace,
    load_trace_jsonl,
    save_trace_jsonl,
    validate_trace,
)


def test_synthetic_trace_roundtrip_and_valid(tmp_path: Path) -> None:
    records = generate_synthetic_trace(num_sessions=6, turns_per_session=3, seed=7)
    assert len(records) == 18
    assert validate_trace(records) == []

    trace_path = tmp_path / "trace.jsonl"
    save_trace_jsonl(records, trace_path)
    loaded = load_trace_jsonl(trace_path)
    assert loaded == records


def test_validate_trace_catches_errors() -> None:
    bad_records = [
        TraceRecord(
            request_id="r1",
            session_id="s1",
            turn_idx=0,
            arrival_ts_ms=100.0,
            prompt_token_ids=[1, 2, 3],
        ),
        # Duplicate request_id + non-monotonic arrival + missing tokens/hashes + bad ttl
        TraceRecord(
            request_id="r1",
            session_id="s1",
            turn_idx=-1,
            arrival_ts_ms=50.0,
            ttl_ms=-10.0,
            finish_ts_ms=10.0,
        ),
    ]
    errors = validate_trace(bad_records)
    assert len(errors) >= 5
    joined = "\n".join(errors)
    assert "duplicate request_id" in joined
    assert "non-monotonic arrival_ts_ms" in joined
    assert "must provide either prompt_token_ids or block_hashes" in joined
    assert "ttl_ms must be positive" in joined
    assert "finish_ts_ms" in joined
