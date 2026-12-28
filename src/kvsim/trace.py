"""Standardized multi-turn KV Cache trace schema, validation, and synthetic generator."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence


@dataclass(slots=True)
class TraceRecord:
    """Single inference request in a replayable multi-turn trace.

    Either ``prompt_token_ids`` or ``block_hashes`` must be provided.
    Using ``prompt_token_ids`` allows exact page_size experimentation;
    ``block_hashes`` supports privacy-preserving pre-chunked traces.
    """

    request_id: str
    session_id: str
    turn_idx: int
    arrival_ts_ms: float
    prompt_token_ids: Optional[List[int]] = None
    block_hashes: Optional[List[int]] = None
    output_len: int = 0
    priority: float = 0.0
    ttl_ms: Optional[float] = None
    finish_ts_ms: Optional[float] = None

    def to_dict(self) -> dict:
        data = asdict(self)
        return {k: v for k, v in data.items() if v is not None}

    @classmethod
    def from_dict(cls, data: dict) -> "TraceRecord":
        return cls(
            request_id=str(data["request_id"]),
            session_id=str(data["session_id"]),
            turn_idx=int(data.get("turn_idx", 0)),
            arrival_ts_ms=float(data["arrival_ts_ms"]),
            prompt_token_ids=(
                [int(t) for t in data["prompt_token_ids"]]
                if data.get("prompt_token_ids") is not None
                else None
            ),
            block_hashes=(
                [int(b) for b in data["block_hashes"]]
                if data.get("block_hashes") is not None
                else None
            ),
            output_len=int(data.get("output_len", 0)),
            priority=float(data.get("priority", 0.0)),
            ttl_ms=(
                float(data["ttl_ms"]) if data.get("ttl_ms") is not None else None
            ),
            finish_ts_ms=(
                float(data["finish_ts_ms"])
                if data.get("finish_ts_ms") is not None
                else None
            ),
        )


def validate_trace(records: Sequence[TraceRecord]) -> List[str]:
    """Validate trace schema, monotonic timestamps, and field invariants.

    Returns a list of error messages (empty list means valid).
    """
    errors: List[str] = []
    seen_ids: set[str] = set()
    prev_arrival: Optional[float] = None

    for idx, rec in enumerate(records):
        if not rec.request_id:
            errors.append(f"Row {idx}: empty request_id")
        elif rec.request_id in seen_ids:
            errors.append(f"Row {idx}: duplicate request_id '{rec.request_id}'")
        else:
            seen_ids.add(rec.request_id)

        if not rec.session_id:
            errors.append(f"Row {idx}: empty session_id")

        if rec.turn_idx < 0:
            errors.append(f"Row {idx}: negative turn_idx ({rec.turn_idx})")

        if rec.arrival_ts_ms < 0:
            errors.append(f"Row {idx}: negative arrival_ts_ms ({rec.arrival_ts_ms})")

        if prev_arrival is not None and rec.arrival_ts_ms < prev_arrival:
            errors.append(
                f"Row {idx}: non-monotonic arrival_ts_ms "
                f"({rec.arrival_ts_ms} < {prev_arrival})"
            )
        prev_arrival = rec.arrival_ts_ms

        if rec.prompt_token_ids is None and rec.block_hashes is None:
            errors.append(
                f"Row {idx}: must provide either prompt_token_ids or block_hashes"
            )
        if rec.prompt_token_ids is not None and len(rec.prompt_token_ids) == 0:
            errors.append(f"Row {idx}: prompt_token_ids cannot be empty")
        if rec.block_hashes is not None and len(rec.block_hashes) == 0:
            errors.append(f"Row {idx}: block_hashes cannot be empty")

        if rec.output_len < 0:
            errors.append(f"Row {idx}: negative output_len ({rec.output_len})")

        if rec.ttl_ms is not None and rec.ttl_ms <= 0:
            errors.append(f"Row {idx}: ttl_ms must be positive ({rec.ttl_ms})")

        if rec.finish_ts_ms is not None and rec.finish_ts_ms < rec.arrival_ts_ms:
            errors.append(
                f"Row {idx}: finish_ts_ms ({rec.finish_ts_ms}) < "
                f"arrival_ts_ms ({rec.arrival_ts_ms})"
            )

    return errors


def load_trace_jsonl(path: str | Path) -> List[TraceRecord]:
    """Load trace records from a JSONL file."""
    records: List[TraceRecord] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no}: {exc}") from exc
            records.append(TraceRecord.from_dict(obj))
    return records


def save_trace_jsonl(records: Iterable[TraceRecord], path: str | Path) -> None:
    """Save trace records to a JSONL file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")


def generate_synthetic_trace(
    num_sessions: int = 24,
    turns_per_session: int = 5,
    shared_sys_tokens: int = 64,
    turn_delta_tokens: int = 48,
    num_sys_templates: int = 3,
    inter_turn_ms: tuple[float, float] = (800.0, 4000.0),
    seed: int = 42,
) -> List[TraceRecord]:
    """Generate a realistic multi-turn trace with shared system prefixes and varied priorities/TTLs.

    Useful for unit testing, local CPU benchmarking, and stress-testing eviction semantics
    before calibrating against real SGLang traces.
    """
    rng = random.Random(seed)

    # Create a few shared system-prompt templates (common in Agent / multi-tenant workloads)
    templates: List[List[int]] = []
    for t_idx in range(max(1, num_sys_templates)):
        base = 10_000 * (t_idx + 1)
        templates.append([base + i for i in range(shared_sys_tokens)])

    events: List[TraceRecord] = []
    next_unique_tok = 1_000_000

    for s_idx in range(num_sessions):
        session_id = f"sess-{s_idx:03d}"
        sys_prefix = list(templates[s_idx % len(templates)])
        history = list(sys_prefix)

        # Assign session-level priority and TTL to exercise Priority and TLRU policies
        priority = float(rng.choice([1.0, 2.0, 5.0]))
        ttl_ms = float(rng.choice([5_000.0, 15_000.0, 30_000.0]))
        t_cur = rng.uniform(0.0, 3000.0)

        for turn in range(turns_per_session):
            delta = [next_unique_tok + i for i in range(turn_delta_tokens)]
            next_unique_tok += turn_delta_tokens
            history = history + delta
            out_len = rng.randint(16, 64)

            events.append(
                TraceRecord(
                    request_id=f"{session_id}-t{turn}",
                    session_id=session_id,
                    turn_idx=turn,
                    arrival_ts_ms=round(t_cur, 2),
                    prompt_token_ids=list(history),
                    output_len=out_len,
                    priority=priority,
                    ttl_ms=ttl_ms,
                )
            )
            # Simulate assistant response tokens appended to next turn's history
            resp_tokens = [next_unique_tok + i for i in range(out_len)]
            next_unique_tok += out_len
            history = history + resp_tokens

            t_cur += rng.uniform(inter_turn_ms[0], inter_turn_ms[1])

    events.sort(key=lambda r: (r.arrival_ts_ms, r.request_id))
    return events
