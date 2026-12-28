"""Closed-loop trace replayer for SGLang / OpenAI-compatible servers (with offline mock backend)."""

from __future__ import annotations

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence

from kvsim.simulator import SimulatorConfig, run_simulation
from kvsim.trace import TraceRecord


@dataclass(slots=True)
class ReplayRecord:
    """Ground-truth per-request observation collected from a live or mock inference server."""

    request_id: str
    session_id: str
    turn_idx: int
    send_ts_ms: float
    finish_ts_ms: float
    prompt_tokens: int
    cached_tokens: int
    output_tokens: int
    ttft_ms: Optional[float] = None
    status: str = "ok"
    error: Optional[str] = None

    @property
    def token_hit_rate(self) -> float:
        return self.cached_tokens / self.prompt_tokens if self.prompt_tokens > 0 else 0.0

    def to_dict(self) -> dict:
        data = asdict(self)
        return {k: v for k, v in data.items() if v is not None}

    @classmethod
    def from_dict(cls, data: dict) -> "ReplayRecord":
        return cls(
            request_id=str(data["request_id"]),
            session_id=str(data["session_id"]),
            turn_idx=int(data.get("turn_idx", 0)),
            send_ts_ms=float(data["send_ts_ms"]),
            finish_ts_ms=float(data["finish_ts_ms"]),
            prompt_tokens=int(data["prompt_tokens"]),
            cached_tokens=int(data["cached_tokens"]),
            output_tokens=int(data.get("output_tokens", 0)),
            ttft_ms=float(data["ttft_ms"]) if data.get("ttft_ms") is not None else None,
            status=str(data.get("status", "ok")),
            error=str(data["error"]) if data.get("error") is not None else None,
        )


def save_replay_jsonl(records: Iterable[ReplayRecord], path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")


def load_replay_jsonl(path: str | Path) -> List[ReplayRecord]:
    records: List[ReplayRecord] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            records.append(ReplayRecord.from_dict(json.loads(line)))
    return records


def aggregate_replay_hit_rate(records: Sequence[ReplayRecord]) -> float:
    """Compute overall token hit rate using the exact same formula as kvsim.simulator."""
    total_prompt = sum(r.prompt_tokens for r in records if r.status == "ok")
    total_cached = sum(r.cached_tokens for r in records if r.status == "ok")
    return total_cached / total_prompt if total_prompt > 0 else 0.0


def _sglang_generate_transport(
    base_url: str,
    timeout_s: float = 120.0,
    origin_perf_s: Optional[float] = None,
) -> Callable[[TraceRecord], ReplayRecord]:
    """Build an HTTP transport targeting SGLang's native ``/generate`` endpoint."""
    endpoint = base_url.rstrip("/") + "/generate"
    ref_s = origin_perf_s if origin_perf_s is not None else time.perf_counter()

    def _send(rec: TraceRecord) -> ReplayRecord:
        if rec.prompt_token_ids is None:
            raise ValueError(
                f"Request {rec.request_id} has block_hashes only; live SGLang /generate "
                "replay requires prompt_token_ids."
            )
        t0 = (time.perf_counter() - ref_s) * 1000.0
        payload = {
            "input_ids": rec.prompt_token_ids,
            "sampling_params": {
                "max_new_tokens": max(1, rec.output_len),
                "temperature": 0.0,
                "ignore_eos": True,
            },
        }
        if rec.priority != 0.0:
            payload["priority"] = int(rec.priority)
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            t1 = (time.perf_counter() - ref_s) * 1000.0
            meta = body.get("meta_info", {})
            prompt_tokens = int(meta.get("prompt_tokens", len(rec.prompt_token_ids)))
            cached_tokens = int(meta.get("cached_tokens", 0))
            out_tokens = int(meta.get("completion_tokens", rec.output_len))
            return ReplayRecord(
                request_id=rec.request_id,
                session_id=rec.session_id,
                turn_idx=rec.turn_idx,
                send_ts_ms=t0,
                finish_ts_ms=t1,
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                output_tokens=out_tokens,
                status="ok",
            )
        except Exception as exc:
            t1 = (time.perf_counter() - ref_s) * 1000.0
            return ReplayRecord(
                request_id=rec.request_id,
                session_id=rec.session_id,
                turn_idx=rec.turn_idx,
                send_ts_ms=t0,
                finish_ts_ms=t1,
                prompt_tokens=len(rec.prompt_token_ids),
                cached_tokens=0,
                output_tokens=0,
                status="error",
                error=str(exc),
            )

    return _send


def replay_mock(
    records: Sequence[TraceRecord],
    *,
    config: Optional[SimulatorConfig] = None,
    cached_token_bias: int = 0,
) -> List[ReplayRecord]:
    """Generate synthetic ground-truth replay logs locally without a GPU server.

    Optionally injects a controlled ``cached_token_bias`` to test the white-box
    diff auditor and accuracy gate end-to-end.
    """
    sim = run_simulation(records, config or SimulatorConfig())
    out: List[ReplayRecord] = []
    for m in sim.per_request:
        cached = max(0, min(m.prompt_tokens, m.matched_tokens + cached_token_bias))
        out.append(
            ReplayRecord(
                request_id=m.request_id,
                session_id=m.session_id,
                turn_idx=m.turn_idx,
                send_ts_ms=m.arrival_ts_ms,
                finish_ts_ms=m.finish_ts_ms,
                prompt_tokens=m.prompt_tokens,
                cached_tokens=cached,
                output_tokens=max(0, int((m.finish_ts_ms - m.arrival_ts_ms) / 15.0)),
                ttft_ms=max(1.0, (m.prompt_tokens - cached) * 0.15 + 10.0),
                status="ok",
            )
        )
    return out


class ClosedLoopReplayer:
    """Time-paced closed-loop trace replayer against a live SGLang endpoint."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:30000",
        *,
        speedup: float = 1.0,
        max_concurrency: int = 16,
        timeout_s: float = 120.0,
        transport: Optional[Callable[[TraceRecord], ReplayRecord]] = None,
    ) -> None:
        if speedup <= 0:
            raise ValueError("speedup must be positive")
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be positive")
        self.base_url = base_url
        self.speedup = speedup
        self.max_concurrency = max_concurrency
        self._transport = transport or _sglang_generate_transport(base_url, timeout_s=timeout_s)

    def replay(self, records: Sequence[TraceRecord]) -> List[ReplayRecord]:
        """Replay sessions in true closed-loop order (turn k+1 waits for turn k of same session)."""
        if not records:
            return []
        ordered = sorted(records, key=lambda r: (r.arrival_ts_ms, r.request_id))
        t0_trace = ordered[0].arrival_ts_ms
        t0_wall = time.perf_counter()

        sessions: dict[str, List[TraceRecord]] = {}
        for rec in ordered:
            sessions.setdefault(rec.session_id, []).append(rec)
        for sess_recs in sessions.values():
            sess_recs.sort(key=lambda r: (r.turn_idx, r.arrival_ts_ms))

        def _run_session(sess_recs: List[TraceRecord]) -> List[ReplayRecord]:
            sess_out: List[ReplayRecord] = []
            prev_orig_ts: Optional[float] = None
            for idx, rec in enumerate(sess_recs):
                if idx == 0:
                    target_delay_s = max(0.0, (rec.arrival_ts_ms - t0_trace) / 1000.0 / self.speedup)
                    sleep_s = target_delay_s - (time.perf_counter() - t0_wall)
                else:
                    assert prev_orig_ts is not None
                    sleep_s = max(0.0, (rec.arrival_ts_ms - prev_orig_ts) / 1000.0 / self.speedup)
                if sleep_s > 0:
                    time.sleep(sleep_s)
                sess_out.append(self._transport(rec))
                prev_orig_ts = rec.arrival_ts_ms
            return sess_out

        results: List[ReplayRecord] = []
        with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
            futures = [pool.submit(_run_session, s_recs) for s_recs in sessions.values()]
            for fut in as_completed(futures):
                results.extend(fut.result())

        order_map = {rec.request_id: idx for idx, rec in enumerate(ordered)}
        results.sort(key=lambda r: order_map.get(r.request_id, 0))
        return results
