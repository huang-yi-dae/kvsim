"""Pure-CPU discrete-event KV Cache simulator."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

from kvsim.policies import create_policy
from kvsim.radix import PageKey, RadixCache, RadixNode, chunk_tokens_to_pages
from kvsim.trace import TraceRecord

_EVENT_FINISH = 0
_EVENT_ARRIVAL = 1


@dataclass(slots=True)
class SimulatorConfig:
    """Configuration for a pure-CPU RadixCache simulation run."""

    policy: str = "lru"
    capacity_pages: int = 256
    page_size: int = 16
    include_partial_page: bool = False
    enable_pinning: bool = True
    protected_threshold: int = 2
    tlru_threshold: int = 64
    tlru_next_prompt_estimate: int = 0
    low_priority_values_first: bool = False
    # Simple service-time model used when finish_ts_ms is absent in the trace
    base_overhead_ms: float = 10.0
    prefill_ms_per_token: float = 0.15
    decode_ms_per_token: float = 12.0


@dataclass(slots=True)
class RequestMetrics:
    """Per-request simulation metrics for white-box diff auditing."""

    request_id: str
    session_id: str
    turn_idx: int
    arrival_ts_ms: float
    finish_ts_ms: float
    prompt_tokens: int
    prompt_pages: int
    matched_tokens: int
    matched_pages: int
    cache_pages_after: int

    @property
    def token_hit_rate(self) -> float:
        return self.matched_tokens / self.prompt_tokens if self.prompt_tokens > 0 else 0.0

    @property
    def page_hit_rate(self) -> float:
        return self.matched_pages / self.prompt_pages if self.prompt_pages > 0 else 0.0


@dataclass(slots=True)
class SimulationResult:
    """Aggregate and per-request outcomes of a simulation run."""

    policy: str
    capacity_pages: int
    page_size: int
    num_requests: int
    total_prompt_tokens: int
    total_matched_tokens: int
    total_prompt_pages: int
    total_matched_pages: int
    evicted_pages: int
    oversubscribed_inserts: int
    per_request: List[RequestMetrics]

    @property
    def token_hit_rate(self) -> float:
        return (
            self.total_matched_tokens / self.total_prompt_tokens
            if self.total_prompt_tokens > 0
            else 0.0
        )

    @property
    def page_hit_rate(self) -> float:
        return (
            self.total_matched_pages / self.total_prompt_pages
            if self.total_prompt_pages > 0
            else 0.0
        )


def _record_to_pages(
    record: TraceRecord,
    page_size: int,
    include_partial_page: bool,
) -> Tuple[List[Tuple[PageKey, int]], int]:
    """Convert a TraceRecord into (pages, total_prompt_tokens)."""
    if record.prompt_token_ids is not None:
        pages = chunk_tokens_to_pages(
            record.prompt_token_ids,
            page_size=page_size,
            include_partial_page=include_partial_page,
        )
        return pages, len(record.prompt_token_ids)
    if record.block_hashes is not None:
        pages = [(blk, page_size) for blk in record.block_hashes]
        return pages, len(record.block_hashes) * page_size
    raise ValueError(f"Request {record.request_id} has neither prompt_token_ids nor block_hashes")


def _estimate_finish_ts(
    record: TraceRecord,
    uncached_tokens: int,
    config: SimulatorConfig,
) -> float:
    if record.finish_ts_ms is not None:
        return record.finish_ts_ms
    dur = (
        config.base_overhead_ms
        + config.prefill_ms_per_token * max(0, uncached_tokens)
        + config.decode_ms_per_token * max(0, record.output_len)
    )
    return record.arrival_ts_ms + dur


def run_simulation(
    records: Sequence[TraceRecord],
    config: Optional[SimulatorConfig] = None,
) -> SimulationResult:
    """Run a deterministic discrete-event KV Cache simulation over ``records``."""
    cfg = config or SimulatorConfig()
    policy = create_policy(
        cfg.policy,
        cfg.capacity_pages,
        protected_threshold=cfg.protected_threshold,
        tlru_threshold=cfg.tlru_threshold,
        tlru_next_prompt_estimate=cfg.tlru_next_prompt_estimate,
        low_priority_values_first=cfg.low_priority_values_first,
    )
    cache = RadixCache(
        capacity_pages=cfg.capacity_pages,
        policy=policy,
        page_size=cfg.page_size,
        include_partial_page=cfg.include_partial_page,
        low_priority_values_first=cfg.low_priority_values_first,
    )

    # Event heap: (timestamp_ms, event_type, seq_id, payload)
    heap: List[Tuple[float, int, int, Any]] = []
    seq = 0
    for rec in records:
        heapq.heappush(heap, (rec.arrival_ts_ms, _EVENT_ARRIVAL, seq, rec))
        seq += 1

    per_request: List[RequestMetrics] = []
    total_prompt_tokens = 0
    total_matched_tokens = 0
    total_prompt_pages = 0
    total_matched_pages = 0

    while heap:
        now_ms, ev_type, _, payload = heapq.heappop(heap)
        if ev_type == _EVENT_FINISH:
            pinned_nodes, finish_pages, finish_priority = payload
            if cfg.enable_pinning and pinned_nodes:
                cache.unpin_nodes(pinned_nodes, now_ms)
            # Mirror SGLang _insert_cache on completion: insert full prompt + output pages
            cache.insert_pages(
                finish_pages, now_ms=now_ms, priority=finish_priority, pin=False
            )
            continue

        rec: TraceRecord = payload
        pages, prompt_tokens = _record_to_pages(
            rec,
            page_size=cfg.page_size,
            include_partial_page=cfg.include_partial_page,
        )
        # On arrival, only match and pin already-cached prefix so concurrent in-flight
        # requests do not prematurely hit uncomputed prefill KV of another running request.
        matched_pages, matched_tokens, pinned_nodes = cache.match_prefix(
            pages,
            now_ms=now_ms,
            priority=rec.priority,
            pin=cfg.enable_pinning,
        )
        uncached_tokens = max(0, prompt_tokens - matched_tokens)
        finish_ts = _estimate_finish_ts(rec, uncached_tokens, cfg)

        if rec.prompt_token_ids is not None and rec.output_token_ids:
            full_pages = chunk_tokens_to_pages(
                list(rec.prompt_token_ids) + list(rec.output_token_ids),
                page_size=cfg.page_size,
                include_partial_page=cfg.include_partial_page,
            )
        else:
            full_pages = pages

        heapq.heappush(
            heap,
            (finish_ts, _EVENT_FINISH, seq, (pinned_nodes, full_pages, rec.priority)),
        )
        seq += 1

        total_prompt_tokens += prompt_tokens
        total_matched_tokens += matched_tokens
        total_prompt_pages += len(pages)
        total_matched_pages += matched_pages

        per_request.append(
            RequestMetrics(
                request_id=rec.request_id,
                session_id=rec.session_id,
                turn_idx=rec.turn_idx,
                arrival_ts_ms=now_ms,
                finish_ts_ms=finish_ts,
                prompt_tokens=prompt_tokens,
                prompt_pages=len(pages),
                matched_tokens=matched_tokens,
                matched_pages=matched_pages,
                cache_pages_after=cache.current_pages,
            )
        )

    return SimulationResult(
        policy=cfg.policy,
        capacity_pages=cfg.capacity_pages,
        page_size=cfg.page_size,
        num_requests=len(per_request),
        total_prompt_tokens=total_prompt_tokens,
        total_matched_tokens=total_matched_tokens,
        total_prompt_pages=total_prompt_pages,
        total_matched_pages=total_matched_pages,
        evicted_pages=cache.evicted_pages,
        oversubscribed_inserts=cache.oversubscribed_inserts,
        per_request=per_request,
    )
