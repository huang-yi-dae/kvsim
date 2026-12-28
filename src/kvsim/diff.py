"""Per-request white-box diff auditor for calibrating kvsim against real SGLang traces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

from kvsim.replayer import ReplayRecord, aggregate_replay_hit_rate
from kvsim.simulator import SimulationResult


@dataclass(slots=True)
class RequestDiff:
    """Single-request discrepancy between simulator and real replay."""

    request_id: str
    session_id: str
    turn_idx: int
    prompt_tokens: int
    sim_cached_tokens: int
    real_cached_tokens: int
    delta_tokens: int
    abs_error_pp: float


@dataclass(slots=True)
class DiffReport:
    """White-box diagnostic summary pinpointing where and why simulation drifts."""

    num_compared: int
    sim_overall_hit_rate: float
    real_overall_hit_rate: float
    overall_error_pp: float
    mean_req_error_pp: float
    max_req_error_pp: float
    overestimate_count: int
    underestimate_count: int
    first_divergence: Optional[RequestDiff]
    top_divergences: List[RequestDiff]
    diagnostic_hint: str


def audit_simulation_vs_replay(
    sim_result: SimulationResult,
    replay_records: Sequence[ReplayRecord],
    *,
    tolerance_tokens: int = 0,
    top_k: int = 5,
) -> DiffReport:
    """Compare simulated per-request hits with ground-truth replay observations."""
    replay_map = {r.request_id: r for r in replay_records if r.status == "ok"}
    diffs: List[RequestDiff] = []
    first_div: Optional[RequestDiff] = None
    over_cnt = 0
    under_cnt = 0

    for m in sim_result.per_request:
        real = replay_map.get(m.request_id)
        if real is None:
            continue
        delta = m.matched_tokens - real.cached_tokens
        denom = max(1, real.prompt_tokens)
        err_pp = abs(delta) / denom * 100.0
        d = RequestDiff(
            request_id=m.request_id,
            session_id=m.session_id,
            turn_idx=m.turn_idx,
            prompt_tokens=real.prompt_tokens,
            sim_cached_tokens=m.matched_tokens,
            real_cached_tokens=real.cached_tokens,
            delta_tokens=delta,
            abs_error_pp=err_pp,
        )
        diffs.append(d)
        if delta > tolerance_tokens:
            over_cnt += 1
            if first_div is None:
                first_div = d
        elif delta < -tolerance_tokens:
            under_cnt += 1
            if first_div is None:
                first_div = d

    if not diffs:
        raise ValueError("No overlapping request_ids between simulation and replay records")

    sim_total_prompt = sum(d.prompt_tokens for d in diffs)
    sim_hr = (
        sum(d.sim_cached_tokens for d in diffs) / sim_total_prompt
        if sim_total_prompt > 0
        else 0.0
    )
    real_hr = (
        sum(d.real_cached_tokens for d in diffs) / sim_total_prompt
        if sim_total_prompt > 0
        else 0.0
    )
    overall_err_pp = abs(sim_hr - real_hr) * 100.0
    mean_err = sum(d.abs_error_pp for d in diffs) / len(diffs)
    max_err = max(d.abs_error_pp for d in diffs)
    top_divs = sorted(diffs, key=lambda d: (-d.abs_error_pp, d.request_id))[:top_k]

    if overall_err_pp == 0.0 and first_div is None:
        hint = "Exact 0.00pp alignment across all requests."
    elif over_cnt > under_cnt * 2:
        hint = (
            "Simulator systematically OVERESTIMATES hits: check whether real server "
            "evicts earlier (smaller effective KV pool, decode KV occupancy, or partial-page mismatch)."
        )
    elif under_cnt > over_cnt * 2:
        hint = (
            "Simulator systematically UNDERESTIMATES hits: check include_partial_page, "
            "page_size alignment, or overly aggressive pinning/eviction."
        )
    else:
        hint = (
            "Mixed over/under-estimation: inspect first_divergence to align eviction tie-breaks "
            "or concurrent finish/arrival event ordering."
        )

    return DiffReport(
        num_compared=len(diffs),
        sim_overall_hit_rate=sim_hr,
        real_overall_hit_rate=real_hr,
        overall_error_pp=overall_err_pp,
        mean_req_error_pp=mean_err,
        max_req_error_pp=max_err,
        overestimate_count=over_cnt,
        underestimate_count=under_cnt,
        first_divergence=first_div,
        top_divergences=top_divs,
        diagnostic_hint=hint,
    )
