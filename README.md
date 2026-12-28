# kvsim

Pure-CPU discrete-event KV Cache simulator, standardized trace toolkit, closed-loop SGLang replayer, and white-box diff auditor modeled after **SGLang RadixCache** (built for AIHT 2027 Track 3.2).

## Key Features

- **Page-Aligned RadixTree (`kvsim.radix`)**: Models fixed-size paged KV blocks, configurable tail/partial-page caching, **in-flight reference-count pinning**, and strict **leaf-only eviction** invariants.
- **Four Plug-In Eviction Policies (`kvsim.policies`)** (aligned with `sglang/srt/mem_cache/evict_policy.py`):
  - `lru`: Least-Recently-Used leaf eviction (`LRUStrategy`).
  - `slru`: Segmented LRU using `access_count >= protected_threshold` (`SLRUStrategy`).
  - `tlru`: Tail-Optimized LRU (Zhang et al., arXiv:2510.15152, `TLRUStrategy`) tracking non-shrinking high-water branch history depth `L`.
  - `priority`: Priority-aware eviction (`PriorityStrategy`) supporting both priority directions (`--low-priority-values-first`).
- **Discrete-Event Pure-CPU Simulator (`kvsim.simulator`)**: Zero GPU dependencies; simulates concurrent arrival/finish timelines and outputs per-request metrics.
- **Closed-Loop Replayer & White-Box Diff Auditor (`kvsim.replayer`, `kvsim.diff`)**: Replays traces against SGLang `/generate` (or offline `--mock`) and pinpoints the exact first diverging request to drive calibration below 1pp.
- **Rubric-Aligned Evaluator (`kvsim.eval`)**: Runs `policy × capacity` matrices and reports `avg_error_pp`, `max_error_pp`, and pass (`avg ≤ 2pp`, `max ≤ 5pp`) / excellent (`avg ≤ 1pp`) checks.

## Quickstart

```bash
pip install -e ".[dev]"

# 1. Generate and validate a synthetic multi-turn trace
kvsim generate --out sample_trace.jsonl --sessions 24 --turns 5
kvsim validate sample_trace.jsonl

# 2. Run a single simulation or 4-policy x multi-capacity benchmark matrix
kvsim sim sample_trace.jsonl --policy slru --capacity-pages 128 --page-size 16
kvsim matrix sample_trace.jsonl --policies lru,slru,tlru,priority --capacities 64,128,256,512

# 3. Replay (offline mock or live --base-url http://127.0.0.1:30000) and run white-box diff audit
kvsim replay sample_trace.jsonl --out replay.jsonl --mock --policy slru --capacity-pages 128
kvsim diff sample_trace.jsonl replay.jsonl --policy slru --capacity-pages 128

# 4. Run unit tests
pytest
```
