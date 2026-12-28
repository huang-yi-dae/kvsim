"""Tests for RadixCache invariants and all four SGLang-aligned eviction policies."""

from kvsim.policies import create_policy
from kvsim.radix import RadixCache, chunk_tokens_to_pages


def test_page_alignment_partial_vs_full() -> None:
    tokens = list(range(20))
    full_only = chunk_tokens_to_pages(tokens, page_size=16, include_partial_page=False)
    with_partial = chunk_tokens_to_pages(tokens, page_size=16, include_partial_page=True)
    assert len(full_only) == 1
    assert full_only[0][1] == 16
    assert len(with_partial) == 2
    assert with_partial[1][1] == 4


def test_pinned_prefix_is_not_evicted() -> None:
    policy = create_policy("lru", capacity_pages=2)
    cache = RadixCache(capacity_pages=2, policy=policy, page_size=4)

    pages_a = [((1, 2, 3, 4), 4), ((5, 6, 7, 8), 4)]
    _, _, pinned_a = cache.match_and_insert(pages_a, now_ms=1.0, pin=True)
    assert cache.current_pages == 2

    pages_b = [((9, 10, 11, 12), 4)]
    _, _, pinned_b = cache.match_and_insert(pages_b, now_ms=2.0, pin=True)
    assert cache.evicted_pages == 0
    assert cache.oversubscribed_inserts == 1
    assert cache.current_pages == 3

    cache.unpin_nodes(pinned_a, now_ms=3.0)
    assert cache.current_pages == 2
    assert cache.evicted_pages == 1
    cache.unpin_nodes(pinned_b, now_ms=4.0)


def test_lru_evicts_oldest_leaf_then_parent() -> None:
    policy = create_policy("lru", capacity_pages=2)
    cache = RadixCache(capacity_pages=2, policy=policy, page_size=2)

    cache.match_and_insert([((1, 2), 2), ((3, 4), 2)], now_ms=1.0, pin=False)
    assert cache.current_pages == 2

    cache.match_and_insert([((5, 6), 2)], now_ms=2.0, pin=False)
    assert cache.current_pages == 2
    m_pages, _, _ = cache.match_and_insert([((1, 2), 2)], now_ms=3.0, pin=False)
    assert m_pages == 1


def test_slru_protects_reused_page_by_hit_count_threshold() -> None:
    policy = create_policy("slru", capacity_pages=2, protected_threshold=2)
    cache = RadixCache(capacity_pages=2, policy=policy, page_size=2)

    # Insert A (access_count=1 -> probation), hit A again (access_count=2 -> protected)
    cache.match_and_insert([((1, 1), 2)], now_ms=1.0, pin=False)
    cache.match_and_insert([((1, 1), 2)], now_ms=2.0, pin=False)

    # Insert B at t=5 (more recent, but access_count=1 -> probation)
    cache.match_and_insert([((2, 2), 2)], now_ms=5.0, pin=False)

    # Insert C at t=6 -> SLRU must evict B (probation), NOT A (protected)
    cache.match_and_insert([((3, 3), 2)], now_ms=6.0, pin=False)

    hit_a, _, _ = cache.match_and_insert([((1, 1), 2)], now_ms=7.0, pin=False)
    assert hit_a == 1


def test_tlru_tail_optimized_evicts_tel_safe_tail_before_older_branch() -> None:
    # With threshold=2 and next_prompt_estimate=0:
    # - Branch B (t=1, 4 tokens): budget=max(4-2,0)=2, cached_without=0 < 2 -> NOT TEL-safe.
    # - Branch A (t=10, 4+2=6 tokens): tail leaf has L=6, budget=4, cached_without=4 >= 4 -> TEL-safe.
    # Eviction must drop Branch A's TEL-safe tail before touching older Branch B.
    policy = create_policy("tlru", capacity_pages=3, tlru_threshold=2, tlru_next_prompt_estimate=0)
    cache = RadixCache(capacity_pages=3, policy=policy, page_size=4, include_partial_page=True)

    cache.match_and_insert([((1, 2, 3, 4), 4)], now_ms=1.0, pin=False)
    cache.match_and_insert([((5, 6, 7, 8), 4), ((9, 10), 2)], now_ms=10.0, pin=False)
    assert cache.current_pages == 3

    cache.match_and_insert([((11, 12, 13, 14), 4)], now_ms=20.0, pin=False)
    hit_b, _, _ = cache.match_and_insert([((1, 2, 3, 4), 4)], now_ms=21.0, pin=False)
    assert hit_b == 1


def test_priority_both_directions() -> None:
    # Default (matches SGLang PriorityStrategy): smaller numeric priority evicted first
    p_high_first = create_policy("priority", capacity_pages=2, low_priority_values_first=False)
    c1 = RadixCache(capacity_pages=2, policy=p_high_first, page_size=2, low_priority_values_first=False)
    c1.match_and_insert([((1, 1), 2)], now_ms=1.0, priority=10.0, pin=False)
    c1.match_and_insert([((2, 2), 2)], now_ms=5.0, priority=1.0, pin=False)
    c1.match_and_insert([((3, 3), 2)], now_ms=6.0, priority=5.0, pin=False)
    hit_10, _, _ = c1.match_and_insert([((1, 1), 2)], now_ms=7.0, priority=10.0, pin=False)
    assert hit_10 == 1

    # Optional inverted mode (0 = most urgent, 100 = least urgent -> evict 100 first)
    p_low_first = create_policy("priority", capacity_pages=2, low_priority_values_first=True)
    c2 = RadixCache(capacity_pages=2, policy=p_low_first, page_size=2, low_priority_values_first=True)
    c2.match_and_insert([((1, 1), 2)], now_ms=1.0, priority=0.0, pin=False)
    c2.match_and_insert([((2, 2), 2)], now_ms=5.0, priority=100.0, pin=False)
    c2.match_and_insert([((3, 3), 2)], now_ms=6.0, priority=50.0, pin=False)
    hit_0, _, _ = c2.match_and_insert([((1, 1), 2)], now_ms=7.0, priority=0.0, pin=False)
    assert hit_0 == 1
