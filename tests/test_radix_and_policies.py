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
    # threshold=4 tokens, page_size=4 -> a 2-page (8-token) branch has budget=4,
    # so its 2nd page (cached_without_this_node=4 >= 4) is TEL-safe!
    policy = create_policy("tlru", capacity_pages=3, tlru_threshold=4, tlru_next_prompt_estimate=0)
    cache = RadixCache(capacity_pages=3, policy=policy, page_size=4)

    # Branch A: 1 page (4 tokens), older (t=1). budget = max(4-4, 0) = 0, cached_without=0 -> TEL-safe
    # Actually let's use threshold=4 with Branch A = 2 pages (8 tok, budget=4) at t=10 (newer)
    # and Branch B = 1 page (4 tok, budget=0? wait: use next_prompt_estimate=4 -> budget=L)
    # Let's pick threshold=4, next_prompt_estimate=0:
    # Branch A (older, t=1): 1 page (4 tok) -> L=4, budget=0, cached_without=0 -> TEL-safe.
    # Better: threshold=4, next_prompt_estimate=2:
    #   Branch B (older, t=1): 1 page (4 tok) -> L=4, budget=max(4+2-4,0)=2, cached_without=0 < 2 -> NOT TEL-safe!
    #   Branch A (newer, t=10): 2 pages (8 tok) -> leaf P2 has L=8, budget=max(8+2-4,0)=6,
    #       Wait: cached_without(P2)=4 < 6 -> still not TEL-safe; make threshold=6, next_prompt_estimate=2:
    #       Branch B (1 page, 4 tok): budget = max(4+2-6, 0) = 0 -> use page_size=4, threshold=4, Q_hat=0:
    #       Let Branch B have 2 pages of 4? No, simpler: threshold=4, Q_hat=2 -> budget = L - 2.
    #       For a 1-page branch (4 tok): cached_without = 0 < budget=2 -> PROTECTED (not TEL-safe).
    #       For a 2-page branch where tail page has 2 tokens? No, with equal page_size=4,
    #       cached_without = L - 4, while budget = L + Q_hat - threshold.
    #       TEL-safe iff (L - 4) >= (L + Q_hat - threshold) iff threshold - Q_hat >= 4!
    #       When threshold=8, Q_hat=4 -> threshold-Q_hat=4:
    #         - 1-page branch (L=4): budget=0, cached_without=0 >= 0 (TEL-safe)
    #       When Branch A has L=12 (3 pages, leaf trimmed once -> remaining 2 pages still have L=12!):
    #       Even cleaner: test high-water L non-shrinking AND TEL-safe phase 1 vs phase 2!
    policy = create_policy("tlru", capacity_pages=3, tlru_threshold=8, tlru_next_prompt_estimate=0)
    cache = RadixCache(capacity_pages=3, policy=policy, page_size=4)

    # Branch A (newer, t=10): 2 pages -> P1 (4 tok), P2 (8 tok, L=8, budget=0, cached_without=4 >= 0 -> TEL-safe)
    # Branch B (older, t=1): 1 page -> B1 (4 tok, L=4, budget=0, cached_without=0 >= 0 -> TEL-safe)
    # To make Branch B NOT TEL-safe while Branch A IS TEL-safe:
    # Set threshold=4, Q_hat=0, page_size=4:
    #   Branch B (1 page of 4 tok): L=4, budget=0, cached_without=0 -> TEL-safe.
    #   Wait: if page_size=4, threshold=2, Q_hat=0 -> budget = L - 2, cached_without = L - 4 < L - 2 (not TEL-safe).
    #   If a node has num_tokens=2 (partial tail page) on a 6-token branch:
    #     L=6, budget=max(6-2,0)=4, cached_without=4 >= 4 -> TEL-safe!
    cache = RadixCache(
        capacity_pages=3,
        policy=create_policy("tlru", capacity_pages=3, tlru_threshold=2, tlru_next_prompt_estimate=0),
        page_size=4,
        include_partial_page=True,
    )
    # Older Branch B (t=1): 1 full page (4 tok) -> budget=2, cached_without=0 < 2 -> NOT TEL-safe
    cache.match_and_insert([((1, 2, 3, 4), 4)], now_ms=1.0, pin=False)
    # Newer Branch A (t=10): 1 full page (4 tok) + 1 tail page (2 tok) -> tail has L=6, budget=4, cached_without=4 >= 4 -> TEL-safe!
    cache.match_and_insert([((5, 6, 7, 8), 4), ((9, 10), 2)], now_ms=10.0, pin=False)
    assert cache.current_pages == 3

    # Insert C at t=20 -> TLRU must evict newer Branch A's TEL-safe tail page, NOT older Branch B!
    cache.match_and_insert([((11, 12, 13, 14), 4)], now_ms=20.0, pin=False)
    hit_b, _, _ = cache.match_and_insert([((1, 2, 3, 4), 4)], now_ms=21.0, pin=False)
    assert hit_b == 1


def test_priority_both_directions() -> None:
    # Default: smaller numeric priority evicted first
    p_high_first = create_policy("priority", capacity_pages=2, low_priority_values_first=False)
    c1 = RadixCache(capacity_pages=2, policy=p_high_first, page_size=2, low_priority_values_first=False)
    c1.match_and_insert([((1, 1), 2)], now_ms=1.0, priority=10.0, pin=False)
    c1.match_and_insert([((2, 2), 2)], now_ms=5.0, priority=1.0, pin=False)
    c1.match_and_insert([((3, 3), 2)], now_ms=6.0, priority=5.0, pin=False)
    hit_10, _, _ = c1.match_and_insert([((1, 1), 2)], now_ms=7.0, priority=10.0, pin=False)
    assert hit_10 == 1

    # low_priority_values_first=True (0 = most urgent, 100 = least urgent -> evict 100 first)
    p_low_first = create_policy("priority", capacity_pages=2, low_priority_values_first=True)
    c2 = RadixCache(capacity_pages=2, policy=p_low_first, page_size=2, low_priority_values_first=True)
    c2.match_and_insert([((1, 1), 2)], now_ms=1.0, priority=0.0, pin=False)
    c2.match_and_insert([((2, 2), 2)], now_ms=5.0, priority=100.0, pin=False)
    c2.match_and_insert([((3, 3), 2)], now_ms=6.0, priority=50.0, pin=False)
    hit_0, _, _ = c2.match_and_insert([((1, 1), 2)], now_ms=7.0, priority=0.0, pin=False)
    assert hit_0 == 1
