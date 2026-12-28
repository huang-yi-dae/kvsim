"""Plug-in KV Cache eviction policies aligned with SGLang's ``evict_policy.py``:
LRU, SLRU, TLRU (Tail-Optimized LRU, arXiv:2510.15152), and Priority.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Dict, Optional

if TYPE_CHECKING:
    from kvsim.radix import RadixNode


class EvictionPolicy(ABC):
    """Abstract base class for leaf-level RadixCache eviction policies.

    All policies share the same RadixTree & ref-count pinning substrate and
    only operate over the set of currently evictable leaves (ref_count == 0
    and len(children) == 0).
    """

    name: str = "base"

    def __init__(self, capacity_pages: int) -> None:
        self.capacity_pages = capacity_pages
        self._evictable: Dict[int, "RadixNode"] = {}

    def on_insert(self, node: "RadixNode", now_ms: float) -> None:
        """Called once when a new page node is inserted into the cache."""

    def on_access(self, node: "RadixNode", now_ms: float) -> None:
        """Called when an existing cached page node is hit by a request."""

    def mark_evictable(self, node: "RadixNode") -> None:
        """Register a node as an evictable leaf."""
        self._evictable[node.node_id] = node

    def unmark_evictable(self, node: "RadixNode") -> None:
        """Remove a node from the evictable set (pinned or gained a child)."""
        self._evictable.pop(node.node_id, None)

    def on_evict(self, node: "RadixNode") -> None:
        """Clean up policy metadata after a node is evicted."""
        self._evictable.pop(node.node_id, None)

    @abstractmethod
    def select_victim(self, now_ms: float) -> Optional["RadixNode"]:
        """Return the next evictable leaf to evict, or None if none exist."""


class LRUPolicy(EvictionPolicy):
    """Standard Least-Recently-Used leaf eviction (matches SGLang ``LRUStrategy``)."""

    name = "lru"

    def select_victim(self, now_ms: float) -> Optional["RadixNode"]:
        if not self._evictable:
            return None
        return min(
            self._evictable.values(),
            key=lambda n: (n.last_access_ts, n.node_id),
        )


class SLRUPolicy(EvictionPolicy):
    """Segmented LRU matching SGLang ``SLRUStrategy``.

    - Segment 0 (Probationary): ``access_count < protected_threshold``
    - Segment 1 (Protected): ``access_count >= protected_threshold``
    Evicts probationary leaves in LRU order before touching protected leaves.
    """

    name = "slru"

    def __init__(self, capacity_pages: int, protected_threshold: int = 2) -> None:
        super().__init__(capacity_pages)
        if protected_threshold < 1:
            raise ValueError("protected_threshold must be >= 1")
        self.protected_threshold = protected_threshold

    def select_victim(self, now_ms: float) -> Optional["RadixNode"]:
        if not self._evictable:
            return None
        return min(
            self._evictable.values(),
            key=lambda n: (
                1 if n.access_count >= self.protected_threshold else 0,
                n.last_access_ts,
                n.node_id,
            ),
        )


class TLRUPolicy(EvictionPolicy):
    """Tail-Optimized LRU matching SGLang ``TLRUStrategy`` (Zhang et al., arXiv:2510.15152).

    A branch with high-water history length ``L`` whose next prompt adds
    ``next_prompt_estimate`` tokens only needs to keep
    ``budget = max(L + next_prompt_estimate - threshold, 0)`` cached prefix tokens
    to hold prefill under the TTFT budget. Trailing nodes past ``budget`` are
    ``TEL-safe`` and drained first (priority -1) before plain LRU (priority 0).
    """

    name = "tlru"

    def __init__(
        self,
        capacity_pages: int,
        threshold: int = 64,
        next_prompt_estimate: int = 0,
    ) -> None:
        super().__init__(capacity_pages)
        if threshold < 0 or next_prompt_estimate < 0:
            raise ValueError("threshold and next_prompt_estimate must be non-negative")
        self.threshold = threshold
        self.next_prompt_estimate = next_prompt_estimate

    def _priority_key(self, node: "RadixNode") -> tuple[int, float, int]:
        budget = max(node.tlru_history_len + self.next_prompt_estimate - self.threshold, 0)
        cached_without_this_node = node.cached_prefix_len - node.num_tokens
        tel_safe = cached_without_this_node >= budget
        return (-1 if tel_safe else 0, node.last_access_ts, node.node_id)

    def select_victim(self, now_ms: float) -> Optional["RadixNode"]:
        if not self._evictable:
            return None
        return min(self._evictable.values(), key=self._priority_key)


class PriorityPolicy(EvictionPolicy):
    """Priority-aware eviction matching SGLang ``PriorityStrategy`` with direction control.

    - ``low_priority_values_first=False`` (default): smaller numeric priority evicted first.
    - ``low_priority_values_first=True``: smaller numeric value means higher urgency,
      so larger numeric values are evicted first.
    """

    name = "priority"

    def __init__(
        self,
        capacity_pages: int,
        *,
        low_priority_values_first: bool = False,
    ) -> None:
        super().__init__(capacity_pages)
        self.low_priority_values_first = low_priority_values_first

    def select_victim(self, now_ms: float) -> Optional["RadixNode"]:
        if not self._evictable:
            return None
        sign = -1.0 if self.low_priority_values_first else 1.0
        return min(
            self._evictable.values(),
            key=lambda n: (sign * n.priority, n.last_access_ts, n.node_id),
        )


def create_policy(
    name: str,
    capacity_pages: int,
    *,
    protected_threshold: int = 2,
    tlru_threshold: int = 64,
    tlru_next_prompt_estimate: int = 0,
    low_priority_values_first: bool = False,
) -> EvictionPolicy:
    """Factory helper for constructing a named eviction policy."""
    key = name.strip().lower()
    if key == "lru":
        return LRUPolicy(capacity_pages)
    if key == "slru":
        return SLRUPolicy(capacity_pages, protected_threshold=protected_threshold)
    if key == "tlru":
        return TLRUPolicy(
            capacity_pages,
            threshold=tlru_threshold,
            next_prompt_estimate=tlru_next_prompt_estimate,
        )
    if key == "priority":
        return PriorityPolicy(
            capacity_pages,
            low_priority_values_first=low_priority_values_first,
        )
    raise ValueError(
        f"Unknown eviction policy '{name}'. Expected one of: lru, slru, tlru, priority"
    )
