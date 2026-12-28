"""Page-aligned RadixTree KV Cache with reference-count pinning, TLRU high-water
history depth tracking, and leaf-only eviction (aligned with SGLang RadixCache).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

from kvsim.policies import EvictionPolicy

PageKey = Union[Tuple[int, ...], int]


@dataclass(eq=False)
class RadixNode:
    """Single KV page node in the prefix radix tree."""

    node_id: int
    key: Optional[PageKey]
    parent: Optional["RadixNode"] = None
    children: Dict[PageKey, "RadixNode"] = field(default_factory=dict)
    num_tokens: int = 0
    ref_count: int = 0
    insert_ts: float = 0.0
    last_access_ts: float = 0.0
    priority: float = 0.0
    access_count: int = 0
    # SGLang TLRU (arXiv:2510.15152) depth & non-shrinking branch high-water mark
    cached_prefix_len: int = 0
    tlru_history_len: int = 0

    @property
    def is_root(self) -> bool:
        return self.parent is None

    @property
    def is_evictable(self) -> bool:
        return (not self.is_root) and self.ref_count == 0 and len(self.children) == 0


def chunk_tokens_to_pages(
    tokens: Sequence[int],
    page_size: int,
    include_partial_page: bool = False,
) -> List[Tuple[PageKey, int]]:
    """Slice a token sequence into page keys and token counts."""
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    pages: List[Tuple[PageKey, int]] = []
    n = len(tokens)
    for start in range(0, n, page_size):
        chunk = tokens[start : start + page_size]
        if len(chunk) < page_size and not include_partial_page:
            break
        pages.append((tuple(chunk), len(chunk)))
    return pages


def _set_tlru_lens_and_raise_history(node: RadixNode, parent: RadixNode) -> None:
    """Mirror SGLang ``_set_tlru_lens_and_raise_history``: propagate high-water L upward."""
    node.cached_prefix_len = parent.cached_prefix_len + node.num_tokens
    if node.tlru_history_len < node.cached_prefix_len:
        node.tlru_history_len = node.cached_prefix_len
    cur: Optional[RadixNode] = parent
    while cur is not None and not cur.is_root and cur.tlru_history_len < node.cached_prefix_len:
        cur.tlru_history_len = node.cached_prefix_len
        cur = cur.parent


class RadixCache:
    """Page-level RadixTree modeling SGLang KV prefix caching and leaf eviction."""

    def __init__(
        self,
        capacity_pages: int,
        policy: EvictionPolicy,
        *,
        page_size: int = 16,
        include_partial_page: bool = False,
        low_priority_values_first: bool = False,
    ) -> None:
        if capacity_pages < 0:
            raise ValueError("capacity_pages must be non-negative")
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        self.capacity_pages = capacity_pages
        self.policy = policy
        self.page_size = page_size
        self.include_partial_page = include_partial_page
        self.low_priority_values_first = low_priority_values_first

        self._next_node_id = 1
        self.root = RadixNode(node_id=0, key=None, parent=None)
        self.current_pages = 0
        self.evicted_pages = 0
        self.oversubscribed_inserts = 0

    def match_prefix(
        self,
        pages: Sequence[Tuple[PageKey, int]],
        now_ms: float,
        *,
        priority: float = 0.0,
        pin: bool = True,
        count_access: bool = True,
    ) -> Tuple[int, int, List[RadixNode]]:
        """Match already-cached prefix pages and optionally pin them (no new inserts)."""
        node = self.root
        matched_pages = 0
        matched_tokens = 0
        path_nodes: List[RadixNode] = []

        for key, _ in pages:
            child = node.children.get(key)
            if child is None:
                break
            node = child
            matched_pages += 1
            matched_tokens += node.num_tokens
            node.last_access_ts = now_ms
            if count_access:
                node.access_count += 1
            if self.low_priority_values_first:
                node.priority = min(node.priority, priority)
            else:
                node.priority = max(node.priority, priority)
            if count_access:
                self.policy.on_access(node, now_ms)
            path_nodes.append(node)

        if pin:
            for n in path_nodes:
                self._pin_node(n)
        return matched_pages, matched_tokens, path_nodes

    def insert_pages(
        self,
        pages: Sequence[Tuple[PageKey, int]],
        now_ms: float,
        *,
        priority: float = 0.0,
        pin: bool = False,
    ) -> List[RadixNode]:
        """Walk existing prefix and insert any uncached trailing pages (used on request finish).

        Mirrors SGLang ``RadixCache.insert``: does not double-increment ``access_count``
        on already-matched prefix nodes.
        """
        _, _, path_nodes = self.match_and_insert(
            pages, now_ms=now_ms, priority=priority, pin=pin, count_access=False
        )
        return path_nodes

    def match_and_insert(
        self,
        pages: Sequence[Tuple[PageKey, int]],
        now_ms: float,
        *,
        priority: float = 0.0,
        pin: bool = True,
        count_access: bool = True,
    ) -> Tuple[int, int, List[RadixNode]]:
        """Match cached prefix pages, insert missing pages, and optionally pin the path.

        Always pins the active insertion path temporarily so eviction cannot
        reclaim an ancestor of the very sequence currently being inserted.
        """
        matched_pages, matched_tokens, path_nodes = self.match_prefix(
            pages, now_ms=now_ms, priority=priority, pin=True, count_access=count_access
        )
        node = path_nodes[-1] if path_nodes else self.root
        idx = len(path_nodes)

        if self.capacity_pages > 0:
            while idx < len(pages):
                key, tok_cnt = pages[idx]
                while self.current_pages >= self.capacity_pages:
                    victim = self._evict_one(now_ms)
                    if victim is None:
                        self.oversubscribed_inserts += 1
                        break

                if not node.is_root and node.is_evictable:
                    self.policy.unmark_evictable(node)

                new_node = RadixNode(
                    node_id=self._next_node_id,
                    key=key,
                    parent=node,
                    num_tokens=tok_cnt,
                    ref_count=0,
                    insert_ts=now_ms,
                    last_access_ts=now_ms,
                    priority=priority,
                    access_count=1,
                )
                self._next_node_id += 1
                node.children[key] = new_node
                _set_tlru_lens_and_raise_history(new_node, node)
                self.current_pages += 1
                self.policy.on_insert(new_node, now_ms)
                self._pin_node(new_node)

                path_nodes.append(new_node)
                node = new_node
                idx += 1

        if not pin and path_nodes:
            self.unpin_nodes(path_nodes, now_ms)

        return matched_pages, matched_tokens, path_nodes

    def unpin_nodes(self, nodes: Sequence[RadixNode], now_ms: float) -> None:
        """Release in-flight references in reverse (leaf-to-root) order."""
        for node in reversed(nodes):
            if node.ref_count <= 0:
                raise RuntimeError(f"Unpinning node {node.node_id} with ref_count={node.ref_count}")
            node.ref_count -= 1
            node.last_access_ts = max(node.last_access_ts, now_ms)
            if node.is_evictable:
                self.policy.mark_evictable(node)

        while self.current_pages > self.capacity_pages:
            if self._evict_one(now_ms) is None:
                break

    def _pin_node(self, node: RadixNode) -> None:
        if node.is_evictable:
            self.policy.unmark_evictable(node)
        node.ref_count += 1

    def _evict_one(self, now_ms: float) -> Optional[RadixNode]:
        victim = self.policy.select_victim(now_ms)
        if victim is None:
            return None
        if not victim.is_evictable:
            raise RuntimeError(f"Policy selected non-evictable node {victim.node_id}")

        parent = victim.parent
        assert parent is not None and victim.key is not None
        del parent.children[victim.key]
        self.current_pages -= 1
        self.evicted_pages += 1
        self.policy.on_evict(victim)

        if parent.is_evictable:
            self.policy.mark_evictable(parent)
        return victim
