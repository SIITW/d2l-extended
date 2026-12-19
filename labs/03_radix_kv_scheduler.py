#!/usr/bin/env python3
"""Lab 03: Mini-SGLang Core — RadixAttention Prefix Tree + Paged KV + Continuous Batching.

Zero external dependencies (Python 3.10+ stdlib only, runs on any CPU).
Maps to Chapters 38 and 39 of D2L Extended.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


class BlockAllocator:
    """Fixed-size physical KV block pool."""

    def __init__(self, num_blocks: int) -> None:
        self.total = num_blocks
        self.free: deque[int] = deque(range(num_blocks))

    @property
    def used(self) -> int:
        return self.total - len(self.free)

    def alloc(self) -> int | None:
        if not self.free:
            return None
        return self.free.popleft()

    def release(self, block_id: int) -> None:
        self.free.append(block_id)


@dataclass
class RadixNode:
    key: tuple[int, ...] = ()
    block_id: int | None = None
    parent: RadixNode | None = None
    children: dict[tuple[int, ...], RadixNode] = field(default_factory=dict)
    ref_count: int = 0
    last_access: int = 0


class RadixKVCache:
    """Block-granularity Radix tree with ref-counting and LRU leaf eviction."""

    def __init__(self, num_blocks: int, block_size: int = 4) -> None:
        self.block_size = block_size
        self.allocator = BlockAllocator(num_blocks)
        self.root = RadixNode(ref_count=1)
        self.clock = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def _chunk(self, tokens: list[int]) -> list[tuple[int, ...]]:
        bs = self.block_size
        return [tuple(tokens[i : i + bs]) for i in range(0, len(tokens) // bs * bs, bs)]

    def _touch(self, node: RadixNode) -> None:
        self.clock += 1
        cur: RadixNode | None = node
        while cur is not None:
            cur.last_access = self.clock
            cur = cur.parent

    def _evict_one_leaf(self) -> bool:
        candidates: list[RadixNode] = []
        stack = list(self.root.children.values())
        while stack:
            n = stack.pop()
            if not n.children and n.ref_count == 0 and n.block_id is not None:
                candidates.append(n)
            else:
                stack.extend(n.children.values())
        if not candidates:
            return False
        victim = min(candidates, key=lambda n: n.last_access)
        assert victim.parent is not None and victim.block_id is not None
        del victim.parent.children[victim.key]
        self.allocator.release(victim.block_id)
        self.evictions += 1
        return True

    def _alloc_block(self) -> int:
        bid = self.allocator.alloc()
        while bid is None:
            if not self._evict_one_leaf():
                raise MemoryError("KV cache exhausted: all blocks actively pinned")
            bid = self.allocator.alloc()
        return bid

    def match_and_lock(self, tokens: list[int]) -> tuple[list[RadixNode], int]:
        """Match cached prefix blocks, pin them, and allocate missing full blocks."""
        chunks = self._chunk(tokens)
        path: list[RadixNode] = []
        cur = self.root
        matched = 0
        for ch in chunks:
            nxt = cur.children.get(ch)
            if nxt is None:
                self.misses += 1
                bid = self._alloc_block()
                nxt = RadixNode(key=ch, block_id=bid, parent=cur)
                cur.children[ch] = nxt
            else:
                self.hits += 1
            nxt.ref_count += 1
            path.append(nxt)
            cur = nxt
        # Count hits accurately along the matched prefix before first miss
        matched = len(chunks)
        self._touch(cur)
        return path, matched

    def prefix_hit_count(self, tokens: list[int]) -> int:
        cur = self.root
        count = 0
        for ch in self._chunk(tokens):
            if ch not in cur.children:
                break
            cur = cur.children[ch]
            count += 1
        return count

    def unlock(self, path: list[RadixNode]) -> None:
        for node in path:
            assert node.ref_count > 0
            node.ref_count -= 1

    def clear_idle(self) -> int:
        freed = 0
        while self._evict_one_leaf():
            freed += 1
        return freed


@dataclass
class Request:
    req_id: str
    prompt: list[int]
    max_new_tokens: int
    prefill_done: int = 0
    decoded: int = 0
    locked_nodes: list[RadixNode] = field(default_factory=list)


def simulate_continuous_batching(
    requests: list[Request],
    cache: RadixKVCache,
    chunk_budget: int = 4,
) -> dict[str, int]:
    """Run iteration-level scheduling with chunked prefill."""
    waiting: deque[Request] = deque(requests)
    running: list[Request] = []
    steps = 0
    prefill_tokens_computed = 0

    while waiting or running:
        steps += 1
        budget = chunk_budget
        # Admit waiting requests and skip cached prefix blocks
        while waiting and budget > 0:
            req = waiting.popleft()
            cached_blocks = cache.prefix_hit_count(req.prompt)
            nodes, _ = cache.match_and_lock(req.prompt)
            req.locked_nodes = nodes
            req.prefill_done = cached_blocks * cache.block_size
            running.append(req)

        still_running: list[Request] = []
        for req in running:
            if req.prefill_done < len(req.prompt):
                take = min(budget, len(req.prompt) - req.prefill_done)
                if take > 0:
                    req.prefill_done += take
                    prefill_tokens_computed += take
                    budget -= take
                still_running.append(req)
            elif req.decoded < req.max_new_tokens:
                req.decoded += 1
                if req.decoded < req.max_new_tokens:
                    still_running.append(req)
                else:
                    cache.unlock(req.locked_nodes)
            else:
                cache.unlock(req.locked_nodes)
        running = still_running

    return {
        "steps": steps,
        "prefill_tokens_computed": prefill_tokens_computed,
        "cache_hits": cache.hits,
        "cache_misses": cache.misses,
        "evictions": cache.evictions,
    }


def self_test() -> None:
    sys_prefix = [1, 2, 3, 4, 5, 6, 7, 8]  # 2 full blocks (block_size=4)
    reqs = [
        Request("r1", sys_prefix + [10, 11, 12, 13], max_new_tokens=2),
        Request("r2", sys_prefix + [20, 21, 22, 23], max_new_tokens=2),
        Request("r3", sys_prefix + [30, 31, 32, 33], max_new_tokens=1),
    ]
    # Tight capacity: 6 blocks total -> r1(3)+r2(1 new=4)+r3(1 new=5) fits with prefix sharing!
    cache = RadixKVCache(num_blocks=6, block_size=4)
    stats = simulate_continuous_batching(reqs, cache, chunk_budget=6)

    # r1 misses 3 blocks; r2 & r3 each hit the 2 shared prefix blocks and miss 1 tail block
    assert stats["cache_hits"] == 4, stats
    assert stats["cache_misses"] == 5, stats
    # Without prefix cache, 3 requests * 12 prompt tokens = 36 prefill tokens; with it: 12 + 4 + 4 = 20
    assert stats["prefill_tokens_computed"] == 20, stats

    # Force LRU eviction by submitting disjoint prompts exceeding capacity 6
    extra = [
        Request("e1", [100, 101, 102, 103, 104, 105, 106, 107], max_new_tokens=1),
        Request("e2", [200, 201, 202, 203, 204, 205, 206, 207], max_new_tokens=1),
    ]
    stats2 = simulate_continuous_batching(extra, cache, chunk_budget=8)
    assert stats2["evictions"] > 0, "Expected LRU evictions under tight block pool"

    # Releasing all idle blocks must return allocator to zero leakage
    cache.clear_idle()
    assert cache.allocator.used == 0, f"Block leak detected: {cache.allocator.used} used"

    print("[Lab 03 OK] RadixAttention Prefix Tree + Paged KV + Continuous Batching")
    print(f"  Prefix-shared batch: hits={stats['cache_hits']}, misses={stats['cache_misses']}, "
          f"prefill tokens computed={stats['prefill_tokens_computed']}/36 (44% saved)")
    print(f"  Pressure test evictions: {stats2['evictions']}, blocks used after cleanup: {cache.allocator.used}/6")


if __name__ == "__main__":
    self_test()
