"""Multi-hub shortest paths over many road maps.

One Dijkstra per map from all hubs at once. Heap entries and roads are
packed integers: a road is length * 8192 + target, a heap entry is
distance * 8192 + node, so the entry for a relaxed road is simply
(entry - node) + road, with no tuples and no shifts in the inner loop.
"""
import gc
import os
from _heapq import heapify, heappop, heappush

gc.disable()  # the run builds many small lists and frees none of them early

SHIFT = 13
MASK = (1 << SHIFT) - 1  # nodes are below 5000 < 8192


def solve(nums, heapify=heapify, heappop=heappop, heappush=heappush):
    out = []
    pos = 1
    for _ in range(nums[0]):
        n, m, s = nums[pos], nums[pos + 1], nums[pos + 2]
        pos += 3
        hubs = nums[pos:pos + s]
        pos += s
        end = pos + 3 * m
        adj = [[] for _ in range(n)]
        for u, v, w in zip(nums[pos:end:3], nums[pos + 1:end:3], nums[pos + 2:end:3]):
            adj[u].append((w << SHIFT) | v)
        pos = end

        inf = 1 << 62
        best = [inf] * n
        for h in hubs:
            best[h] = h
        heap = list(hubs)
        heapify(heap)
        while heap:
            x = heappop(heap)
            u = x & MASK
            if x != best[u]:
                continue
            base = x - u
            for e in adj[u]:
                k = base + e
                v = e & MASK
                if k < best[v]:
                    best[v] = k
                    heappush(heap, k)
        reached = [k >> SHIFT for k in best if k != inf]
        out.append("%d %d\n" % (len(reached), sum(reached)))
    return "".join(out)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    for name in sorted(f for f in os.listdir(in_dir) if f.endswith(".in")):
        with open(os.path.join(in_dir, name), "rb") as fh:
            nums = list(map(int, fh.read().split()))
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
            fh.write(solve(nums))


if __name__ == "__main__":
    main()
