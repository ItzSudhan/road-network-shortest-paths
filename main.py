"""Multi-hub shortest paths over many road maps.

One Dijkstra per map from all hubs at once. Heap entries and roads are
packed integers: a road is length * 8192 + target, a heap entry is
distance * 8192 + node, so the entry for a relaxed road is simply
(entry - node) + road, with no tuples and no shifts in the inner loop.

The input is read into one buffer and turned into integers by the C JSON
scanner (spaces and line ends become commas), so no token object is made
for any number: less work and far less memory than split() and int().
"""
import gc
import os
from _heapq import heapify, heappop, heappush, heappushpop
from _json import make_scanner

gc.disable()  # the run builds many small lists and frees none of them early

SHIFT = 13
MASK = (1 << SHIFT) - 1  # nodes are below 5000 < 8192
UNREACHED = 1 << 62      # an unreached node v holds UNREACHED + v
_SEP = bytes.maketrans(b" \n\r\t", b",,,,")


class _ScanContext:
    strict = True
    object_hook = None
    object_pairs_hook = None
    parse_float = float
    parse_int = int
    parse_constant = None
    memo = {}


def read_numbers(path):
    """Every integer of the input file, in order."""
    with open(path, "rb", buffering=0) as fh:
        size = os.fstat(fh.fileno()).st_size
        buf = bytearray(size + 1)
        buf[0] = 91  # "["
        got = fh.readinto(memoryview(buf)[1:])
    del buf[got + 1:]
    while len(buf) > 1 and buf[-1] in (9, 10, 13, 32):
        del buf[-1]
    buf.append(93)  # "]"
    try:
        return make_scanner(_ScanContext())(buf.translate(_SEP).decode(), 0)[0]
    except Exception:  # not the brief's layout (blank lines, CRs): parse plainly
        return list(map(int, bytes(buf[1:-1]).split()))


def solve(nums, heapify=heapify, heappop=heappop, heappush=heappush, heappushpop=heappushpop):
    out = []
    pos = 1
    for _ in range(nums[0]):
        n, m, s = nums[pos], nums[pos + 1], nums[pos + 2]
        pos += 3
        hubs = nums[pos:pos + s]
        pos += s
        end = pos + 3 * m
        adj = [[] for _ in range(n)]
        roads = iter(nums[pos:end])
        for u, v, w in zip(roads, roads, roads):
            adj[u].append((w << SHIFT) | v)
        pos = end

        best = list(range(UNREACHED, UNREACHED + n))
        for h in hubs:
            best[h] = h
        heap = list(hubs)
        heapify(heap)
        x = heappop(heap)
        while True:
            u = x & MASK
            if x == best[u]:
                base = x - u
                pend = -1
                for e in adj[u]:
                    k = base + e
                    v = e & MASK
                    if k < best[v]:
                        best[v] = k
                        if pend >= 0:
                            heappush(heap, pend)
                        pend = k
                if pend >= 0:
                    # push the last improvement and pop the next entry in one go
                    x = heappushpop(heap, pend)
                    continue
            if not heap:
                break
            x = heappop(heap)
        # every entry's low bits are its node, so one sum gives both answers:
        # unreached nodes add UNREACHED each, the nodes add n(n-1)/2
        total = sum(best)
        lost = total >> 62
        dist = ((total & (UNREACHED - 1)) - n * (n - 1) // 2) >> SHIFT
        out.append("%d %d\n" % (n - lost, dist))
    return "".join(out)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    for name in sorted(f for f in os.listdir(in_dir) if f.endswith(".in")):
        nums = read_numbers(os.path.join(in_dir, name))
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
            fh.write(solve(nums))


if __name__ == "__main__":
    main()
    os._exit(0)  # the answers are written and closed: skip freeing every object
