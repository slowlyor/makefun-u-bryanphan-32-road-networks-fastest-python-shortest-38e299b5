"""Fastest multi-source shortest paths for up to 32 road maps.

Reads the single file in /input, writes one "reachable sum" line per map
to the matching file in /output.  Falls back to stdin/stdout when /input
is absent (local testing only).

Speed choices, all standard library:
  * Parse with map(int, bytes.split()) consumed lazily; edge triples are
    pulled with zip(it, it, it) so the triple unpacking runs in C.
  * Edges are packed into one int, (w << 13) | v (N <= 5000 < 8192),
    and heap entries likewise, (dist << 13) | u, so heap comparisons
    are plain int comparisons with no tuple allocation.
  * _heapq is imported directly: heapq.py would be recompiled on every
    run in the read-only sandbox, _heapq is the same C implementation.
  * Self-loops are dropped while building (they can never shorten a
    distance); counting/summing happens when a node settles, and the
    search stops as soon as every node has settled.
  * Maps whose road lengths are all tiny (max <= 16, detected by a
    cheap sample then confirmed with a C-level max scan) use Dial's
    circular-bucket queue instead of a heap.
  * Very dense tiny maps (N <= 128, M > 1.5*N*N, many parallel roads)
    keep only the shortest parallel road in a flat matrix and run the
    O(N^2) Dijkstra whose relaxation is map(min, dist, map(add, row)),
    i.e. C loops instead of per-edge Python.
"""

from _heapq import heappop, heappush
from os import listdir

INF = 1 << 62


def solve(data):
    it = map(int, data.split())
    out = []
    append = out.append
    push = heappush
    pop = heappop
    for _ in range(next(it)):
        n = next(it)
        m = next(it)
        hubs = [next(it) for _ in range(next(it))]

        if n <= 128 and m * 2 > 3 * n * n:
            # Dense tiny map: flat min-matrix + O(N^2) Dijkstra.
            mat = [INF] * (n * n)
            left = m
            for u, v, w in zip(it, it, it):
                if u != v:
                    k = u * n + v
                    if w < mat[k]:
                        mat[k] = w
                left -= 1
                if not left:
                    break
            dist = [INF] * n
            for h in hubs:
                dist[h] = 0
            inf_row = [INF] * n
            cnt = tot = 0
            for _ in range(n):
                du = min(dist)
                if du >= INF:
                    break
                u = dist.index(du)
                cnt += 1
                tot += du
                # No road into a settled node may resurrect it in the
                # masked dist array; clear its matrix column (C slice).
                mat[u::n] = inf_row
                row = mat[u * n:(u + 1) * n]
                dist = list(map(min, dist, map(du.__add__, row)))
                dist[u] = INF
            append(f"{cnt} {tot}")
            continue

        adj = [[] for _ in range(n)]
        if m:
            left = m
            for u, v, w in zip(it, it, it):
                if u != v:
                    adj[u].append((w << 13) | v)
                left -= 1
                if not left:
                    break

        # Cheap sample: if the first adjacency lists already contain a
        # long road, skip the full max scan and go straight to Dijkstra.
        sample_max = 0
        checked = 0
        for a in adj[:64]:
            if a:
                top = max(a) >> 13
                if top > sample_max:
                    sample_max = top
                    if sample_max > 16:
                        break
                checked += 1
                if checked >= 24:
                    break

        dist = [INF] * n
        cnt = tot = 0
        confirmed_max = (
            max(map(max, filter(None, adj)), default=0) >> 13
            if sample_max <= 16
            else 17
        )
        if confirmed_max <= 16:
            # Dial's algorithm: circular buckets, width = max road + 1.
            width = confirmed_max + 1
            buckets = [[] for _ in range(width)]
            for h in hubs:
                dist[h] = 0
                buckets[0].append(h)
            pending = len(hubs)
            d = 0
            while pending:
                bucket = buckets[d % width]
                if not bucket:
                    d += 1
                    continue
                while bucket:
                    u = bucket.pop()
                    pending -= 1
                    if dist[u] != d:
                        continue
                    cnt += 1
                    tot += d
                    for e in adj[u]:
                        v = e & 8191
                        nd = d + (e >> 13)
                        if nd < dist[v]:
                            dist[v] = nd
                            buckets[nd % width].append(v)
                            pending += 1
                d += 1
                if cnt == n:
                    break
        else:
            heap = []
            for h in hubs:
                dist[h] = 0
                heap.append(h)
            while heap:
                p = pop(heap)
                d = p >> 13
                u = p & 8191
                if d != dist[u]:
                    continue
                cnt += 1
                tot += d
                if cnt == n:
                    break
                for e in adj[u]:
                    v = e & 8191
                    nd = d + (e >> 13)
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd << 13) | v)
        append(f"{cnt} {tot}")
    return "\n".join(out) + "\n"


def main():
    try:
        name = listdir("/input")[0]
    except OSError:
        import sys

        sys.stdout.write(solve(sys.stdin.buffer.read()))
        return
    with open("/input/" + name, "rb") as f:
        answer = solve(f.read())
    stem = name[:-3] if name.endswith(".in") else name
    with open("/output/" + stem + ".out", "w") as f:
        f.write(answer)


if __name__ == "__main__":
    main()
