"""Range merging and a toy cost model (toy illustration on synthetic data).

Inspired by Gou et al., RemoteANN: A Native Vector Search Engine for Cloud
Object Storage (arXiv:2610.25172). The merge rule and every constant here are
this demo's own simple assumptions. They are not taken from the paper and do
not describe any real object store.
"""
import math

REC_BYTES = 4096   # bytes billed per stored record (toy choice)
TTFB_MS = 20.0     # time to first byte per wave of requests (toy choice)
PARALLEL = 8       # requests in flight at once (toy choice)
MB_PER_S = 100.0   # transfer rate once bytes flow (toy choice)


def merge_ranges(positions, gap):
    """Merge sorted record positions into Range-GET ranges.

    Two neighbors go into one range when at most `gap` unwanted records sit
    between them. gap = 0 merges only records that touch. Returns a list of
    [first, last] record positions (inclusive).
    """
    ranges = []
    for p in positions:
        if ranges and p - ranges[-1][1] - 1 <= gap:
            ranges[-1][1] = p
        else:
            ranges.append([p, p])
    return ranges


def merge_intervals(intervals):
    """Join intervals that overlap or touch."""
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def whole_cluster_ranges(clusters, starts, sizes):
    """One range per probed list (adjacent lists join into one range)."""
    iv = [[starts[c], starts[c] + sizes[c] - 1] for c in clusters if sizes[c] > 0]
    return merge_intervals(iv)


def summarize(ranges):
    """Return (number of requests, number of records downloaded)."""
    return len(ranges), sum(e - s + 1 for s, e in ranges)


def toy_latency_ms(n_requests, n_bytes):
    """Toy latency: waves of PARALLEL requests each pay TTFB, plus transfer."""
    waves = math.ceil(n_requests / float(PARALLEL))
    return waves * TTFB_MS + n_bytes / (MB_PER_S * 1e6) * 1000.0
