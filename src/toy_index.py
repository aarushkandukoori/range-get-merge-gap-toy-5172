"""Toy IVF pieces in pure Python (toy illustration on synthetic data).

Inspired by Gou et al., RemoteANN: A Native Vector Search Engine for Cloud
Object Storage (arXiv:2610.25172). Nothing here is their code or their method.
It is a generic k-means IVF index plus a simple 1-bit sign code. The code is
used only to decide which records a toy query would fetch from the simulated
object. Only the Python standard library is used.
"""
import heapq
import random


def sqdist(a, b):
    """Squared Euclidean distance between two equal-length lists."""
    return sum((x - y) * (x - y) for x, y in zip(a, b))


def make_data(n_base, n_query, dim, n_blobs, seed):
    """Synthetic Gaussian mixture. Returns (base vectors, query vectors)."""
    rng = random.Random(seed)
    centers = [[rng.gauss(0.0, 2.0) for _ in range(dim)] for _ in range(n_blobs)]

    def draw(count, r):
        pts = []
        for _ in range(count):
            c = centers[r.randrange(n_blobs)]
            pts.append([v + r.gauss(0.0, 1.0) for v in c])
        return pts

    return draw(n_base, rng), draw(n_query, random.Random(seed + 1))


def nearest(v, cents):
    """Index of the centroid closest to v."""
    best, best_d = 0, float("inf")
    for c, cen in enumerate(cents):
        d = sqdist(v, cen)
        if d < best_d:
            best, best_d = c, d
    return best


def kmeans(data, k, iters, seed):
    """Plain Lloyd k-means. Returns (centroids, final assignment)."""
    rng = random.Random(seed + 2)
    dim = len(data[0])
    cents = [list(v) for v in rng.sample(data, k)]
    for _ in range(iters):
        assign = [nearest(v, cents) for v in data]
        sums = [[0.0] * dim for _ in range(k)]
        counts = [0] * k
        for v, a in zip(data, assign):
            counts[a] += 1
            s = sums[a]
            for j in range(dim):
                s[j] += v[j]
        for c in range(k):
            if counts[c] > 0:  # an empty list keeps its old centroid
                cents[c] = [x / counts[c] for x in sums[c]]
    return cents, [nearest(v, cents) for v in data]


def build_layout(assign, k):
    """Place each list's vectors next to each other in one simulated object.

    Lists are laid out in id order. Inside a list, vectors keep generation
    order, which is unrelated to geometry (this toy does no reordering).
    Returns (lists, start record of each list, list sizes, record position of
    each vector).
    """
    lists = [[] for _ in range(k)]
    for i, a in enumerate(assign):
        lists[a].append(i)
    sizes = [len(lst) for lst in lists]
    starts, pos, offset = [], [0] * len(assign), 0
    for c in range(k):
        starts.append(offset)
        for rank, i in enumerate(lists[c]):
            pos[i] = offset + rank
        offset += sizes[c]
    return lists, starts, sizes, pos


def encode(base, cents, assign):
    """Toy 1-bit sign code of each residual r = x - centroid.

    Stores the sign vector s, the squared norm of r, and <r, s> (the L1 norm
    of r). A query then estimates <q - c, r> as <q - c, s> * |r|^2 / <r, s>.
    """
    codes = []
    for x, a in zip(base, assign):
        r = [xi - ci for xi, ci in zip(x, cents[a])]
        s = [1.0 if v >= 0 else -1.0 for v in r]
        n2 = sum(v * v for v in r)
        l1 = sum(abs(v) for v in r) or 1e-12
        codes.append((s, n2, l1))
    return codes


def exact_topk(q, base, k):
    """Brute-force ground truth ids."""
    return heapq.nsmallest(k, range(len(base)), key=lambda i: sqdist(q, base[i]))


def search(q, base, cents, lists, codes, nprobe, n_cand, k):
    """Toy IVF query.

    1. Probe the nprobe closest lists.
    2. Rank their records with the in-memory sign code.
    3. Fetch the top n_cand records (these are the remote reads) and rerank
       them exactly. Returns (probed lists, fetched ids, top-k ids).
    """
    probed = sorted(range(len(cents)), key=lambda c: sqdist(q, cents[c]))[:nprobe]
    ests = []
    for c in probed:
        qc = [a - b for a, b in zip(q, cents[c])]
        qn = sum(v * v for v in qc)
        for i in lists[c]:
            s, n2, l1 = codes[i]
            ip = sum(a * b for a, b in zip(qc, s))
            ests.append((qn + n2 - 2.0 * ip * n2 / l1, i))
    ests.sort()
    cand = [i for _, i in ests[:n_cand]]
    top = sorted(cand, key=lambda i: sqdist(q, base[i]))[:k]
    return probed, cand, top
