"""Toy illustration on synthetic data: a sweep of the Range-GET merge gap.

Inspired by Gou et al., RemoteANN: A Native Vector Search Engine for Cloud
Object Storage (arXiv:2610.25172). That paper lists fine-grained Range-GET
requests and request merging among the parts of its query engine. This script
does NOT implement or test their system. It builds a small IVF index in pure
Python, stores the vectors of each list next to each other in one simulated
object, and asks one question about the toy. When a query needs a scattered
set of records from that object, how does the gap allowed inside one merged
byte range trade the number of GET requests against the bytes downloaded?

All computation uses the Python standard library only (no numpy), so it runs
on a bare Python 3. Every number below is computed when the script runs.
Run from the repo root:  python3 src/run_demo.py
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from toy_index import make_data, kmeans, build_layout, encode, exact_topk, search  # noqa: E402
from toy_io import (REC_BYTES, TTFB_MS, PARALLEL, MB_PER_S, merge_ranges,  # noqa: E402
                    whole_cluster_ranges, summarize, toy_latency_ms)
from plot_figure import save_figure  # noqa: E402

# Toy settings. All of them are this demo's own choices, none come from the paper.
N_BASE = 6000        # stored vectors
N_QUERY = 100        # queries
DIM = 16             # vector dimension (kept small so pure Python is fast)
N_BLOBS = 24         # Gaussian blobs in the synthetic mixture
N_LIST = 32          # IVF lists (k-means clusters)
KMEANS_ITERS = 8
N_PROBE = 4          # lists probed per query
TOP_K = 10           # neighbors returned
BUDGETS = [40, 160]  # candidates fetched from the object per query
GAPS = [0, 1, 2, 4, 8, 16, 32, 64, 128]  # max unwanted records inside one range
SEED = 7
TITLE = "Toy sweep of Range-GET merge gap (synthetic data)"


def main():
    """Build the toy index, run the sweep, print numbers, write results."""
    t0 = time.time()
    base, queries = make_data(N_BASE, N_QUERY, DIM, N_BLOBS, SEED)
    cents, assign = kmeans(base, N_LIST, KMEANS_ITERS, SEED)
    lists, starts, sizes, pos = build_layout(assign, N_LIST)
    codes = encode(base, cents, assign)
    truth = [set(exact_topk(q, base, TOP_K)) for q in queries]

    series, out = {}, {}
    whole = (0.0, 0.0, 0.0)
    print("Toy setup: %d vectors, dim %d, %d lists (sizes %d to %d), %d probed per query"
          % (N_BASE, DIM, N_LIST, min(sizes), max(sizes), N_PROBE))
    print("Toy cost model: %d bytes per record, %.0f ms per wave of %d requests, %.0f MB/s"
          % (REC_BYTES, TTFB_MS, PARALLEL, MB_PER_S))

    for budget in BUDGETS:
        hits = 0
        req = [0.0] * len(GAPS)
        kb = [0.0] * len(GAPS)
        ms = [0.0] * len(GAPS)
        w_req = w_kb = w_ms = 0.0
        for q, gt in zip(queries, truth):
            probed, cand, top = search(q, base, cents, lists, codes, N_PROBE, budget, TOP_K)
            hits += len(gt.intersection(top))
            # Byte positions (in records) of the candidates inside the object.
            positions = sorted(pos[i] for i in cand)
            for g_i, gap in enumerate(GAPS):
                n_req, n_rec = summarize(merge_ranges(positions, gap))
                req[g_i] += n_req / N_QUERY
                kb[g_i] += n_rec * REC_BYTES / 1024.0 / N_QUERY
                ms[g_i] += toy_latency_ms(n_req, n_rec * REC_BYTES) / N_QUERY
            # Reference point: download every probed list in full.
            n_req, n_rec = summarize(whole_cluster_ranges(probed, starts, sizes))
            w_req += n_req / N_QUERY
            w_kb += n_rec * REC_BYTES / 1024.0 / N_QUERY
            w_ms += toy_latency_ms(n_req, n_rec * REC_BYTES) / N_QUERY
        # Probing does not depend on the budget, so this is the same each time.
        whole = (w_req, w_kb, w_ms)
        recall = hits / float(N_QUERY * TOP_K)
        best = min(range(len(GAPS)), key=lambda j: ms[j])
        tag = "c%d" % budget
        series["%d candidates" % budget] = (req, kb)
        out["recall10_" + tag] = round(recall, 3)
        out["req_gap0_" + tag] = round(req[0], 2)
        out["kb_gap0_" + tag] = round(kb[0], 1)
        out["best_gap_" + tag] = GAPS[best]
        out["ms_best_" + tag] = round(ms[best], 1)

        print("")
        print("Budget %d candidates per query, recall@10 = %.3f (same for every gap)"
              % (budget, recall))
        print("  gap  requests/query  KB/query  toy ms/query")
        for g_i, gap in enumerate(GAPS):
            print("  %3d  %14.2f  %8.1f  %12.1f" % (gap, req[g_i], kb[g_i], ms[g_i]))
        print("  lowest toy latency at gap %d" % GAPS[best])

    out["req_whole"] = round(whole[0], 2)
    out["kb_whole"] = round(whole[1], 1)
    print("")
    print("Whole probed lists: %.2f requests/query, %.1f KB/query, %.1f toy ms/query"
          % whole)

    res_dir = os.path.join(os.path.dirname(HERE), "results")
    os.makedirs(res_dir, exist_ok=True)
    with open(os.path.join(res_dir, "results.json"), "w") as f:
        json.dump(out, f, indent=2)
    how = save_figure(os.path.join(res_dir, "figure.png"), GAPS, series,
                      (whole[0], whole[1]), TITLE)
    print("")
    print("Wrote results/results.json and results/figure.png (figure drawn with %s)" % how)
    print("Done in %.1f s. Toy illustration on synthetic data only." % (time.time() - t0))


if __name__ == "__main__":
    main()
