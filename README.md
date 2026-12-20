# Merge gap sweep for Range-GET reads in a toy IVF index

On synthetic data, a sweep of the Range-GET merge gap shows how many requests and how many bytes a toy IVF query costs when its vectors sit in one simulated object.

Inspired by Gou et al., RemoteANN: A Native Vector Search Engine for Cloud Object Storage (arXiv:2610.25172). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/range-get-merge-gap-toy-5172/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Recall@10 with 40 candidates per query | 0.882 |
| GET requests per query, no merging, 40 candidates | 34.57 |
| KB per query, no merging, 40 candidates | 160.0 |
| Gap with lowest toy latency, 40 candidates (records) | 32 |
| Lowest toy latency, 40 candidates (ms per query) | 30.7 |
| Recall@10 with 160 candidates per query | 0.999 |
| GET requests per query, no merging, 160 candidates | 71.56 |
| KB per query, no merging, 160 candidates | 640.0 |
| Gap with lowest toy latency, 160 candidates (records) | 32 |
| Lowest toy latency, 160 candidates (ms per query) | 33.6 |
| GET requests per query, whole probed lists | 3.76 |
| KB per query, whole probed lists | 3431.8 |

- With a budget of 40 candidates per query, raising the merge gap from 0 to 32 records cut mean GET requests per query from 34.57 to 2.04, while data downloaded per query rose from 160.0 KB to 1047.9 KB.
- With a budget of 160 candidates, the needed records sit closer together, so requests dropped faster: from 71.56 at gap 0 to 9.56 at gap 4 and 3.09 at gap 32, with KB per query rising from 640.0 to 1284.2.
- Under this toy cost model, both budgets had their lowest toy latency at gap 32 (30.7 ms and 33.6 ms per query), and larger gaps added bytes with slightly higher latency.
- Fetching the whole probed lists took 3.76 requests and 3431.8 KB per query at 55.1 toy ms, which is more data and slower than the best merged setting in this run.
- Recall@10 was 0.882 at 40 candidates and 0.999 at 160 candidates, and it did not change with the gap, because merging only changes how bytes are fetched.

## Limits

- All data is synthetic (6000 vectors of dimension 16 from a Gaussian mixture with fixed seeds), so the results may not carry over to real embeddings or other index sizes.
- The cost model is a toy choice (4 KB per record, 20 ms per wave of 8 parallel requests, 100 MB/s transfer), not measured on any real object store.
- This uses neither the researcher's data nor their system, and it is not a test of their method. It only illustrates the general trade-off in a small simulation.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
