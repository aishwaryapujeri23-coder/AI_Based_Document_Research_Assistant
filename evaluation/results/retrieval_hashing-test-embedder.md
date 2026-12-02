# Retrieval evaluation

> **Produced with the lexical TEST embedder (feature hashing). It measures word overlap, not meaning, so these numbers are NOT representative of the production embedder. Re-run with EMBEDDING_PROVIDER=sentence_transformers for real results.**

## Run configuration

| | |
|---|---|
| Time (UTC) | 2026-10-14T04:39:23+00:00 |
| Dataset sha256 | `54c640dbd14fa9b9…` (37 questions) |
| Embedder | `hashing` / `hashing-test-only` (384d) |
| Evidence threshold | 0.2 |

## Summary

Questions with a retrieval target: **30**

| hit@1 | hit@3 | hit@5 | MRR | page recall@5 | precision@5 |
|---|---|---|---|---|---|
| 33.3% | 56.7% | 66.7% | 0.455 | 66.7% | 14.0% |

## By category

| Category | n | hit@1 | hit@5 | MRR |
|---|---|---|---|---|
| comparison | 3 | 33.3% | 33.3% | 0.333 |
| factual | 10 | 50.0% | 90.0% | 0.658 |
| metadata | 2 | 50.0% | 50.0% | 0.500 |
| multi_step | 9 | 22.2% | 55.6% | 0.337 |
| summarization | 3 | 33.3% | 66.7% | 0.400 |
| table_column | 3 | 0.0% | 66.7% | 0.278 |

## Evidence-threshold sweep

Pass rate = answerable questions whose best *relevant* chunk scores at least the threshold; refusal rate = unanswerable questions whose best chunk scores below it. Pick the threshold that balances the two for your embedder, and set `EVIDENCE_MIN_SCORE` to it.

| Threshold | Answerable pass rate | Unanswerable refusal rate | Balanced |
|---|---|---|---|
| 0.00 | 66.7% | 0.0% | 33.3% |
| 0.05 | 66.7% | 0.0% | 33.3% |
| 0.10 | 60.0% | 0.0% | 30.0% |
| 0.15 | 43.3% | 33.3% | 38.3% |
| 0.20 | 33.3% | 33.3% | 33.3% |
| 0.25 | 23.3% | 66.7% | 45.0% |
| 0.30 | 10.0% | 100.0% | 55.0% |
| 0.35 | 0.0% | 100.0% | 50.0% |
| 0.40 | 0.0% | 100.0% | 50.0% |
| 0.45 | 0.0% | 100.0% | 50.0% |
| 0.50 | 0.0% | 100.0% | 50.0% |
| 0.55 | 0.0% | 100.0% | 50.0% |
| 0.60 | 0.0% | 100.0% | 50.0% |

## Misses (no relevant chunk in the top 5)

- `f01` What was Helios Dynamics' revenue in fiscal 2025?  → top: p1 0.3468, p6 0.2801, p1 0.2628
- `t03` What was free cash flow in fiscal 2025?  → top: p6 0.2955, p8 0.1723, p5 0.1374
- `s01` What are the major risks mentioned in the FY2025 annual report?  → top: p6 0.0777, p4 0.0595, p6 0.0488
- `c01` Compare revenue between fiscal 2025 and fiscal 2024.  → top: p6 0.4339, p7 0.2914, p3 0.2696
- `c02` Compare the number of employees reported in the FY2025 and FY2024 annual reports.  → top: p4 0.1189, p4 0.0915, p8 0.0792
- `m01` What was the percentage growth in revenue from fiscal 2024 to fiscal 2025?  → top: p6 0.4075, p7 0.2737, p4 0.2
- `m03` What was the operating margin in fiscal 2025?  → top: p6 0.3267, p1 0.1734, p7 0.171
- `m05` By what percentage did net income grow from fiscal 2024 to fiscal 2025?  → top: p6 0.3212, p7 0.2354, p5 0.2092
- `m06` According to the FY2024 report, how fast did revenue grow in fiscal 2024 versus fiscal 2023, in percent?  → top: p5 0.2193, p7 0.2172, p6 0.2156
- `d03` On which page does the FY2024 report discuss the outlook?  → top: p5 0.1337, p7 0.1138, p1 0.1093
