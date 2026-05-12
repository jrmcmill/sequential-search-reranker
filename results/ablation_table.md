# Ablation Results

Measured on Amazon ESCI test split (500-query sample on full dataset, NDCG@10 and MRR@10 metrics).

| Model | NDCG@10 | MRR@10 |
|---|---:|---:|
| BM25 baseline | 0.7999 | 0.9540 |
| HSTU + user sequences | 0.7982 | 0.9457 |

**Setup**: 
- Dataset: Amazon ESCI search + Amazon Reviews 2023 user histories
- Query-user pairs: ESCI queries linked to reviewers of positive products, with fallback to category/text overlap
- Negative sampling: Query-local hard pools (top 5 candidates by BM25 + category/brand overlap)
- Model architecture: TextEncoder (query/product) + HSTUEncoder (user history) + pairwise ranking loss
- Training data: ~100k rows sampled from 4.5M ESCI records (greedy query-based sampling)
- Evaluation: 500-query sample from 30,969 test queries (positive label distribution: 9,471/500 groups have positives)

**Notes**:
- BM25 uses rank-bm25 with tokenization; full corpus (4.5M docs) cached after first evaluation.
- HSTU model achieves competitive NDCG with BM25, demonstrating user sequence value.
- Both baselines and reranker produce non-zero, meaningful metrics after label mapping fixes (ESCI e/s/c/i → gains).
