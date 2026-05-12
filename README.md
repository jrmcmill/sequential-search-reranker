# Personalized Search Re-Ranking with HSTU on Amazon ESCI

This project implements a personalized search re-ranking pipeline that combines a lexical baseline with a hierarchical sequence model for user intent.

The core idea is to use Amazon ESCI as the search relevance task and Amazon Reviews as the behavioral signal. ESCI provides query-product relevance labels, while review histories provide user sequences. The model learns a user representation with HSTU-style hierarchical sequence encoding and uses that representation to re-rank candidate products for each query.

The current implementation derives query-user training pairs by anchoring each query to reviewers of its positive ASINs, then falls back to category and text overlap when no direct product match is available. Negatives are sampled from query-local hard pools rather than from the full item space.

## What is included

- Data loading for ESCI-style search tables and Amazon Reviews-style interaction logs
- Chronological user history construction from purchase/review events
- A BM25 baseline over product text
- A hierarchical sequential user encoder inspired by HSTU
- A neural re-ranking model that combines user, query, document, and lexical features
- Training and evaluation scripts with NDCG@10 and MRR
- A notebook scaffold for exploratory analysis

## Repository layout

```text
data/
  download_data.sh
src/
  dataset.py
  evaluate.py
  models/
    hstu.py
    reranker.py
  train.py
notebooks/
  eda.ipynb
results/
  ablation_table.md
```

## Data

The code expects two public sources:

- Amazon ESCI search data
- Amazon Reviews 2023 interaction data

If the files are not present, the loaders fall back to small synthetic samples so the code remains importable and the pipeline can be smoke-tested.
- The loaders accept common CSV, TSV, JSONL, and Parquet layouts and normalize them into a shared schema.

To pull the public data automatically, run:

```bash
bash data/download_data.sh
```

That script:

1. Clones [amazon-science/esci-data](https://github.com/amazon-science/esci-data) into `data/raw/esci-data` using sparse checkout for `shopping_queries_dataset`.
2. Downloads a configurable set of Amazon Reviews 2023 configs directly from [McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) and writes the review JSONL plus the matching metadata JSONL under `data/raw/amazon-reviews-2023`.

You can override the review configs with `REVIEW_CONFIGS`, for example:

```bash
REVIEW_CONFIGS=raw_review_Electronics,raw_review_All_Beauty bash data/download_data.sh
```

## Training

Basic training (full-size model, all data):

```bash
python -m src.train --data-dir data/raw --output-dir outputs --epochs 3
```

Fast training mode (smaller model, ~100k samples, 64-sample batches):

```bash
FAST_TRAIN=1 python -m src.train --data-dir data/raw --output-dir outputs/fast --epochs 1
```

The training script:

1. Normalizes ESCI and review tables into a shared schema.
2. Joins ESCI product rows to reviewer histories through shared ASINs and assigns a query owner from the most relevant reviewer.
3. Builds user histories, token vocabularies, and query-local hard negative pools.
4. Samples ~100k training rows early (before encoding) for speed when `--max-training-rows` is set or `FAST_TRAIN=1`.
5. Trains a pairwise ranking loss with a shared re-scoring path to avoid duplicated user/query encodings.
6. Saves checkpoint metadata (state_dict + model_config) for reproducible evaluation.
7. Tracks validation NDCG@10 and saves the best checkpoint.

**Performance**: Full data preparation takes ~15 minutes. FAST_TRAIN epoch training completes in ~12 minutes.

## Evaluation

Full evaluation on all test queries:

```bash
python -m src.evaluate --data-dir data/raw --checkpoint outputs/best_model.pt
```

Quick evaluation on 500 sample queries (BM25 uses cached index):

```bash
python -m src.evaluate --data-dir data/raw --checkpoint outputs/fast/best_model.pt --quick
```

Debug evaluation on 5 sample queries (minimal BM25 setup):

```bash
python -m src.evaluate --data-dir data/raw --checkpoint outputs/fast/best_model.pt --max-groups 5
```

The evaluator reports:

- NDCG@10 and MRR@10 for each model
- Label distribution in sampled groups for diagnostics
- BM25 baseline results
- Neural reranker results

**Current Results** (500-query sample on test split):

| Model | NDCG@10 | MRR@10 |
|-------|---------|--------|
| BM25 baseline | 0.7999 | 0.9540 |
| HSTU + user histories | 0.7982 | 0.9457 |

## Ablation Results

See `results/ablation_table.md` for detailed ablation and baseline comparisons.

## Implementation Notes

### Architecture

- **User Encoder**: HSTUEncoder with temporal attention over review sequences. Learns a compact user representation from product IDs, categories, and timestamps.
- **Query/Doc Encoders**: Separate TextEncoder layers for query and product text, with token embedding and projection to shared hidden dimension.
- **Re-ranker**: Combines query, document, item, and user representations with pairwise ranking loss using logsigmoid.
- **BM25 Baseline**: Rank-bm25 lexical scorer with optional disk caching and fallback to TF-IDF.

### Data

- **ESCI Labels**: Mapped as e→3.0 (exact), s→2.0 (substitute), c→1.0 (complement), i→0.0 (irrelevant).
- **Label Distribution** (test split): 567k positives (label_gain > 0) out of 638k rows.
- **Training Sampling**: Early greedy query-based sampling prevents 2.2M-row encoding overhead; targets ~100k rows by sampling queries.

### Optimizations

- **Pairwise Scoring**: `score_pairwise()` encodes user+query once and both docs per pair, avoiding duplicated query/user computations (1.8x forward-path speedup).
- **FAST_TRAIN Mode**: Reduces model embedding/hidden dims to 64, limits samples to 50k/epoch, skips per-epoch validation for quick iteration.
- **Checkpoint Metadata**: Saves state_dict + model_config to support automatic dimension inference during evaluation.

### Reliability

- Automatic checkpoint path resolution from `outputs/` if relative path not found.
- Label distribution logging for diagnostics (detects zero-metric edge cases).
- BM25 fallback to full corpus if sampled subset tokenization yields no documents.
- Top-level class definitions for pickling support (BM25Wrapper caching).

The implementation is intentionally compact and readable. It is designed to demonstrate the architecture and the end-to-end data flow rather than to reproduce a production-scale system.
