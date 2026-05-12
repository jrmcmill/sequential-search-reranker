from __future__ import annotations

import argparse
import hashlib
import random
import os
from pathlib import Path

import numpy as np
import torch
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm.auto import tqdm

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover - exercised when the optional dependency is unavailable.
    BM25Okapi = None

from src.config import DATA_CONFIG, MODEL_CONFIG
from src.dataset import PreparedData, prepare_data, split_frame_by_name
from src.models import SearchReRanker
from src.utils import mrr_at_k, ndcg_at_k, set_seed, tokenize
from src.cache import cache_or_compute


def _frame_fingerprint(search_frame: pd.DataFrame) -> str:
    """Create a lightweight fingerprint to avoid scorer cache collisions."""
    if search_frame.empty:
        return "empty"
    head = search_frame.head(5)[["query_id", "product_id"]].astype(str).values.tolist()
    tail = search_frame.tail(5)[["query_id", "product_id"]].astype(str).values.tolist()
    payload = f"{len(search_frame)}|{head}|{tail}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def _select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))


def _infer_model_dimensions(state_dict: dict[str, torch.Tensor]) -> tuple[int, int, int]:
    embedding_weight = state_dict["query_encoder.embedding.weight"]
    projection_weight = state_dict["query_encoder.projection.0.weight"]
    embedding_dim = int(embedding_weight.shape[1])
    hidden_dim = int(projection_weight.shape[0])
    local_window = 10
    return embedding_dim, hidden_dim, local_window


class _BM25Wrapper:
    def __init__(self, bm25, frame_to_corpus_idx):
        self.bm25 = bm25
        self.frame_to_corpus_idx = frame_to_corpus_idx

    def get_scores(self, query_tokens, product_indices=None):
        full = self.bm25.get_scores(query_tokens)
        if product_indices is None:
            return full
        scores = np.zeros(len(product_indices))
        for i, frame_idx in enumerate(product_indices):
            if frame_idx in self.frame_to_corpus_idx:
                corpus_idx = self.frame_to_corpus_idx[frame_idx]
                scores[i] = full[corpus_idx]
        return scores


def _build_bm25(search_frame: pd.DataFrame, use_cache: bool = True, cache_key_suffix: str = "full") -> BM25Okapi:
    """Build lexical scorer with optional disk caching and progress reporting."""
    cache_key = f"bm25_scorer_{cache_key_suffix}_{_frame_fingerprint(search_frame)}"

    def _compute():
        print(f"Tokenizing corpus for lexical scorer ({len(search_frame)} docs)...")
        raw_texts = search_frame["product_text"].fillna("").astype(str).tolist()
        corpus = [tokenize(text) for text in tqdm(raw_texts, desc="tokenizing corpus")]
        
        # Filter out empty documents to avoid ZeroDivisionError in BM25
        valid_indices = [i for i, tokens in enumerate(corpus) if tokens]
        if not valid_indices:
            print("Warning: No valid documents found in corpus; using zero-scorer")
            class _ZeroScorer:
                def get_scores(self, query_tokens, product_indices=None):
                    if product_indices is None:
                        return np.zeros(len(corpus))
                    return np.zeros(len(product_indices))
            return _ZeroScorer()
        
        # Rebuild corpus with only valid documents
        valid_corpus = [corpus[i] for i in valid_indices]
        valid_frame_indices = search_frame.index[valid_indices].tolist()
        # Map frame index -> corpus position for O(1) lookup
        frame_to_corpus_idx = {frame_idx: pos for pos, frame_idx in enumerate(valid_frame_indices)}
        
        # Prefer rank-bm25 if available for full-corpus scoring
        if BM25Okapi is not None:
            print("Building BM25 index...")
            bm = BM25Okapi(valid_corpus)
            return _BM25Wrapper(bm, frame_to_corpus_idx)

        # TF-IDF fallback with sparse matrix; supports scoring only selected document rows
        class _TfidfLexicalRanker:
            def __init__(self, documents, frame_to_corpus_idx):
                self.vectorizer = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
                # documents is list[list[str]]; join into strings for vectorizer
                joined_documents = [" ".join(tokens) for tokens in tqdm(documents, desc="joining tokens")]
                print("Fitting TF-IDF matrix...")
                self.document_matrix = self.vectorizer.fit_transform(joined_documents)
                self.frame_to_corpus_idx = frame_to_corpus_idx

            def get_scores(self, query_tokens, product_indices=None):
                query_text = " ".join(query_tokens)
                query_vector = self.vectorizer.transform([query_text])
                if product_indices is None:
                    return (self.document_matrix @ query_vector.T).toarray().ravel()
                # Map requested frame indices to corpus indices
                scores = np.zeros(len(product_indices))
                for i, frame_idx in enumerate(product_indices):
                    if frame_idx in self.frame_to_corpus_idx:
                        corpus_idx = self.frame_to_corpus_idx[frame_idx]
                        sub = self.document_matrix[corpus_idx]
                        scores[i] = (sub @ query_vector.T).item()
                return scores

        return _TfidfLexicalRanker(valid_corpus, frame_to_corpus_idx)

    if use_cache:
        return cache_or_compute(cache_key, _compute)
    return _compute()


def _sample_groups(groups: dict[str, list[int]], max_groups: int | None) -> dict[str, list[int]]:
    """Sample query groups early so expensive scorers can be built on a subset."""
    if max_groups is not None and len(groups) > max_groups:
        random.seed(42)
        sampled_keys = random.sample(list(groups.keys()), max_groups)
        sampled = {k: groups[k] for k in sampled_keys}
        print(f"Evaluating on sample of {len(sampled)} groups (total available: {len(groups)})")
        return sampled
    print(f"Evaluating on {len(groups)} groups")
    return groups


def _evaluate_groups(encoded_rows, groups, scorer) -> dict[str, float]:
    """Evaluate ranking metrics for prepared groups."""
    ndcg_scores = []
    mrr_scores = []
    for query_id, indices in tqdm(groups.items(), desc="evaluating groups", total=len(groups)):
        rows = [encoded_rows[index] for index in indices]
        scores = scorer(query_id, rows, indices)
        labels = [float(row["label_gain"].item()) for row in rows]
        ordering = np.argsort(scores)[::-1]
        ranked_labels = [labels[position] for position in ordering]
        ndcg_scores.append(ndcg_at_k(ranked_labels, 10))
        mrr_scores.append(mrr_at_k(ranked_labels, 10))
    return {"ndcg@10": float(np.mean(ndcg_scores) if ndcg_scores else 0.0), "mrr@10": float(np.mean(mrr_scores) if mrr_scores else 0.0)}


def evaluate_bm25(prepared: PreparedData, split_name: str = "test", max_groups: int | None = None) -> dict[str, float]:
    """Evaluate BM25 baseline, optionally on a sample of queries for speed."""
    split_frame = split_frame_by_name(prepared.search_frame, split_name)
    if split_frame.empty:
        split_frame = prepared.search_frame.copy()

    groups = {}
    for local_index, row in tqdm(
        enumerate(split_frame.itertuples(index=False)),
        desc="grouping split rows",
        total=len(split_frame),
    ):
        groups.setdefault(str(row.query_id), []).append(split_frame.index[local_index])
    groups_all = groups
    groups = _sample_groups(groups_all, max_groups=max_groups)

    all_required_indices = sorted({index for indices in groups.values() for index in indices})

    # Log label distribution for sampled groups to help diagnose zero-metric cases
    try:
        positive_counts = [sum(1 for idx in indices if float(prepared.encoded_rows[idx]["label_gain"]) > 0.0) for indices in groups.values()]
        total_positives = sum(positive_counts)
        groups_with_positive = sum(1 for c in positive_counts if c > 0)
        print(f"Eval groups: {len(groups)}; total positive labels in sample: {total_positives}; groups w/ positives: {groups_with_positive}")
        if total_positives == 0 and max_groups is not None:
            # Try to preferentially sample only groups that have positives
            positive_keys = [k for k, indices in groups_all.items() if any(float(prepared.encoded_rows[idx]["label_gain"]) > 0.0 for idx in indices)]
            if positive_keys:
                print(f"Quick-sample had no positives; re-sampling {min(len(positive_keys), max_groups)} positive-containing groups for evaluation")
                random.seed(42)
                sampled_keys = random.sample(positive_keys, min(len(positive_keys), max_groups))
                groups = {k: groups_all[k] for k in sampled_keys}
                positive_counts = [sum(1 for idx in indices if float(prepared.encoded_rows[idx]["label_gain"]) > 0.0) for indices in groups.values()]
                total_positives = sum(positive_counts)
                groups_with_positive = sum(1 for c in positive_counts if c > 0)
                print(f"After re-sampling: Eval groups: {len(groups)}; total positives: {total_positives}; groups w/ positives: {groups_with_positive}")
    except Exception:
        # Best-effort logging, don't fail evaluation for instrumentation
        pass

    # Quick/sample mode should not pay full 4.5M-document BM25 build costs.
    use_subset = max_groups is not None and len(all_required_indices) < len(prepared.search_frame)
    if use_subset:
        print(f"Building lexical scorer on sampled subset ({len(all_required_indices)} docs)...")
        subset_frame = prepared.search_frame.loc[all_required_indices]
        subset_tokenized = [tokenize(text) for text in subset_frame["product_text"].fillna("").astype(str).tolist()]
        if any(subset_tokenized):
            bm25 = _build_bm25(subset_frame, use_cache=False)
            # Track which frame indices are in the subset
            subset_indices_set = set(all_required_indices)
        else:
            print("Warning: sampled subset has no tokenized documents; falling back to full BM25 frame")
            bm25 = _build_bm25(prepared.search_frame, use_cache=True, cache_key_suffix="full")
            subset_indices_set = None
    else:
        bm25 = _build_bm25(prepared.search_frame, use_cache=True, cache_key_suffix="full")
        subset_indices_set = None

    def scorer(query_id: str, rows, row_indices: list[int]):
        query_text = rows[0]["query_text"]
        query_tokens = tokenize(query_text)
        # For subset mode, filter to only indices in the subset
        if subset_indices_set is not None:
            scores = bm25.get_scores(query_tokens, product_indices=row_indices)
        else:
            scores = bm25.get_scores(query_tokens, product_indices=row_indices)
        return [float(s) for s in scores]

    return _evaluate_groups(prepared.encoded_rows, groups, scorer)


def evaluate_model(prepared: PreparedData, checkpoint: str | None, split_name: str = "test", max_groups: int | None = None) -> dict[str, float]:
    split_frame = split_frame_by_name(prepared.search_frame, split_name)
    if split_frame.empty:
        split_frame = prepared.search_frame.copy()
    groups: dict[str, list[int]] = {}
    for local_index, row in tqdm(
        enumerate(split_frame.itertuples(index=False)),
        desc="grouping split rows",
        total=len(split_frame),
    ):
        groups.setdefault(str(row.query_id), []).append(split_frame.index[local_index])
    groups = _sample_groups(groups, max_groups=max_groups)

    device = _select_device()

    if checkpoint:
        # If user provided a basename that doesn't exist in CWD, try to find it under common output locations
        ckpt_path = Path(checkpoint)
        if not ckpt_path.exists():
            candidates = []
            if Path("outputs").exists():
                candidates.extend(list(Path("outputs").rglob(ckpt_path.name)))
            # search CWD and immediate workspace for matching filenames as a fallback
            candidates.extend(list(Path(".").rglob(ckpt_path.name)))
            if candidates:
                found = str(candidates[0])
                print(f"Warning: checkpoint '{checkpoint}' not found; using '{found}' instead")
                checkpoint = found
            else:
                raise FileNotFoundError(f"Checkpoint '{checkpoint}' not found. Searched CWD and 'outputs/' directory. Provide full path or run training to produce the checkpoint.")
        checkpoint_payload = torch.load(checkpoint, map_location=device)
        if isinstance(checkpoint_payload, dict) and "state_dict" in checkpoint_payload:
            state_dict = checkpoint_payload["state_dict"]
            model_config = checkpoint_payload.get("model_config", {})
            embedding_dim = int(model_config.get("embedding_dim", MODEL_CONFIG.embedding_dim))
            hidden_dim = int(model_config.get("hidden_dim", MODEL_CONFIG.hidden_dim))
            local_window = int(model_config.get("local_window", MODEL_CONFIG.local_window))
        else:
            state_dict = checkpoint_payload
            embedding_dim, hidden_dim, local_window = _infer_model_dimensions(state_dict)

        model = SearchReRanker(
            text_vocab_size=len(prepared.text_vocab.id_to_token),
            num_items=len(prepared.item_vocab.id_to_token),
            num_categories=len(prepared.category_vocab.id_to_token),
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            local_window=local_window,
            dropout=MODEL_CONFIG.dropout,
        ).to(device)
        model.load_state_dict(state_dict)
    else:
        model = SearchReRanker(
            text_vocab_size=len(prepared.text_vocab.id_to_token),
            num_items=len(prepared.item_vocab.id_to_token),
            num_categories=len(prepared.category_vocab.id_to_token),
            embedding_dim=MODEL_CONFIG.embedding_dim,
            hidden_dim=MODEL_CONFIG.hidden_dim,
            local_window=MODEL_CONFIG.local_window,
            dropout=MODEL_CONFIG.dropout,
        ).to(device)
    model.eval()
    print(f"Using device: {device}")

    # Log label distribution for sampled groups to detect all-zero relevance cases
    try:
        positive_counts = [sum(1 for idx in indices if float(prepared.encoded_rows[idx]["label_gain"]) > 0.0) for indices in groups.values()]
        total_positives = sum(positive_counts)
        groups_with_positive = sum(1 for c in positive_counts if c > 0)
        print(f"Eval groups: {len(groups)}; total positive labels in sample: {total_positives}; groups w/ positives: {groups_with_positive}")
        if total_positives == 0:
            print("Warning: No positive labels found in sampled groups — metrics will be 0.0. Check dataset splits and label mappings.")
    except Exception:
        pass
    default_history = next(iter(prepared.histories.values())) if prepared.histories else {
        "item_ids": torch.zeros(50, dtype=torch.long),
        "category_ids": torch.zeros(50, dtype=torch.long),
        "time_gaps": torch.zeros(50, dtype=torch.float32),
        "length": torch.tensor(0, dtype=torch.long),
    }

    def scorer(query_id: str, rows, row_indices: list[int]):
        history = prepared.histories.get(str(rows[0]["user_id"]), default_history)
        with torch.no_grad():
            query_tokens = torch.stack([row["query_tokens"] for row in rows]).to(device)
            doc_tokens = torch.stack([row["doc_tokens"] for row in rows]).to(device)
            doc_item_ids = torch.stack([row["doc_item_id"] for row in rows]).to(device)
            history_item_ids = history["item_ids"].unsqueeze(0).expand(len(rows), -1).to(device)
            history_category_ids = history["category_ids"].unsqueeze(0).expand(len(rows), -1).to(device)
            history_time_gaps = history["time_gaps"].unsqueeze(0).expand(len(rows), -1).to(device)
            history_lengths = history["length"].unsqueeze(0).expand(len(rows)).to(device)
            scores = model.score(
                query_tokens,
                doc_tokens,
                doc_item_ids,
                history_item_ids,
                history_category_ids,
                history_time_gaps,
                history_lengths,
            )
        return [float(score.item()) for score in scores]

    return _evaluate_groups(prepared.encoded_rows, groups, scorer)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BM25 and the neural reranker")
    parser.add_argument("--data-dir", default=DATA_CONFIG.data_dir)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--quick", action="store_true", help="Quick eval on 500 sample queries only")
    parser.add_argument("--max-groups", type=int, default=None, help="Explicit number of groups to evaluate (overrides --quick)")
    args = parser.parse_args()

    set_seed(42)
    # Determine evaluation sample size: explicit --max-groups overrides --quick
    if args.max_groups is not None:
        max_groups = int(args.max_groups)
    else:
        max_groups = 500 if args.quick else None
    prepared = prepare_data(args.data_dir, max_history_len=DATA_CONFIG.max_history_len, max_text_len=DATA_CONFIG.max_text_len, min_token_freq=DATA_CONFIG.min_token_freq)
    print("BM25", evaluate_bm25(prepared, split_name=args.split, max_groups=max_groups))
    print("Reranker", evaluate_model(prepared, args.checkpoint, split_name=args.split, max_groups=max_groups))


if __name__ == "__main__":
    main()
