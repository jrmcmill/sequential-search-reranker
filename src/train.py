from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.config import DATA_CONFIG, MODEL_CONFIG, TRAIN_CONFIG
from src.dataset import PairwiseRankingDataset, PreparedData, prepare_data, split_frame_by_name
from src.evaluate import evaluate_bm25, evaluate_model
from src.models import SearchReRanker
from src.utils import set_seed


def _collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    keys = batch[0].keys()
    collated: dict[str, torch.Tensor] = {}
    for key in keys:
        values = [sample[key] for sample in batch]
        if isinstance(values[0], torch.Tensor):
            collated[key] = torch.stack(values)
    return collated


def train_one_epoch(model: SearchReRanker, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device, verbose: bool = False) -> float:
    model.train()
    total_loss = 0.0
    iterator = tqdm(loader, desc="train", leave=False) if verbose else loader
    for batch in iterator:
        batch = {key: value.to(device) for key, value in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        pos_scores, neg_scores = model.score_pairwise(
            batch["query_tokens"],
            batch["pos_doc_tokens"],
            batch["neg_doc_tokens"],
            batch["pos_doc_item_id"],
            batch["neg_doc_item_id"],
            batch["history_item_ids"],
            batch["history_category_ids"],
            batch["history_time_gaps"],
            batch["history_length"],
            batch.get("pos_label_gain"),
            batch.get("neg_label_gain"),
        )
        loss = -torch.nn.functional.logsigmoid(pos_scores - neg_scores).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN_CONFIG.max_grad_norm)
        optimizer.step()
        total_loss += float(loss.item()) * len(batch["query_tokens"])
    return total_loss / max(1, len(loader.dataset))


def build_model(prepared: PreparedData, embedding_dim: int | None = None, hidden_dim: int | None = None) -> SearchReRanker:
    embedding_dim = MODEL_CONFIG.embedding_dim if embedding_dim is None else embedding_dim
    hidden_dim = MODEL_CONFIG.hidden_dim if hidden_dim is None else hidden_dim
    return SearchReRanker(
        text_vocab_size=len(prepared.text_vocab.id_to_token),
        num_items=len(prepared.item_vocab.id_to_token),
        num_categories=len(prepared.category_vocab.id_to_token),
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        local_window=MODEL_CONFIG.local_window,
        dropout=MODEL_CONFIG.dropout,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the personalized search reranker")
    parser.add_argument("--data-dir", default=DATA_CONFIG.data_dir)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=TRAIN_CONFIG.epochs)
    parser.add_argument("--batch-size", type=int, default=TRAIN_CONFIG.batch_size)
    parser.add_argument("--max-samples", type=int, default=TRAIN_CONFIG.max_samples_per_epoch)
    parser.add_argument("--max-training-rows", type=int, default=None, help="Max rows to encode for training (None = use all). Auto-set to 100k for FAST_TRAIN.")
    args = parser.parse_args()

    set_seed(TRAIN_CONFIG.seed)
    # allow CLI override for per-epoch sample budget
    if args.max_samples is not None:
        TRAIN_CONFIG.max_samples_per_epoch = args.max_samples
    fast_train = os.environ.get("FAST_TRAIN", "0") == "1"
    run_pre_eval = os.environ.get("RUN_PRE_EVAL", "0") == "1"
    max_training_rows = args.max_training_rows
    if fast_train and max_training_rows is None:
        max_training_rows = 100000  # ~2 min encoding instead of 3.5 min for FAST_TRAIN
    # Optimize for fast training: reduce per-epoch samples and use larger batches
    if fast_train and args.max_samples == TRAIN_CONFIG.max_samples_per_epoch:
        TRAIN_CONFIG.max_samples_per_epoch = 50000  # Smaller batch per epoch for speed
    if fast_train and args.batch_size == TRAIN_CONFIG.batch_size:
        args.batch_size = 64  # Larger batches = fewer iterations
    model_embedding_dim = min(MODEL_CONFIG.embedding_dim, 64) if fast_train else MODEL_CONFIG.embedding_dim
    model_hidden_dim = min(MODEL_CONFIG.hidden_dim, 64) if fast_train else MODEL_CONFIG.hidden_dim
    prepared = prepare_data(args.data_dir, max_history_len=DATA_CONFIG.max_history_len, max_text_len=DATA_CONFIG.max_text_len, min_token_freq=DATA_CONFIG.min_token_freq, max_training_rows=max_training_rows)

    train_frame = split_frame_by_name(prepared.search_frame, "train")
    validation_frame = split_frame_by_name(prepared.search_frame, "validation")
    if validation_frame.empty:
        validation_frame = split_frame_by_name(prepared.search_frame, "val")
    if validation_frame.empty:
        validation_frame = train_frame.sample(frac=0.1, random_state=TRAIN_CONFIG.seed) if len(train_frame) > 10 else train_frame

    train_index_set = set(train_frame.index)
    train_groups: dict[str, list[int]] = {}
    for query_id, indices in tqdm(prepared.query_groups.items(), desc="filtering train groups", total=len(prepared.query_groups)):
        filtered_indices = [index for index in indices if index in train_index_set]
        if filtered_indices:
            train_groups[query_id] = filtered_indices

    train_negative_pools: dict[str, list[int]] = {}
    for query_id, indices in tqdm(prepared.negative_pools.items(), desc="filtering train negatives", total=len(prepared.negative_pools)):
        filtered_indices = [index for index in indices if index in train_index_set]
        if filtered_indices:
            train_negative_pools[query_id] = filtered_indices

    train_dataset = PairwiseRankingDataset(
        train_frame,
        prepared.encoded_rows,
        prepared.histories,
        train_groups,
        train_negative_pools,
        max_samples=TRAIN_CONFIG.max_samples_per_epoch,
    )
    # macOS DataLoaders with num_workers are often slower; use 0 for faster training
    num_workers = 0 if sys.platform == "darwin" else min(4, (os.cpu_count() or 1))
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=_collate,
        pin_memory=torch.cuda.is_available(),  # Only pin for CUDA, not needed for MPS/CPU
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
    )

    if fast_train:
        print("FAST_TRAIN enabled: reducing model size for speed")

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"Using device: {device}")
    model = build_model(prepared, embedding_dim=model_embedding_dim, hidden_dim=model_hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRAIN_CONFIG.learning_rate, weight_decay=TRAIN_CONFIG.weight_decay)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_model.pt"
    best_metric = -1.0
    trained_any_epoch = False
    checkpoint_metadata = {
        "state_dict": None,
        "model_config": {
            "embedding_dim": model_embedding_dim,
            "hidden_dim": model_hidden_dim,
            "local_window": MODEL_CONFIG.local_window,
        },
    }

    # Skip expensive pre-training BM25 evaluation by default — set env RUN_PRE_EVAL=1 to enable
    if run_pre_eval:
        print("Baseline:", evaluate_bm25(prepared, split_name="test"))
    else:
        print("Skipping pre-training BM25 evaluation (set RUN_PRE_EVAL=1 to enable)")

    # Choose a small validation sample to keep per-epoch validation fast
    per_epoch_eval_groups = 500 if fast_train else 2000

    for epoch in tqdm(range(1, args.epochs + 1), desc="epochs"):
        trained_any_epoch = True
        loss = train_one_epoch(model, train_loader, optimizer, device, verbose=False)
        print(f"epoch={epoch} loss={loss:.4f}")
        checkpoint = output_dir / f"epoch_{epoch}.pt"
        checkpoint_metadata["state_dict"] = model.state_dict()
        torch.save(checkpoint_metadata, checkpoint)
        # Skip per-epoch validation in FAST_TRAIN to save time
        if fast_train:
            torch.save(checkpoint_metadata, checkpoint_path)
        else:
            validation_metrics = evaluate_model(prepared, str(checkpoint), split_name="validation", max_groups=per_epoch_eval_groups)
            print("validation", validation_metrics)
            if validation_metrics["ndcg@10"] > best_metric:
                best_metric = validation_metrics["ndcg@10"]
                torch.save(checkpoint_metadata, checkpoint_path)

    if not trained_any_epoch:
        print("No training epochs requested; skipping final test evaluation")
        return

    print("best checkpoint", checkpoint_path)
    print("test", evaluate_model(prepared, str(checkpoint_path), split_name="test"))


if __name__ == "__main__":
    main()
