from __future__ import annotations

import random
from dataclasses import dataclass
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from src.utils import Vocabulary, build_vocabulary, normalize_text, pad_sequence, tokenize

LABEL_TO_GAIN = {
    "e": 3.0,
    "exact": 3.0,
    "exact_match": 3.0,
    "s": 2.0,
    "substitute": 2.0,
    "c": 1.0,
    "complement": 1.0,
    "i": 0.0,
    "irrelevant": 0.0,
}

SEARCH_COLUMN_ALIASES = {
    "query_id": ["query_id", "qid"],
    "query_text": ["query", "query_text", "search_query"],
    "product_id": ["product_id", "asin", "parent_asin"],
    "product_title": ["product_title", "title", "product_name"],
    "product_description": ["product_description", "description", "product_desc"],
    "product_brand": ["product_brand", "brand"],
    "product_category": ["product_category", "category", "product_category_name"],
    "split": ["split", "set", "fold"],
    "label": ["esci_label", "label", "relevance"],
}

REVIEW_COLUMN_ALIASES = {
    "user_id": ["user_id", "reviewer_id", "customer_id"],
    "product_id": ["product_id", "asin", "parent_asin"],
    "timestamp": ["timestamp", "review_time", "unixReviewTime", "date"],
    "category": ["category", "product_category", "review_category"],
    "text": ["text", "review_text", "body"],
}


def _find_column(frame: pd.DataFrame, aliases: list[str], default: str | None = None) -> str:
    lowered = {column.lower(): column for column in frame.columns}
    for alias in aliases:
        if alias.lower() in lowered:
            return lowered[alias.lower()]
    if default is not None:
        return default
    raise KeyError(f"Could not find a column matching any of: {aliases}")


def _read_any_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if path.suffix.lower() in {".jsonl", ".json"}:
        return pd.read_json(path, lines=path.suffix.lower() == ".jsonl")
    if path.suffix.lower() in {".tsv", ".tab"}:
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def _extract_text(frame: pd.DataFrame, columns: Iterable[str], label: str = "") -> pd.Series:
    values = None
    for column in columns:
        if column in frame.columns:
            tqdm.pandas(desc=f"extracting {label}:{column}" if label else f"extracting {column}")
            series = frame[column].progress_map(normalize_text)
            values = series if values is None else values + " " + series
    if values is None:
        values = pd.Series([""] * len(frame), index=frame.index)
    return values.str.replace(r"\s+", " ", regex=True).str.strip()


def discover_tables(data_dir: str | Path) -> tuple[list[Path], list[Path]]:
    root = Path(data_dir)
    search_paths = sorted(
        [path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in {".csv", ".tsv", ".jsonl", ".json", ".parquet", ".pq"}]
    )
    search_tables = [path for path in search_paths if "query" in path.name.lower() or "esci" in path.name.lower() or "shopping" in path.name.lower()]
    review_tables = [path for path in search_paths if "review" in path.name.lower() or "ratings" in path.name.lower() or "interaction" in path.name.lower()]
    return search_tables, review_tables


def load_search_frame(data_dir: str | Path) -> pd.DataFrame:
    search_tables, _ = discover_tables(data_dir)
    if not search_tables:
        return _synthetic_search_frame()

    frames = [_read_any_table(path) for path in tqdm(search_tables, desc="loading search tables")]
    frame = pd.concat(frames, ignore_index=True, sort=False)

    print(f"[2/12] Loaded {len(frame)} search records")
    print("[3/12] Normalizing search frame...")

    query_id = _find_column(frame, SEARCH_COLUMN_ALIASES["query_id"], default="query_id") if any(column.lower() in {"query_id", "qid"} for column in frame.columns) else None
    query_text = _find_column(frame, SEARCH_COLUMN_ALIASES["query_text"])
    product_id = _find_column(frame, SEARCH_COLUMN_ALIASES["product_id"])
    title_column = _find_column(frame, SEARCH_COLUMN_ALIASES["product_title"], default="") if any(column.lower() in {alias.lower() for alias in SEARCH_COLUMN_ALIASES["product_title"]} for column in frame.columns) else None
    description_column = _find_column(frame, SEARCH_COLUMN_ALIASES["product_description"], default="") if any(column.lower() in {alias.lower() for alias in SEARCH_COLUMN_ALIASES["product_description"]} for column in frame.columns) else None
    brand_column = _find_column(frame, SEARCH_COLUMN_ALIASES["product_brand"], default="") if any(column.lower() in {alias.lower() for alias in SEARCH_COLUMN_ALIASES["product_brand"]} for column in frame.columns) else None
    category_column = _find_column(frame, SEARCH_COLUMN_ALIASES["product_category"], default="") if any(column.lower() in {alias.lower() for alias in SEARCH_COLUMN_ALIASES["product_category"]} for column in frame.columns) else None
    split_column = _find_column(frame, SEARCH_COLUMN_ALIASES["split"], default="split") if any(column.lower() in {alias.lower() for alias in SEARCH_COLUMN_ALIASES["split"]} for column in frame.columns) else "split"
    label_column = _find_column(frame, SEARCH_COLUMN_ALIASES["label"], default="label") if any(column.lower() in {alias.lower() for alias in SEARCH_COLUMN_ALIASES["label"]} for column in frame.columns) else "label"

    # Normalize text columns with progress bars
    tqdm.pandas(desc="normalizing query_text")
    norm_query_text = frame[query_text].progress_map(normalize_text)
    tqdm.pandas(desc="normalizing split")
    norm_split = frame[split_column].progress_map(normalize_text).str.lower().replace({"": "train"})
    tqdm.pandas(desc="normalizing label")
    norm_label = frame[label_column].progress_map(normalize_text).str.lower()

    normalized = pd.DataFrame(
        {
            "query_id": frame[query_id] if query_id else frame.index.astype(str),
            "query_text": norm_query_text,
            "product_id": frame[product_id].astype(str),
            "product_title": _extract_text(frame, [title_column] if title_column else [], label="title"),
            "product_description": _extract_text(frame, [description_column] if description_column else [], label="desc"),
            "product_brand": _extract_text(frame, [brand_column] if brand_column else [], label="brand"),
            "product_category": _extract_text(frame, [category_column] if category_column else [], label="category"),
            "split": norm_split,
            "label": norm_label,
        }
    )
    print("  combining product text...")
    # Use apply with progress bar for visibility
    def combine_product_fields(row):
        parts = [str(row["product_title"]), str(row["product_description"]), str(row["product_brand"]), str(row["product_category"])]
        return " ".join(p for p in parts if p).replace("  ", " ").strip()
    
    tqdm.pandas(desc="product_text")
    normalized["product_text"] = normalized.progress_apply(combine_product_fields, axis=1)
    print("  mapping label gains...")
    normalized["label_gain"] = normalized["label"].map(LABEL_TO_GAIN).fillna(0.0)
    return normalized


def load_review_frame(data_dir: str | Path) -> pd.DataFrame:
    _, review_tables = discover_tables(data_dir)
    if not review_tables:
        return _synthetic_reviews_frame()

    frames = [_read_any_table(path) for path in tqdm(review_tables, desc="loading review tables")]
    frame = pd.concat(frames, ignore_index=True, sort=False)

    user_column = _find_column(frame, REVIEW_COLUMN_ALIASES["user_id"])
    product_column = _find_column(frame, REVIEW_COLUMN_ALIASES["product_id"])
    timestamp_column = _find_column(frame, REVIEW_COLUMN_ALIASES["timestamp"])
    category_column = _find_column(frame, REVIEW_COLUMN_ALIASES["category"], default="") if any(column.lower() in {alias.lower() for alias in REVIEW_COLUMN_ALIASES["category"]} for column in frame.columns) else None
    text_column = _find_column(frame, REVIEW_COLUMN_ALIASES["text"], default="") if any(column.lower() in {alias.lower() for alias in REVIEW_COLUMN_ALIASES["text"]} for column in frame.columns) else None

    print("  normalizing review frame...")
    normalized = pd.DataFrame(
        {
            "user_id": frame[user_column].astype(str),
            "product_id": frame[product_column].astype(str),
            "timestamp": pd.to_numeric(frame[timestamp_column], errors="coerce").fillna(0).astype(np.int64),
            "category": _extract_text(frame, [category_column] if category_column else [], label="review_category"),
            "text": _extract_text(frame, [text_column] if text_column else [], label="review_text"),
        }
    )
    return normalized


def _synthetic_search_frame() -> pd.DataFrame:
    rows = []
    queries = ["wireless headphones", "gaming mouse", "water bottle", "yoga mat"]
    labels = ["exact", "substitute", "complement", "irrelevant"]
    for query_index, query in enumerate(queries):
        for item_index in range(12):
            label = labels[item_index % len(labels)]
            rows.append(
                {
                    "query_id": f"q{query_index}",
                    "query_text": query,
                    "product_id": f"asin_{query_index}_{item_index}",
                    "product_title": f"{query.title()} Item {item_index}",
                    "product_description": f"Synthetic description {item_index} for {query}",
                    "product_brand": "acme",
                    "product_category": "electronics" if query_index < 2 else "sports",
                    "split": "train" if item_index < 8 else "validation" if item_index < 10 else "test",
                    "label": label,
                    "product_text": f"{query.title()} Item {item_index} Synthetic description {item_index} for {query} acme",
                    "label_gain": LABEL_TO_GAIN[label],
                }
            )
    return pd.DataFrame(rows)


def _synthetic_reviews_frame() -> pd.DataFrame:
    rows = []
    for user_index in range(6):
        for step in range(12):
            rows.append(
                {
                    "user_id": f"u{user_index}",
                    "product_id": f"asin_{user_index % 4}_{step % 8}",
                    "timestamp": 1_700_000_000 + user_index * 1000 + step * 100,
                    "category": "electronics" if user_index % 2 == 0 else "sports",
                    "text": f"synthetic review {step}",
                }
            )
    return pd.DataFrame(rows)


def build_user_histories(review_frame: pd.DataFrame, max_history_len: int = 50) -> dict[str, list[dict[str, object]]]:
    histories: dict[str, list[dict[str, object]]] = {}
    if review_frame.empty:
        return histories

    ordered = review_frame.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    for user_id, group in ordered.groupby("user_id", sort=False):
        sequence = [
            {
                "product_id": row.product_id,
                "category": row.category,
                "timestamp": int(row.timestamp),
                "text": row.text,
            }
            for row in group.itertuples(index=False)
        ]
        histories[user_id] = sequence[-max_history_len:]
    return histories


def build_item_vocabulary(search_frame: pd.DataFrame, review_frame: pd.DataFrame) -> Vocabulary:
    texts = []
    if not search_frame.empty:
        texts.extend(search_frame["product_id"].astype(str).tolist())
    if not review_frame.empty:
        texts.extend(review_frame["product_id"].astype(str).tolist())
    return build_vocabulary(texts, min_freq=1)


def build_text_vocabulary(search_frame: pd.DataFrame, review_frame: pd.DataFrame, min_freq: int = 2) -> Vocabulary:
    texts: list[str] = []
    if not search_frame.empty:
        texts.extend(search_frame["query_text"].tolist())
        texts.extend(search_frame["product_text"].tolist())
    if not review_frame.empty and "text" in review_frame:
        texts.extend(review_frame["text"].tolist())
    return build_vocabulary(texts, min_freq=min_freq)


def build_category_vocabulary(search_frame: pd.DataFrame, review_frame: pd.DataFrame) -> Vocabulary:
    categories: list[str] = []
    if not search_frame.empty:
        categories.extend(search_frame["product_category"].fillna("").astype(str).tolist())
    if not review_frame.empty:
        categories.extend(review_frame["category"].fillna("").astype(str).tolist())
    return build_vocabulary(categories, min_freq=1)


def build_query_groups(search_frame: pd.DataFrame) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for index, query_id in enumerate(search_frame["query_id"].astype(str).tolist()):
        groups.setdefault(query_id, []).append(index)
    return groups


def build_product_user_index(review_frame: pd.DataFrame) -> dict[str, list[str]]:
    product_users: dict[str, list[str]] = defaultdict(list)
    if review_frame.empty:
        return product_users

    deduped = review_frame[["product_id", "user_id"]].dropna().drop_duplicates()
    for row in deduped.itertuples(index=False):
        product_users[str(row.product_id)].append(str(row.user_id))
    return product_users


def build_user_category_index(review_frame: pd.DataFrame) -> dict[str, set[str]]:
    category_index: dict[str, set[str]] = defaultdict(set)
    if review_frame.empty:
        return category_index

    for row in review_frame[["user_id", "category"]].dropna().itertuples(index=False):
        category_index[str(row.user_id)].add(str(row.category))
    return category_index


def _token_overlap(left: str, right: str) -> int:
    return len(set(tokenize(left)) & set(tokenize(right)))


def build_query_user_lookup(search_frame: pd.DataFrame, review_frame: pd.DataFrame, histories: dict[str, list[dict[str, object]]]) -> dict[str, str]:
    if search_frame.empty:
        return {}

    product_users = build_product_user_index(review_frame)
    user_categories = build_user_category_index(review_frame)
    user_activity = review_frame.groupby("user_id").size().to_dict() if not review_frame.empty else {}
    all_users = list(histories.keys()) if histories else list(user_activity.keys())
    query_lookup: dict[str, str] = {}

    for query_id, group in tqdm(search_frame.groupby("query_id", sort=False), desc="building query-user lookup", total=search_frame["query_id"].nunique()):
        group = group.copy()
        positive_rows = group[group["label_gain"] > 0.0]
        candidate_scores: dict[str, float] = defaultdict(float)

        for row in positive_rows.itertuples(index=False):
            row_users = product_users.get(str(row.product_id), [])
            if not row_users:
                continue
            for user_id in row_users:
                candidate_scores[user_id] += 2.0 + float(row.label_gain)

        if not candidate_scores:
            query_categories = set(group["product_category"].fillna("").astype(str).tolist())
            query_text = str(group.iloc[0]["query_text"])
            for user_id, categories in user_categories.items():
                category_overlap = len(query_categories & categories)
                if category_overlap == 0:
                    continue
                candidate_scores[user_id] += float(category_overlap) + float(user_activity.get(user_id, 0)) / 100.0

            if not candidate_scores and all_users:
                query_text = str(group.iloc[0]["query_text"])
                for user_id in all_users:
                    history = histories.get(user_id, [])
                    history_text = " ".join(str(entry.get("text", "")) for entry in history)
                    candidate_scores[user_id] += float(_token_overlap(query_text, history_text)) + float(user_activity.get(user_id, 0)) / 100.0

        if candidate_scores:
            query_lookup[str(query_id)] = max(candidate_scores.items(), key=lambda item: (item[1], item[0]))[0]
        elif all_users:
            query_lookup[str(query_id)] = all_users[0]

    return query_lookup


def build_query_negative_pools(search_frame: pd.DataFrame) -> dict[str, list[int]]:
    pools: dict[str, list[int]] = {}
    if search_frame.empty:
        return pools

    for query_id, group in tqdm(search_frame.groupby("query_id", sort=False), desc="building negative pools", total=search_frame["query_id"].nunique()):
        positives = group[group["label_gain"] > 0.0]
        positive_categories = set(positives["product_category"].fillna("").astype(str).tolist())
        query_text = str(group.iloc[0]["query_text"])

        candidates = group[group["label_gain"] <= 0.0].copy()
        if candidates.empty:
            candidates = group.copy()

        def hardness(row: pd.Series) -> tuple[float, float, float, float]:
            category_bonus = 1.0 if str(row.get("product_category", "")) in positive_categories and positive_categories else 0.0
            overlap_bonus = float(_token_overlap(query_text, str(row.get("product_text", ""))))
            brand_bonus = 1.0 if any(str(row.get("product_brand", "")) and str(row.get("product_brand", "")) == str(pos.get("product_brand", "")) for _, pos in positives.iterrows()) else 0.0
            return (float(row.get("label_gain", 0.0)), -(category_bonus + brand_bonus), -overlap_bonus, float(row.name))

        ranked = sorted(candidates.index.tolist(), key=lambda index: hardness(candidates.loc[index]))
        pools[str(query_id)] = ranked

    return pools


def attach_query_users(search_frame: pd.DataFrame, query_user_lookup: dict[str, str]) -> pd.DataFrame:
    annotated = search_frame.copy()
    annotated["user_id"] = annotated["query_id"].map(query_user_lookup)
    if annotated["user_id"].isna().any():
        fallback_user = next(iter(query_user_lookup.values()), None)
        if fallback_user is not None:
            annotated["user_id"] = annotated["user_id"].fillna(fallback_user)
    return annotated


def split_frame_by_name(search_frame: pd.DataFrame, split_name: str) -> pd.DataFrame:
    if search_frame.empty:
        return search_frame.copy()
    normalized = search_frame["split"].fillna("train").astype(str).str.lower()
    return search_frame.loc[normalized == split_name].copy()


def build_bm25_corpus(search_frame: pd.DataFrame) -> list[list[str]]:
    return [row.split() for row in search_frame["product_text"].fillna("").astype(str).tolist()]


def encode_histories(
    histories: dict[str, list[dict[str, object]]],
    item_vocab: Vocabulary,
    category_vocab: Vocabulary,
    max_history_len: int,
) -> dict[str, dict[str, torch.Tensor]]:
    encoded: dict[str, dict[str, torch.Tensor]] = {}
    for user_id, sequence in tqdm(histories.items(), desc="encoding histories", total=len(histories)):
        item_ids = [item_vocab.token_to_id.get(str(entry["product_id"]), item_vocab.unk_id) for entry in sequence]
        category_ids = [category_vocab.token_to_id.get(str(entry["category"]), category_vocab.unk_id) for entry in sequence]
        timestamps = [int(entry["timestamp"]) for entry in sequence]
        if timestamps:
            deltas = [0.0]
            for previous, current in zip(timestamps, timestamps[1:]):
                deltas.append(max(0.0, float(current - previous) / 86_400.0))
        else:
            deltas = []
        encoded[user_id] = {
            "item_ids": torch.tensor(pad_sequence(item_ids, max_history_len, item_vocab.pad_id), dtype=torch.long),
            "category_ids": torch.tensor(pad_sequence(category_ids, max_history_len, category_vocab.pad_id), dtype=torch.long),
            "time_gaps": torch.tensor(pad_sequence(deltas, max_history_len, 0.0), dtype=torch.float32),
            "length": torch.tensor(min(len(sequence), max_history_len), dtype=torch.long),
        }
    return encoded


def encode_rows(
    search_frame: pd.DataFrame,
    text_vocab: Vocabulary,
    item_vocab: Vocabulary,
    max_text_len: int,
) -> list[dict[str, torch.Tensor | str]]:
    encoded_rows: list[dict[str, torch.Tensor | str]] = []
    for row in tqdm(search_frame.itertuples(index=False), desc="encoding rows", total=len(search_frame)):
        query_tokens = torch.tensor(text_vocab.encode(row.query_text, max_text_len), dtype=torch.long)
        doc_tokens = torch.tensor(text_vocab.encode(row.product_text, max_text_len), dtype=torch.long)
        encoded_rows.append(
            {
                "query_tokens": query_tokens,
                "doc_tokens": doc_tokens,
                "doc_item_id": torch.tensor(item_vocab.token_to_id.get(str(row.product_id), item_vocab.unk_id), dtype=torch.long),
                "label_gain": torch.tensor(float(row.label_gain), dtype=torch.float32),
                "query_text": str(row.query_text),
                "doc_text": str(row.product_text),
                "query_id": str(row.query_id),
                "product_id": str(row.product_id),
                "user_id": str(row.user_id),
            }
        )
    return encoded_rows


class PairwiseRankingDataset(Dataset):
    def __init__(
        self,
        search_frame: pd.DataFrame,
        encoded_rows: list[dict[str, torch.Tensor | str]],
        user_histories: dict[str, dict[str, torch.Tensor]],
        query_groups: dict[str, list[int]],
        negative_pools: dict[str, list[int]],
        max_samples: int | None = None,
    ) -> None:
        self.search_frame = search_frame.copy()
        self.encoded_rows = encoded_rows
        self.user_histories = user_histories
        self.query_groups = query_groups
        self.negative_pools = negative_pools
        self.rng = random.Random(13)
        self.positive_indices = [index for index, row in self.search_frame.iterrows() if float(row["label_gain"]) > 0.0]
        if not self.positive_indices:
            self.positive_indices = list(self.search_frame.index)
        self.max_samples = max_samples

    def __len__(self) -> int:
        if self.max_samples is None:
            return len(self.positive_indices)
        return min(self.max_samples, len(self.positive_indices))

    def _sample_negative(self, query_id: str, positive_index: int) -> int:
        candidates = [index for index in self.negative_pools.get(query_id, []) if index != positive_index]
        if candidates:
            top_slice = candidates[: min(5, len(candidates))]
            return self.rng.choice(top_slice)

        group = [index for index in self.query_groups.get(query_id, []) if index != positive_index]
        if not group:
            return positive_index
        return self.rng.choice(group)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        positive_index = self.positive_indices[index % len(self.positive_indices)]
        positive_row = self.search_frame.loc[positive_index]
        negative_index = self._sample_negative(str(positive_row.query_id), positive_index)

        query_tokens = self.encoded_rows[positive_index]["query_tokens"]
        user_id = str(positive_row.user_id)
        history = self.user_histories.get(user_id)
        if history is None:
            if self.user_histories:
                template = next(iter(self.user_histories.values()))
                history = {
                    "item_ids": torch.zeros_like(template["item_ids"]),
                    "category_ids": torch.zeros_like(template["category_ids"]),
                    "time_gaps": torch.zeros_like(template["time_gaps"]),
                    "length": torch.tensor(0, dtype=torch.long),
                }
            else:
                history = {
                    "item_ids": torch.zeros(50, dtype=torch.long),
                    "category_ids": torch.zeros(50, dtype=torch.long),
                    "time_gaps": torch.zeros(50, dtype=torch.float32),
                    "length": torch.tensor(0, dtype=torch.long),
                }

        positive = self.encoded_rows[positive_index]
        negative = self.encoded_rows[negative_index]
        return {
            "query_tokens": query_tokens,
            "pos_doc_tokens": positive["doc_tokens"],
            "neg_doc_tokens": negative["doc_tokens"],
            "pos_doc_item_id": positive["doc_item_id"],
            "neg_doc_item_id": negative["doc_item_id"],
            "pos_label_gain": positive["label_gain"],
            "neg_label_gain": negative["label_gain"],
            "history_item_ids": history["item_ids"],
            "history_category_ids": history["category_ids"],
            "history_time_gaps": history["time_gaps"],
            "history_length": history["length"],
        }


@dataclass(slots=True)
class PreparedData:
    search_frame: pd.DataFrame
    review_frame: pd.DataFrame
    text_vocab: Vocabulary
    item_vocab: Vocabulary
    category_vocab: Vocabulary
    histories: dict[str, dict[str, torch.Tensor]]
    encoded_rows: list[dict[str, torch.Tensor | str]]
    query_groups: dict[str, list[int]]
    query_user_lookup: dict[str, str]
    negative_pools: dict[str, list[int]]


def prepare_data(data_dir: str | Path, max_history_len: int = 50, max_text_len: int = 64, min_token_freq: int = 2, max_training_rows: int | None = None, force_recompute: bool = False) -> PreparedData:
    print("[1/12] Loading search frame...")
    search_frame = load_search_frame(data_dir)
    print("[4/12] Loading review frame...")
    review_frame = load_review_frame(data_dir)
    print(f"[5/12] Loaded {len(review_frame)} review records")
    print("[6/12] Building user histories...")
    raw_histories = build_user_histories(review_frame, max_history_len=max_history_len)
    print(f"[7/12] Built {len(raw_histories)} user histories")
    print("[8/12] Building vocabularies...")
    item_vocab = build_item_vocabulary(search_frame, review_frame)
    text_vocab = build_text_vocabulary(search_frame, review_frame, min_freq=min_token_freq)
    category_vocab = build_category_vocabulary(search_frame, review_frame)
    print(f"[9/12] Text vocab: {len(text_vocab.id_to_token)}, Item vocab: {len(item_vocab.id_to_token)}, Category vocab: {len(category_vocab.id_to_token)}")
    print("[10/12] Building query-user lookup...")
    query_user_lookup = build_query_user_lookup(search_frame, review_frame, raw_histories)
    search_frame = attach_query_users(search_frame, query_user_lookup)
    print("[11/12] Encoding histories...")
    histories = encode_histories(raw_histories, item_vocab, category_vocab, max_history_len)
    
    # Early sampling before encoding: drastically speeds up training on subsets
    training_frame = search_frame
    if max_training_rows is not None and len(search_frame) > max_training_rows:
        print(f"  sampling ~{max_training_rows} training rows from {len(search_frame)} total...")
        query_groups_full = build_query_groups(search_frame)
        all_qids = list(query_groups_full.keys())
        random.shuffle(all_qids)
        sampled_indices = []
        sampled_queries_count = 0
        for qid in all_qids:
            sampled_indices.extend(query_groups_full[qid])
            sampled_queries_count += 1
            if len(sampled_indices) >= max_training_rows:
                break
        training_frame = search_frame.iloc[sorted(sampled_indices)].reset_index(drop=True)
        print(f"  using {len(training_frame)} rows from {sampled_queries_count} sampled queries")
    
    print("[12/12] Encoding rows...")
    encoded_rows = encode_rows(training_frame, text_vocab, item_vocab, max_text_len)
    print("[13/12] Building query groups and negative pools...")
    query_groups = build_query_groups(training_frame)
    negative_pools = build_query_negative_pools(training_frame)
    print("✓ Data preparation complete")
    return PreparedData(
        search_frame=training_frame,
        review_frame=review_frame,
        text_vocab=text_vocab,
        item_vocab=item_vocab,
        category_vocab=category_vocab,
        histories=histories,
        encoded_rows=encoded_rows,
        query_groups=query_groups,
        query_user_lookup=query_user_lookup,
        negative_pools=negative_pools,
    )
