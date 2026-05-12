from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text or "")]


@dataclass(slots=True)
class Vocabulary:
    token_to_id: dict[str, int]
    id_to_token: list[str]
    pad_token: str = "<pad>"
    unk_token: str = "<unk>"

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.pad_token]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[self.unk_token]

    def encode(self, text: str, max_length: int) -> list[int]:
        tokens = tokenize(text)
        encoded = [self.token_to_id.get(token, self.unk_id) for token in tokens[:max_length]]
        if len(encoded) < max_length:
            encoded.extend([self.pad_id] * (max_length - len(encoded)))
        return encoded


def build_vocabulary(texts: Iterable[str], min_freq: int = 1, max_size: int | None = None) -> Vocabulary:
    counts: dict[str, int] = {}
    for text in texts:
        for token in tokenize(text):
            counts[token] = counts.get(token, 0) + 1

    items = [token for token, count in counts.items() if count >= min_freq]
    items.sort(key=lambda token: (-counts[token], token))
    if max_size is not None:
        items = items[: max(0, max_size - 2)]

    id_to_token = ["<pad>", "<unk>"] + items
    token_to_id = {token: idx for idx, token in enumerate(id_to_token)}
    return Vocabulary(token_to_id=token_to_id, id_to_token=id_to_token)


def pad_sequence(values: Sequence[int], length: int, pad_value: int = 0) -> list[int]:
    values = list(values[:length])
    if len(values) < length:
        values.extend([pad_value] * (length - len(values)))
    return values


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def ndcg_at_k(relevances: Sequence[float], k: int = 10) -> float:
    ranked = list(relevances[:k])
    if not ranked:
        return 0.0
    dcg = 0.0
    for index, relevance in enumerate(ranked, start=1):
        dcg += (2.0**relevance - 1.0) / math.log2(index + 1)
    ideal = sorted(relevances, reverse=True)[:k]
    idcg = 0.0
    for index, relevance in enumerate(ideal, start=1):
        idcg += (2.0**relevance - 1.0) / math.log2(index + 1)
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(relevances: Sequence[float], k: int = 10) -> float:
    for index, relevance in enumerate(relevances[:k], start=1):
        if relevance > 0:
            return 1.0 / index
    return 0.0
