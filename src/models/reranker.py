from __future__ import annotations

import torch
from torch import nn

from src.models.hstu import HSTUEncoder


class TextEncoder(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.projection = nn.Sequential(nn.Linear(embedding_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        mask = tokens.ne(0).float().unsqueeze(-1)
        embedded = self.embedding(tokens)
        summed = (embedded * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp_min(1.0)
        pooled = summed / lengths
        return self.projection(pooled)


class SearchReRanker(nn.Module):
    def __init__(
        self,
        text_vocab_size: int,
        num_items: int,
        num_categories: int,
        embedding_dim: int = 96,
        hidden_dim: int = 128,
        local_window: int = 10,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.query_encoder = TextEncoder(text_vocab_size, embedding_dim, hidden_dim, dropout=dropout)
        self.doc_encoder = TextEncoder(text_vocab_size, embedding_dim, hidden_dim, dropout=dropout)
        self.user_encoder = HSTUEncoder(num_items, num_categories, embedding_dim=embedding_dim, hidden_dim=hidden_dim, local_window=local_window, dropout=dropout)
        self.doc_item_embedding = nn.Embedding(num_items, hidden_dim, padding_idx=0)
        feature_dim = hidden_dim * 4 + 4
        self.scorer = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def encode_user(self, history_item_ids: torch.Tensor, history_category_ids: torch.Tensor, history_time_gaps: torch.Tensor, history_length: torch.Tensor) -> torch.Tensor:
        return self.user_encoder(history_item_ids, history_category_ids, history_time_gaps, history_length)

    def _score_from_vectors(
        self,
        user_vector: torch.Tensor,
        query_vector: torch.Tensor,
        doc_vector: torch.Tensor,
        doc_item_ids: torch.Tensor,
        bm25_scores: torch.Tensor | None = None,
    ) -> torch.Tensor:
        item_vector = self.doc_item_embedding(doc_item_ids)
        interaction_user = (user_vector * item_vector).sum(dim=-1, keepdim=True)
        interaction_query = (query_vector * doc_vector).sum(dim=-1, keepdim=True)
        cosine_proxy = torch.nn.functional.cosine_similarity(user_vector, doc_vector, dim=-1, eps=1e-6).unsqueeze(-1)
        bm25 = bm25_scores.unsqueeze(-1) if bm25_scores is not None else torch.zeros_like(interaction_user)
        features = torch.cat([user_vector, query_vector, doc_vector, item_vector, interaction_user, interaction_query, cosine_proxy, bm25], dim=-1)
        return self.scorer(features).squeeze(-1)

    def score(
        self,
        query_tokens: torch.Tensor,
        doc_tokens: torch.Tensor,
        doc_item_ids: torch.Tensor,
        history_item_ids: torch.Tensor,
        history_category_ids: torch.Tensor,
        history_time_gaps: torch.Tensor,
        history_length: torch.Tensor,
        bm25_scores: torch.Tensor | None = None,
    ) -> torch.Tensor:
        user_vector = self.encode_user(history_item_ids, history_category_ids, history_time_gaps, history_length)
        query_vector = self.query_encoder(query_tokens)
        doc_vector = self.doc_encoder(doc_tokens)
        return self._score_from_vectors(user_vector, query_vector, doc_vector, doc_item_ids, bm25_scores=bm25_scores)

    def score_pairwise(
        self,
        query_tokens: torch.Tensor,
        pos_doc_tokens: torch.Tensor,
        neg_doc_tokens: torch.Tensor,
        pos_doc_item_ids: torch.Tensor,
        neg_doc_item_ids: torch.Tensor,
        history_item_ids: torch.Tensor,
        history_category_ids: torch.Tensor,
        history_time_gaps: torch.Tensor,
        history_length: torch.Tensor,
        pos_bm25_scores: torch.Tensor | None = None,
        neg_bm25_scores: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        user_vector = self.encode_user(history_item_ids, history_category_ids, history_time_gaps, history_length)
        query_vector = self.query_encoder(query_tokens)
        pos_doc_vector = self.doc_encoder(pos_doc_tokens)
        neg_doc_vector = self.doc_encoder(neg_doc_tokens)
        pos_scores = self._score_from_vectors(user_vector, query_vector, pos_doc_vector, pos_doc_item_ids, bm25_scores=pos_bm25_scores)
        neg_scores = self._score_from_vectors(user_vector, query_vector, neg_doc_vector, neg_doc_item_ids, bm25_scores=neg_bm25_scores)
        return pos_scores, neg_scores
