from __future__ import annotations

import math

import torch
from torch import nn


class RelativeTemporalEncoding(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))

    def forward(self, gaps: torch.Tensor) -> torch.Tensor:
        return self.projection(gaps.unsqueeze(-1))


class ReLU2Attention(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(hidden_dim)

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        query = self.query(hidden)
        key = self.key(hidden)
        value = self.value(hidden)
        scores = torch.matmul(query, key.transpose(-1, -2)) / self.scale
        causal_mask = torch.triu(torch.ones(scores.shape[-2], scores.shape[-1], device=scores.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
        scores = torch.relu(scores).pow(2)
        weights = scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        weights = self.dropout(weights)
        output = torch.matmul(weights, value)
        output = output.masked_fill(~mask.unsqueeze(-1), 0.0)
        return output


class ChunkAttention(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.attention = ReLU2Attention(hidden_dim, dropout=dropout)

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.attention(hidden, mask)


class HSTUEncoder(nn.Module):
    def __init__(
        self,
        num_items: int,
        num_categories: int,
        embedding_dim: int = 96,
        hidden_dim: int = 128,
        local_window: int = 10,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.local_window = local_window
        self.item_embedding = nn.Embedding(num_items, embedding_dim, padding_idx=0)
        self.category_embedding = nn.Embedding(num_categories, embedding_dim, padding_idx=0)
        self.time_encoding = RelativeTemporalEncoding(embedding_dim)
        self.input_projection = nn.Linear(embedding_dim * 3, hidden_dim)
        self.local_attention = ChunkAttention(hidden_dim, dropout=dropout)
        self.global_attention = ChunkAttention(hidden_dim, dropout=dropout)
        self.final_projection = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))

    def _chunk_sequence(self, hidden: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, hidden_dim = hidden.shape
        chunk_count = max(1, math.ceil(sequence_length / self.local_window))
        padded_length = chunk_count * self.local_window
        if padded_length > sequence_length:
            padding = padded_length - sequence_length
            hidden = torch.cat([hidden, hidden.new_zeros(batch_size, padding, hidden_dim)], dim=1)
            mask = torch.cat([mask, mask.new_zeros(batch_size, padding)], dim=1)
        hidden = hidden.view(batch_size, chunk_count, self.local_window, hidden_dim)
        mask = mask.view(batch_size, chunk_count, self.local_window)
        return hidden, mask

    def forward(
        self,
        item_ids: torch.Tensor,
        category_ids: torch.Tensor,
        time_gaps: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        mask = torch.arange(item_ids.size(1), device=item_ids.device)[None, :] < lengths[:, None]
        item_hidden = self.item_embedding(item_ids)
        category_hidden = self.category_embedding(category_ids)
        time_hidden = self.time_encoding(time_gaps)
        hidden = torch.cat([item_hidden, category_hidden, time_hidden], dim=-1)
        hidden = self.input_projection(hidden)

        chunk_hidden, chunk_mask = self._chunk_sequence(hidden, mask)
        batch_size, chunk_count, window_size, hidden_dim = chunk_hidden.shape
        local_outputs = []
        for chunk_index in range(chunk_count):
            local_hidden = chunk_hidden[:, chunk_index]
            local_mask = chunk_mask[:, chunk_index]
            attended = self.local_attention(local_hidden, local_mask)
            summary = attended[:, -1]
            summary = summary.masked_fill(~local_mask.any(dim=-1, keepdim=True), 0.0)
            local_outputs.append(summary)
        chunk_summaries = torch.stack(local_outputs, dim=1)
        chunk_mask = chunk_mask.any(dim=-1)
        global_context = self.global_attention(chunk_summaries, chunk_mask)
        final_index = chunk_mask.long().sum(dim=1).clamp_min(1) - 1
        batch_indices = torch.arange(batch_size, device=item_ids.device)
        user_vector = global_context[batch_indices, final_index]
        return self.final_projection(user_vector)
