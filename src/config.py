from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class DataConfig:
    data_dir: str = "data/raw"
    max_history_len: int = 50
    max_text_len: int = 64
    min_token_freq: int = 2
    synthetic_rows: int = 48


@dataclass(slots=True)
class ModelConfig:
    embedding_dim: int = 96
    hidden_dim: int = 128
    local_window: int = 10
    item_dim: int = 64
    dropout: float = 0.1


@dataclass(slots=True)
class TrainConfig:
    batch_size: int = 16
    epochs: int = 3
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    warmup_steps: int = 50
    max_grad_norm: float = 1.0
    seed: int = 42
    max_samples_per_epoch: int | None = 100000


DATA_CONFIG = DataConfig()
MODEL_CONFIG = ModelConfig()
TRAIN_CONFIG = TrainConfig()
