import torch
import torch.nn as nn
import math
from typing import Optional


class LearnedPositionalEmbedding(nn.Module):
    def __init__(self, max_seq_len: int, d_model: int):
        super().__init__()
        self.embedding = nn.Embedding(max_seq_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        return self.embedding(positions)


class SinusoidalPositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, max_seq_len: int = 2048):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pe[:, : x.shape[1], :]


class RoPEEmbedding(nn.Module):
    def __init__(self, d_model: int, max_seq_len: int = 2048, theta: float = 10000.0, scaling: Optional[float] = None):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.scaling = scaling
        inv_freq = 1.0 / (theta ** (torch.arange(0, d_model, 2).float() / d_model))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        t = torch.arange(seq_len, device=x.device, dtype=torch.float)
        freqs = torch.outer(t, self.inv_freq)
        if self.scaling is not None:
            freqs = freqs * self.scaling
        emb = torch.cat([freqs, freqs], dim=-1)
        cos_emb = emb.cos()
        sin_emb = emb.sin()
        return cos_emb.unsqueeze(0), sin_emb.unsqueeze(0)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat([-x2 * sin + x1 * cos, x1 * sin + x2 * cos], dim=-1)


class ALiBiEmbedding(nn.Module):
    def __init__(self, n_heads: int, max_seq_len: int = 2048):
        super().__init__()
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len
        slopes = 2 ** (-torch.arange(1, n_heads + 1, dtype=torch.float32) / n_heads)
        self.register_buffer("slopes", slopes, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        distance = torch.arange(seq_len, device=x.device).unsqueeze(0)
        bias = -distance.unsqueeze(1) * self.slopes.unsqueeze(0)
        return bias


def build_positional_embedding(config) -> nn.Module:
    embed_type = getattr(config, "pos_embed", "learned")
    if embed_type == "learned":
        return LearnedPositionalEmbedding(config.seq_len, config.d_model)
    if embed_type == "sinusoidal":
        return SinusoidalPositionalEmbedding(config.d_model, config.seq_len)
    if embed_type == "rope":
        return RoPEEmbedding(
            config.d_model,
            config.seq_len,
            theta=getattr(config, "rope_theta", 10000.0),
            scaling=getattr(config, "rope_scaling", None),
        )
    if embed_type == "alibi":
        return ALiBiEmbedding(
            config.n_heads,
            max_seq_len=getattr(config, "seq_len", 2048),
        )
    if embed_type == "none":
        return nn.Identity()
    raise ValueError(f"Unknown positional embedding type: {embed_type}")