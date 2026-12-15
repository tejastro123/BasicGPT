"""Self-attention from scratch: scaled dot-product attention with causal masking."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """q,k,v: (..., seq_len, d_k). mask: (..., seq_len, seq_len) bool, True = keep."""
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)  # (..., seq_len, seq_len)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = F.softmax(scores, dim=-1)
    if dropout is not None:
        attn = dropout(attn)
    out = attn @ v  # (..., seq_len, d_k)
    return out, attn


class SingleHeadSelfAttention(nn.Module):
    """One attention head, causal (autoregressive) masked. Useful as a teaching
    building block; the real model uses MultiHeadAttention (see mha.py)."""

    def __init__(self, d_model, d_k, max_seq_len, dropout=0.0):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_k, bias=False)
        self.k_proj = nn.Linear(d_model, d_k, bias=False)
        self.v_proj = nn.Linear(d_model, d_k, bias=False)
        self.dropout = nn.Dropout(dropout)
        causal_mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        seq_len = x.size(1)
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        mask = self.causal_mask[:seq_len, :seq_len]
        out, attn = scaled_dot_product_attention(q, k, v, mask=mask, dropout=self.dropout)
        return out, attn


if __name__ == "__main__":
    x = torch.randn(2, 6, 32)
    attn_layer = SingleHeadSelfAttention(d_model=32, d_k=16, max_seq_len=64)
    out, attn = attn_layer(x)
    print(out.shape, attn.shape)  # (2,6,16) (2,6,6)
