"""Multi-head causal self-attention (vectorized, used in the real GPT model)."""
import torch
import torch.nn as nn

from .attention import scaled_dot_product_attention


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, max_seq_len, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        causal_mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(self, x):
        batch, seq_len, d_model = x.shape
        qkv = self.qkv_proj(x)  # (batch, seq_len, 3*d_model)
        q, k, v = qkv.chunk(3, dim=-1)

        def split_heads(t):
            return t.view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)
            # -> (batch, n_heads, seq_len, d_head)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        mask = self.causal_mask[:seq_len, :seq_len]  # (seq_len, seq_len)
        out, attn = scaled_dot_product_attention(q, k, v, mask=mask, dropout=self.attn_dropout)
        # out: (batch, n_heads, seq_len, d_head)

        out = out.transpose(1, 2).contiguous().view(batch, seq_len, d_model)
        out = self.resid_dropout(self.out_proj(out))
        return out, attn


if __name__ == "__main__":
    x = torch.randn(2, 6, 32)
    mha = MultiHeadAttention(d_model=32, n_heads=4, max_seq_len=64)
    out, attn = mha(x)
    print(out.shape, attn.shape)  # (2,6,32) (2,4,6,6)
