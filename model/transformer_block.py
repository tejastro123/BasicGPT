"""Single transformer block, GPT-style pre-norm:
x = x + Attn(LN(x))
x = x + FFN(LN(x))
"""
import torch.nn as nn

from .mha import MultiHeadAttention
from .feedforward import FeedForward
from .layernorm import LayerNorm


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, max_seq_len, d_ff=None, dropout=0.0):
        super().__init__()
        self.ln1 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, max_seq_len, dropout=dropout)
        self.ln2 = LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff=d_ff, dropout=dropout)

    def forward(self, x):
        attn_out, attn_weights = self.attn(self.ln1(x))
        x = x + attn_out                 # residual connection 1
        x = x + self.ffn(self.ln2(x))    # residual connection 2
        return x, attn_weights


if __name__ == "__main__":
    import torch
    x = torch.randn(2, 6, 32)
    block = TransformerBlock(d_model=32, n_heads=4, max_seq_len=64)
    out, attn = block(x)
    print(out.shape, attn.shape)
