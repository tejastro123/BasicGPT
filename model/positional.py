"""Positional embeddings. Two flavors:
- LearnedPositionalEmbedding: trainable, GPT-style (nn.Embedding over positions).
- SinusoidalPositionalEmbedding: fixed, original Transformer-style.
"""
import math
import torch
import torch.nn as nn


class LearnedPositionalEmbedding(nn.Module):
    def __init__(self, max_seq_len, d_model):
        super().__init__()
        self.pos_embed = nn.Embedding(max_seq_len, d_model)

    def forward(self, seq_len, device):
        positions = torch.arange(seq_len, device=device)
        return self.pos_embed(positions)  # (seq_len, d_model)


class SinusoidalPositionalEmbedding(nn.Module):
    def __init__(self, max_seq_len, d_model):
        super().__init__()
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, seq_len, device):
        return self.pe[:seq_len].to(device)


if __name__ == "__main__":
    learned = LearnedPositionalEmbedding(max_seq_len=64, d_model=32)
    sinus = SinusoidalPositionalEmbedding(max_seq_len=64, d_model=32)
    print(learned(10, "cpu").shape, sinus(10, "cpu").shape)
