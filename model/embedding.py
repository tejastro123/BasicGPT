"""Token embedding layer: maps token ids -> dense vectors."""
import math
import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)

    def forward(self, ids):
        # scale by sqrt(d_model), standard trick from "Attention Is All You Need"
        return self.embed(ids) * math.sqrt(self.d_model)


if __name__ == "__main__":
    emb = TokenEmbedding(vocab_size=100, d_model=32)
    x = torch.randint(0, 100, (2, 5))
    out = emb(x)
    print(out.shape)  # (2, 5, 32)
