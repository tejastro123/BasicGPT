"""Layer normalization implemented from scratch (equivalent to nn.LayerNorm)."""
import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_norm + self.beta


if __name__ == "__main__":
    x = torch.randn(2, 6, 32)
    ln = LayerNorm(32)
    out = ln(x)
    print(out.shape, out.mean(-1)[0, 0].item(), out.var(-1, unbiased=False)[0, 0].item())
