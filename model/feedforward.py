"""Position-wise feed-forward network: Linear -> GELU -> Linear."""
import torch.nn as nn


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=None, dropout=0.0):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


if __name__ == "__main__":
    import torch
    x = torch.randn(2, 6, 32)
    ff = FeedForward(d_model=32)
    print(ff(x).shape)
