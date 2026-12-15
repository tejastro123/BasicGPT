import torch
import torch.nn as nn
from typing import Optional


class StandardFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1, activation: str = "gelu"):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(self.activation(self.fc1(x))))


class SwiGLU_FFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff * 2)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(self.dropout(x1 * nn.functional.silu(x2)))


class GEGLU_FFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff * 2)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(self.dropout(x1 * nn.functional.gelu(x2)))


class ReLU2_FFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(F.relu(self.fc1(x)) ** 2))


def build_ffn(config) -> nn.Module:
    d_ff = getattr(config, "d_ff", 4 * config.d_model)
    activation = getattr(config, "ffn_activation", "gelu")
    dropout = getattr(config, "dropout", 0.1)

    if activation == "swiglu":
        return SwiGLU_FFN(config.d_model, d_ff, dropout)
    if activation == "geglu":
        return GEGLU_FFN(config.d_model, d_ff, dropout)
    if activation == "relu2":
        return ReLU2_FFN(config.d_model, d_ff, dropout)
    return StandardFFN(config.d_model, d_ff, dropout, activation)