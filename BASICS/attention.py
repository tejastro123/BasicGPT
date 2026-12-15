import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


def manual_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    d_k = q.shape[-1]
    attn_weights = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        attn_weights = attn_weights.masked_fill(mask == 0, float("-inf"))
    attn_weights = F.softmax(attn_weights, dim=-1)
    if dropout > 0.0:
        attn_weights = F.dropout(attn_weights, p=dropout)
    output = torch.matmul(attn_weights, v)
    return output, attn_weights


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: float = 0.0,
    is_causal: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if mask is not None:
        if is_causal:
            causal_mask = torch.tril(torch.ones(mask.shape[-2], mask.shape[-1], device=mask.device, dtype=torch.bool))
            mask = mask & causal_mask
        attn_mask = mask.float()
        if attn_mask.dtype == torch.bool:
            attn_mask = attn_mask.float().masked_fill(attn_mask == 0, float("-inf")).masked_fill(attn_mask == 1, 0.0)
        else:
            attn_mask = -attn_mask * 1e9
    else:
        attn_mask = None

    output = F.scaled_dot_product_attention(
        q, k, v,
        attn_mask=attn_mask,
        dropout_p=dropout if torch.inference_mode() or not q.requires_grad else dropout,
        is_causal=is_causal and mask is None,
    )
    return output, None


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: float = 0.0,
    is_causal: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    try:
        from torch.nn.functional import scaled_dot_product_attention as _sdpa
        return _sdpa(q, k, v, attn_mask=mask, dropout_p=dropout, is_causal=is_causal), None
    except ImportError:
        return manual_attention(q, k, v, mask, dropout)


def get_attention_function(impl: str):
    if impl == "manual":
        return manual_attention
    if impl == "sdpa":
        return scaled_dot_product_attention
    if impl == "flash":
        return flash_attention
    raise ValueError(f"Unknown attention implementation: {impl}")


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, bias: bool = True, causal: bool = True):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.causal = causal

        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        attn_weights_out: bool = False,
    ) -> torch.Tensor:
        B, T, C = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        if rope_cos is not None and rope_sin is not None:
            q = apply_rope(q, rope_cos, rope_sin)
            k = apply_rope(k, rope_cos, rope_sin)

        if mask is not None and mask.dim() == 2:
            mask = mask.unsqueeze(0).unsqueeze(0)
        elif mask is not None and mask.dim() == 3:
            mask = mask.unsqueeze(1)

        if self.causal and mask is None:
            causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            mask = ~causal_mask.unsqueeze(0).unsqueeze(0)

        if self.causal and mask is None:
            attn_output, attn_weights = manual_attention(q, k, v, mask=None, dropout=0.0 if not self.training else self.dropout.p)
            causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            attn_output.masked_fill_(causal_mask.unsqueeze(0).unsqueeze(0), 0.0)
        else:
            attn_output, attn_weights = manual_attention(q, k, v, mask=mask, dropout=self.dropout.p if self.training else 0.0)

        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)
        output = self.out_proj(attn_output)

        if attn_weights_out:
            return output, attn_weights
        return output


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.attn_fn = get_attention_function(config.attn_impl)
        self.mha = MultiHeadAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            dropout=config.attn_dropout,
            bias=config.bias,
            causal=config.use_causal_mask,
        )

    def forward(self, x: torch.Tensor, rope_cos=None, rope_sin=None, attn_weights_out=False):
        return self.mha(x, rope_cos=rope_cos, rope_sin=rope_sin, attn_weights_out=attn_weights_out)