# Modern GPT-Style Decoder-Only Transformer

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ============================================================
# 1. Reproducibility and utilities
# ============================================================


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_from_arg(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_params(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.2f}M"
    if n >= 1_000:
        return f"{n / 1e3:.2f}K"
    return str(n)


# ============================================================
# 2. Byte-level tokenizer
# ============================================================


class ByteTokenizer:
    """Simple 256-token UTF-8 byte tokenizer.

    It is intentionally dependency-free and deterministic.
    Every UTF-8 byte maps to exactly one token id.
    """

    vocab_size = 256

    def encode(self, text: str) -> List[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: Sequence[int]) -> str:
        data = bytes(int(i) % 256 for i in ids)
        return data.decode("utf-8", errors="replace")


# ============================================================
# 3. Configuration
# ============================================================


@dataclass
class GPTConfig:
    vocab_size: int = 256
    max_seq_len: int = 256
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int = 2
    ffn_mult: float = 8 / 3
    multiple_of: int = 64
    dropout: float = 0.0
    rope_base: float = 10_000.0
    qk_norm: bool = False
    tie_embeddings: bool = True
    bias: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.n_kv_heads > self.n_heads:
            raise ValueError("n_kv_heads cannot exceed n_heads")
        self.head_dim = self.d_model // self.n_heads
        raw_hidden = int(self.ffn_mult * self.d_model)
        self.ffn_hidden = int(math.ceil(raw_hidden / self.multiple_of) * self.multiple_of)


# ============================================================
# 4. Normalization and activations
# ============================================================


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        # Accumulate norm in float32 for stability, then cast back.
        rms = x.float().pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(rms + self.eps).to(dtype=x.dtype)
        return x * self.weight


# ============================================================
# 5. Rotary Position Embeddings
# ============================================================


class RotaryEmbedding(nn.Module):
    """RoPE implementation for q/k tensors shaped [B,H,T,D]."""

    def __init__(self, dim: int, max_seq_len: int, base: float = 10_000.0):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("head dimension must be even for standard RoPE")
        self.dim = dim
        self.base = base
        self.max_seq_len = max_seq_len

        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        )
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        self.register_buffer("cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, None, :, :], persistent=False)

    def forward(self, q: Tensor, k: Tensor, start_pos: int = 0) -> Tuple[Tensor, Tensor]:
        seq_len = q.size(-2)
        if start_pos + seq_len > self.max_seq_len:
            raise ValueError("RoPE position exceeds max_seq_len")

        cos = self.cos[:, :, start_pos : start_pos + seq_len, :].to(q.dtype)
        sin = self.sin[:, :, start_pos : start_pos + seq_len, :].to(q.dtype)

        def rotate_half(x: Tensor) -> Tensor:
            x1 = x[..., ::2]
            x2 = x[..., 1::2]
            out = torch.stack((-x2, x1), dim=-1)
            return out.flatten(-2)

        q = q * torch.repeat_interleave(cos, repeats=2, dim=-1)
        q = q + rotate_half(q * 0 + q) * torch.repeat_interleave(sin, repeats=2, dim=-1)
        k = k * torch.repeat_interleave(cos, repeats=2, dim=-1)
        k = k + rotate_half(k * 0 + k) * torch.repeat_interleave(sin, repeats=2, dim=-1)
        return q, k


# ============================================================
# 6. Linear and SwiGLU
# ============================================================


class Linear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, bias: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_dim, in_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim)) if bias else None
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight, self.bias)


class SwiGLU(nn.Module):
    """SwiGLU: down(silu(gate(x)) * up(x))."""

    def __init__(self, d_model: int, hidden_dim: int, bias: bool = False):
        super().__init__()
        self.gate_proj = Linear(d_model, hidden_dim, bias=bias)
        self.up_proj = Linear(d_model, hidden_dim, bias=bias)
        self.down_proj = Linear(hidden_dim, d_model, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)


# ============================================================
# 7. Grouped-Query Self Attention
# ============================================================


class CausalSelfAttention(nn.Module):
    """Decoder-only self-attention with GQA and KV cache.

    q shape: [B, n_heads, Tq, head_dim]
    k/v:     [B, n_kv_heads, Tk, head_dim]

    K/V heads are repeated to match Q heads when n_kv_heads < n_heads.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.dropout = cfg.dropout
        self.qk_norm = cfg.qk_norm

        self.q_proj = Linear(cfg.d_model, cfg.n_heads * self.head_dim, cfg.bias)
        self.k_proj = Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, cfg.bias)
        self.v_proj = Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, cfg.bias)
        self.o_proj = Linear(cfg.d_model, cfg.d_model, cfg.bias)

        self.rope = RotaryEmbedding(
            self.head_dim,
            cfg.max_seq_len,
            base=cfg.rope_base,
        )

        if cfg.qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
        else:
            self.q_norm = None
            self.k_norm = None

    def _shape_q(self, x: Tensor) -> Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

    def _shape_kv(self, x: Tensor) -> Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

    def _repeat_kv(self, x: Tensor) -> Tensor:
        if self.n_kv_heads == self.n_heads:
            return x
        repeat = self.n_heads // self.n_kv_heads
        return x.repeat_interleave(repeat, dim=1)

    def forward(
        self,
        x: Tensor,
        past_kv: Optional[Tuple[Tensor, Tensor]] = None,
        use_cache: bool = False,
        start_pos: int = 0,
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]]]:
        b, t, _ = x.shape

        q = self._shape_q(self.q_proj(x))
        k = self._shape_kv(self.k_proj(x))
        v = self._shape_kv(self.v_proj(x))

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k = self.rope(q, k, start_pos=start_pos)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        present = (k, v) if use_cache else None

        k_for_attn = self._repeat_kv(k)
        v_for_attn = self._repeat_kv(v)

        # During autoregressive decoding with a single new token, all keys
        # are legal (they are the past plus the current token), so no mask is
        # required. For a full sequence pass we need a causal mask.
        q_len = q.size(2)
        kv_len = k_for_attn.size(2)

        if q_len == 1 and kv_len >= 1:
            is_causal = False
            attn_mask = None
        else:
            # True means the location participates in attention.
            # Offset allows a cache-aware multi-token call too.
            past_len = kv_len - q_len
            q_positions = torch.arange(q_len, device=x.device)[:, None] + past_len
            k_positions = torch.arange(kv_len, device=x.device)[None, :]
            allowed = k_positions <= q_positions
            attn_mask = torch.zeros(
                (q_len, kv_len), dtype=torch.bool, device=x.device
            )
            attn_mask[:] = allowed
            is_causal = False

        # PyTorch's SDPA dispatches to optimized kernels when available.
        # The manual fallback below is kept explicit for readability.
        if hasattr(F, "scaled_dot_product_attention"):
            out = F.scaled_dot_product_attention(
                q,
                k_for_attn,
                v_for_attn,
                attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=is_causal,
                scale=1.0 / math.sqrt(self.head_dim),
            )
        else:
            scores = torch.matmul(q, k_for_attn.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask, torch.finfo(scores.dtype).min)
            weights = F.softmax(scores, dim=-1)
            weights = F.dropout(weights, p=self.dropout, training=self.training)
            out = torch.matmul(weights, v_for_attn)

        out = out.transpose(1, 2).contiguous().view(b, t, self.d_model)
        out = self.o_proj(out)
        return out, present


# ============================================================
# 8. GPT Transformer block
# ============================================================


class GPTBlock(nn.Module):
    """Pre-norm decoder block:

        x = x + Attention(RMSNorm(x))
        x = x + SwiGLU(RMSNorm(x))
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model, cfg.ffn_hidden, cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: Tensor,
        past_kv: Optional[Tuple[Tensor, Tensor]] = None,
        use_cache: bool = False,
        start_pos: int = 0,
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]]]:
        attn_out, present = self.attn(
            self.ln1(x),
            past_kv=past_kv,
            use_cache=use_cache,
            start_pos=start_pos,
        )
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.mlp(self.ln2(x)))
        return x, present


# ============================================================
# 9. Full decoder-only GPT model
# ============================================================


class GPTModel(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg

        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([GPTBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = Linear(cfg.d_model, cfg.vocab_size, cfg.bias)

        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)

        # Weight tying must survive initialization. The embedding/lm head are
        # the same Parameter object, so initialize the shared parameter once.
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)

        # Scale residual output projections, a common stabilization strategy
        # for deep residual Transformers.
        residual_scale = 1.0 / math.sqrt(2 * cfg.n_layers)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=0.02 * residual_scale)
            nn.init.normal_(block.mlp.down_proj.weight, mean=0.0, std=0.02 * residual_scale)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: Tensor,
        targets: Optional[Tensor] = None,
        past_key_values: Optional[List[Optional[Tuple[Tensor, Tensor]]]] = None,
        use_cache: bool = False,
    ) -> Tuple[Tensor, Optional[List[Tuple[Tensor, Tensor]]]]:
        b, t = input_ids.shape
        if t > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence length {t} exceeds max_seq_len={self.cfg.max_seq_len}"
            )

        start_pos = 0
        if past_key_values is not None and len(past_key_values) > 0:
            first = past_key_values[0]
            if first is not None:
                start_pos = first[0].size(2)

        x = self.token_embedding(input_ids)
        presents: List[Tuple[Tensor, Tensor]] = []

        for i, block in enumerate(self.blocks):
            past = None if past_key_values is None else past_key_values[i]
            x, present = block(
                x,
                past_kv=past,
                use_cache=use_cache,
                start_pos=start_pos,
            )
            if use_cache and present is not None:
                presents.append(present)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        if targets is not None:
            # Standard next-token LM loss. Caller usually passes input_ids[:, :-1]
            # as input and input_ids[:, 1:] as targets.
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
        else:
            loss = None

        if use_cache:
            return logits, presents
        return logits, None

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = 50,
        top_p: Optional[float] = 0.95,
        eos_id: Optional[int] = None,
    ) -> Tensor:
        """Autoregressive generation with a KV cache."""
        self.eval()

        if input_ids.size(1) > self.cfg.max_seq_len:
            input_ids = input_ids[:, -self.cfg.max_seq_len :]

        # Prefill the cache with the prompt.
        logits, cache = self(input_ids, use_cache=True)

        for _ in range(max_new_tokens):
            next_logits = logits[:, -1, :]

            if temperature <= 0:
                raise ValueError("temperature must be > 0")

            next_logits = next_logits / temperature

            if top_k is not None and top_k > 0:
                k = min(top_k, next_logits.size(-1))
                values, _ = torch.topk(next_logits, k)
                threshold = values[:, [-1]]
                next_logits = torch.where(
                    next_logits < threshold,
                    torch.full_like(next_logits, torch.finfo(next_logits.dtype).min),
                    next_logits,
                )

            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(
                    next_logits,
                    descending=True,
                    dim=-1,
                )
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                remove = cumulative - sorted_probs > top_p
                sorted_logits = sorted_logits.masked_fill(
                    remove,
                    torch.finfo(sorted_logits.dtype).min,
                )
                filtered = torch.full_like(next_logits, torch.finfo(next_logits.dtype).min)
                filtered.scatter_(1, sorted_indices, sorted_logits)
                next_logits = filtered

            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            input_ids = torch.cat([input_ids, next_token], dim=1)

            if eos_id is not None and bool((next_token == eos_id).all()):
                break

            # Never let a cached position exceed the model context window.
            # Once the window is full, slide it and rebuild the cache.
            if input_ids.size(1) >= self.cfg.max_seq_len:
                input_ids = input_ids[:, -self.cfg.max_seq_len :]
                logits, cache = self(input_ids, use_cache=True)
            else:
                # Fast path: feed only the newly generated token through cache.
                logits, cache = self(
                    next_token,
                    past_key_values=cache,
                    use_cache=True,
                )

        return input_ids


# ============================================================
# 10. Optimizer and learning-rate schedule
# ============================================================


def configure_optimizer(model: nn.Module, learning_rate: float, weight_decay: float) -> torch.optim.Optimizer:
    # Standard AdamW decay policy: decay matrix-like weights, not biases/norms.
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2 and "norm" not in name.lower():
            decay.append(param)
        else:
            no_decay.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
    )


def cosine_lr(step: int, total_steps: int, base_lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (base_lr - min_lr)


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


# ============================================================
# 11. Corpus batching
# ============================================================


class TokenDataset:
    def __init__(self, token_ids: Sequence[int], block_size: int):
        if len(token_ids) <= block_size + 1:
            raise ValueError("dataset must contain more tokens than block_size + 1")
        self.tokens = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size

    def get_batch(self, batch_size: int, device: torch.device) -> Tuple[Tensor, Tensor]:
        starts = torch.randint(
            0,
            self.tokens.numel() - self.block_size - 1,
            (batch_size,),
        )
        x = torch.stack([self.tokens[s : s + self.block_size] for s in starts])
        y = torch.stack([self.tokens[s + 1 : s + self.block_size + 1] for s in starts])
        return x.to(device), y.to(device)


# ============================================================
# 12. Checkpointing
# ============================================================


def save_checkpoint(
    path: str,
    model: GPTModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    cfg: GPTConfig,
    loss: float,
) -> None:
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "loss": loss,
        "config": asdict(cfg),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: str, device: torch.device) -> Tuple[GPTModel, Optional[Dict], int]:
    payload = torch.load(path, map_location=device)
    raw_cfg = dict(payload["config"])
    raw_cfg.pop("head_dim", None)
    raw_cfg.pop("ffn_hidden", None)
    cfg = GPTConfig(**raw_cfg)
    model = GPTModel(cfg).to(device)
    model.load_state_dict(payload["model"])
    return model, payload, int(payload.get("step", 0))


# ============================================================
# 13. Evaluation
# ============================================================


@torch.no_grad()
def estimate_loss(
    model: GPTModel,
    dataset: TokenDataset,
    device: torch.device,
    batch_size: int,
    eval_batches: int,
) -> float:
    was_training = model.training
    model.eval()
    losses = []

    for _ in range(eval_batches):
        x, y = dataset.get_batch(batch_size, device)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        losses.append(float(loss.item()))

    if was_training:
        model.train()

    return sum(losses) / max(1, len(losses))


# ============================================================
# 14. AMP context
# ============================================================


def autocast_context(device: torch.device, enabled: bool):
    if not enabled:
        return contextlib.nullcontext()
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    if device.type == "cpu":
        return torch.autocast(device_type="cpu", dtype=torch.bfloat16)
    return contextlib.nullcontext()


# ============================================================
# 15. Demo corpus and training
# ============================================================


DEMO_TEXT = """
The universe is vast, and the laws of physics describe patterns in nature.
Quantum mechanics tells us that microscopic systems can behave in ways that
are very different from our everyday intuition. Information can be represented
by physical states, and computation is a physical process. A transformer is a
neural network architecture that learns statistical relationships between tokens.
Self attention allows each token to interact with other tokens in its context.
A decoder only transformer predicts the next token given all previous tokens.
Language models become useful when scale, data, optimization, architecture,
and inference are combined carefully. Learning the mathematics underneath the
system makes modern AI easier to reason about and engineer.
""" * 150


def build_demo_datasets(cfg: GPTConfig, seed: int = 7) -> Tuple[TokenDataset, TokenDataset, ByteTokenizer]:
    tokenizer = ByteTokenizer()
    ids = tokenizer.encode(DEMO_TEXT)
    rng = np.random.default_rng(seed)
    ids = np.asarray(ids, dtype=np.int64)
    rng.shuffle(ids)
    split = int(0.9 * len(ids))
    train = ids[:split].tolist()
    val = ids[split:].tolist()
    return TokenDataset(train, cfg.max_seq_len), TokenDataset(val, cfg.max_seq_len), tokenizer


def train(
    model: GPTModel,
    train_data: TokenDataset,
    val_data: TokenDataset,
    device: torch.device,
    steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    min_lr: float,
    warmup_steps: int,
    weight_decay: float,
    grad_clip: float,
    eval_interval: int,
    save_interval: int,
    out_dir: str,
    amp: bool,
) -> None:
    model.train()
    optimizer = configure_optimizer(model, lr, weight_decay)

    scaler = torch.amp.GradScaler("cuda", enabled=(amp and device.type == "cuda"))

    best_val = float("inf")
    start = time.time()

    for step in range(1, steps + 1):
        current_lr = cosine_lr(step - 1, steps, lr, min_lr, warmup_steps)
        set_lr(optimizer, current_lr)

        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0

        for _ in range(grad_accum):
            x, y = train_data.get_batch(batch_size, device)
            with autocast_context(device, amp):
                logits, _ = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                loss = loss / grad_accum

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            total_loss += float(loss.item())

        if scaler.is_enabled():
            scaler.unscale_(optimizer)

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        if step == 1 or step % 50 == 0:
            elapsed = time.time() - start
            print(
                f"step={step:5d} "
                f"loss={total_loss:.4f} "
                f"lr={current_lr:.3e} "
                f"grad={float(grad_norm):.3f} "
                f"time={elapsed:.1f}s"
            )

        if step % eval_interval == 0 or step == steps:
            val_loss = estimate_loss(
                model,
                val_data,
                device,
                batch_size=batch_size,
                eval_batches=10,
            )
            ppl = math.exp(min(val_loss, 20.0))
            print(f"  validation loss={val_loss:.4f} perplexity={ppl:.2f}")

            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(
                    os.path.join(out_dir, "best.pt"),
                    model,
                    optimizer,
                    step,
                    model.cfg,
                    val_loss,
                )

        if step % save_interval == 0 or step == steps:
            save_checkpoint(
                os.path.join(out_dir, f"ckpt_step_{step:06d}.pt"),
                model,
                optimizer,
                step,
                model.cfg,
                total_loss,
            )


# ============================================================
# 16. CLI
# ============================================================


def build_config(args: argparse.Namespace) -> GPTConfig:
    return GPTConfig(
        vocab_size=256,
        max_seq_len=args.seq_len,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        n_kv_heads=args.kv_heads,
        ffn_mult=args.ffn_mult,
        multiple_of=args.multiple_of,
        dropout=args.dropout,
        rope_base=args.rope_base,
        qk_norm=args.qk_norm,
        tie_embeddings=True,
        bias=args.bias,
    )


def demo(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = device_from_arg(args.device)
    cfg = GPTConfig(
        vocab_size=256,
        max_seq_len=128,
        d_model=256,
        n_layers=4,
        n_heads=8,
        n_kv_heads=2,
        ffn_mult=8 / 3,
        multiple_of=64,
        dropout=0.0,
        qk_norm=False,
    )

    print("Device:", device)
    print("Configuration:", cfg)

    model = GPTModel(cfg).to(device)
    print("Trainable parameters:", format_params(count_parameters(model)))

    train_data, val_data, tokenizer = build_demo_datasets(cfg, seed=args.seed)

    train(
        model=model,
        train_data=train_data,
        val_data=val_data,
        device=device,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        out_dir=args.out_dir,
        amp=args.amp and device.type in {"cuda", "cpu"},
    )

    prompt = "A transformer is a neural network"
    prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    generated = model.generate(
        prompt_ids,
        max_new_tokens=100,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    print("\n=== Generated text ===")
    print(tokenizer.decode(generated[0].tolist()))


def train_file(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = device_from_arg(args.device)
    cfg = build_config(args)

    tokenizer = ByteTokenizer()
    text = Path(args.data).read_text(encoding="utf-8")
    ids = np.asarray(tokenizer.encode(text), dtype=np.int64)
    split = int((1.0 - args.val_fraction) * len(ids))

    train_data = TokenDataset(ids[:split].tolist(), cfg.max_seq_len)
    val_data = TokenDataset(ids[split:].tolist(), cfg.max_seq_len)

    model = GPTModel(cfg).to(device)
    print("Device:", device)
    print("Trainable parameters:", format_params(count_parameters(model)))
    print("Tokens:", len(ids))
    print("Config:", cfg)

    train(
        model=model,
        train_data=train_data,
        val_data=val_data,
        device=device,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        out_dir=args.out_dir,
        amp=args.amp,
    )


def generate_file(args: argparse.Namespace) -> None:
    device = device_from_arg(args.device)
    model, payload, step = load_checkpoint(args.checkpoint, device)
    tokenizer = ByteTokenizer()

    prompt_ids = torch.tensor(
        [tokenizer.encode(args.prompt)],
        dtype=torch.long,
        device=device,
    )

    output = model.generate(
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )

    print(f"checkpoint step: {step}")
    print(tokenizer.decode(output[0].tolist()))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Modern GPT-style Transformer from scratch")
    p.add_argument("--mode", choices=["demo", "train", "generate"], default="demo")
    p.add_argument("--data", type=str, default=None)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--prompt", type=str, default="A transformer is")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=7)

    # Model
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--ffn-mult", type=float, default=8 / 3)
    p.add_argument("--multiple-of", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--rope-base", type=float, default=10_000.0)
    p.add_argument("--qk-norm", action="store_true")
    p.add_argument("--bias", action="store_true")

    # Optimization
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--amp", action="store_true")

    # Logging/checkpoints
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--save-interval", type=int, default=250)
    p.add_argument("--out-dir", type=str, default="checkpoints")

    # Sampling
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.95)

    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode == "demo":
        demo(args)
    elif args.mode == "train":
        if not args.data:
            raise SystemExit("--data is required in train mode")
        train_file(args)
    elif args.mode == "generate":
        if not args.checkpoint:
            raise SystemExit("--checkpoint is required in generate mode")
        generate_file(args)


if __name__ == "__main__":
    main()
