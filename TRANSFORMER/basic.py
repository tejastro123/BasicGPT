# Transformer From Scratch

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ============================================================
# 1. Tiny automatic differentiation engine
# ============================================================

Array = np.ndarray


def _as_array(x) -> Array:
    if isinstance(x, np.ndarray):
        return x.astype(np.float64, copy=False)
    return np.array(x, dtype=np.float64)


def _unbroadcast(grad: Array, shape: Tuple[int, ...]) -> Array:
    """Undo NumPy broadcasting for a gradient."""
    g = grad
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and g.shape[axis] != 1:
            g = g.sum(axis=axis, keepdims=True)
    return g.reshape(shape)


class Tensor:
    """
    Minimal reverse-mode autodiff Tensor.

    Each Tensor stores:
        data  : NumPy array
        grad  : NumPy array of same shape
        _prev : parent Tensors
        _backward : local reverse-mode derivative
    """

    def __init__(
        self,
        data,
        requires_grad: bool = False,
        _children: Sequence["Tensor"] = (),
        _op: str = "",
    ):
        self.data = _as_array(data)
        self.requires_grad = requires_grad
        self.grad = np.zeros_like(self.data) if requires_grad else None
        self._prev = set(_children)
        self._backward: Callable[[], None] = lambda: None
        self._op = _op

    def __repr__(self) -> str:
        return (
            f"Tensor(shape={self.data.shape}, "
            f"requires_grad={self.requires_grad})"
        )

    def zero_grad(self) -> None:
        if self.requires_grad:
            self.grad.fill(0.0)

    def backward(self, grad: Optional[Array] = None) -> None:
        if not self.requires_grad:
            return

        if grad is None:
            if self.data.size != 1:
                raise ValueError(
                    "backward() requires an explicit gradient for non-scalars"
                )
            grad = np.ones_like(self.data)
        else:
            grad = _as_array(grad)

        self.grad += grad

        topo: List[Tensor] = []
        visited = set()

        def build(v: Tensor) -> None:
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)

        build(self)

        # The output's grad was already seeded above.
        for node in reversed(topo):
            node._backward()


def ensure_tensor(x) -> Tensor:
    return x if isinstance(x, Tensor) else Tensor(x, requires_grad=False)


def tensor(data, requires_grad=False) -> Tensor:
    return Tensor(data, requires_grad=requires_grad)


def parameter(data) -> Tensor:
    return Tensor(data, requires_grad=True)


# ------------------------ Operators ---------------------------

def add(a, b) -> Tensor:
    a = ensure_tensor(a)
    b = ensure_tensor(b)
    out = Tensor(
        a.data + b.data,
        requires_grad=a.requires_grad or b.requires_grad,
        _children=(a, b),
        _op="+",
    )

    def _backward():
        if a.requires_grad:
            a.grad += _unbroadcast(out.grad, a.data.shape)
        if b.requires_grad:
            b.grad += _unbroadcast(out.grad, b.data.shape)

    out._backward = _backward
    return out


def sub(a, b) -> Tensor:
    return add(a, neg(b))


def mul(a, b) -> Tensor:
    a = ensure_tensor(a)
    b = ensure_tensor(b)
    out = Tensor(
        a.data * b.data,
        requires_grad=a.requires_grad or b.requires_grad,
        _children=(a, b),
        _op="*",
    )

    def _backward():
        if a.requires_grad:
            a.grad += _unbroadcast(out.grad * b.data, a.data.shape)
        if b.requires_grad:
            b.grad += _unbroadcast(out.grad * a.data, b.data.shape)

    out._backward = _backward
    return out


def neg(a) -> Tensor:
    a = ensure_tensor(a)
    out = Tensor(
        -a.data,
        requires_grad=a.requires_grad,
        _children=(a,),
        _op="neg",
    )

    def _backward():
        if a.requires_grad:
            a.grad -= out.grad

    out._backward = _backward
    return out


def matmul(a, b) -> Tensor:
    a = ensure_tensor(a)
    b = ensure_tensor(b)
    out = Tensor(
        np.matmul(a.data, b.data),
        requires_grad=a.requires_grad or b.requires_grad,
        _children=(a, b),
        _op="@",
    )

    def _backward():
        if a.requires_grad:
            ga = np.matmul(out.grad, np.swapaxes(b.data, -1, -2))
            a.grad += _unbroadcast(ga, a.data.shape)

        if b.requires_grad:
            gb = np.matmul(np.swapaxes(a.data, -1, -2), out.grad)
            b.grad += _unbroadcast(gb, b.data.shape)

    out._backward = _backward
    return out


def div(a, b) -> Tensor:
    a = ensure_tensor(a)
    b = ensure_tensor(b)
    return mul(a, power(b, -1.0))


def power(a, p: float) -> Tensor:
    a = ensure_tensor(a)
    out_data = np.power(a.data, p)
    out = Tensor(
        out_data,
        requires_grad=a.requires_grad,
        _children=(a,),
        _op=f"pow({p})",
    )

    def _backward():
        if a.requires_grad:
            a.grad += _unbroadcast(
                out.grad * p * np.power(a.data, p - 1),
                a.data.shape,
            )

    out._backward = _backward
    return out


def exp(a) -> Tensor:
    a = ensure_tensor(a)
    out_data = np.exp(a.data)
    out = Tensor(
        out_data,
        requires_grad=a.requires_grad,
        _children=(a,),
        _op="exp",
    )

    def _backward():
        if a.requires_grad:
            a.grad += out.grad * out.data

    out._backward = _backward
    return out


def log(a, eps: float = 1e-12) -> Tensor:
    a = ensure_tensor(a)
    safe = np.maximum(a.data, eps)
    out = Tensor(
        np.log(safe),
        requires_grad=a.requires_grad,
        _children=(a,),
        _op="log",
    )

    def _backward():
        if a.requires_grad:
            a.grad += out.grad / safe

    out._backward = _backward
    return out


def sqrt(a) -> Tensor:
    return power(a, 0.5)


def sum_(a, axis=None, keepdims=False) -> Tensor:
    a = ensure_tensor(a)
    out = Tensor(
        np.sum(a.data, axis=axis, keepdims=keepdims),
        requires_grad=a.requires_grad,
        _children=(a,),
        _op="sum",
    )

    def _backward():
        if not a.requires_grad:
            return

        g = out.grad
        if axis is None:
            a.grad += np.ones_like(a.data) * g
        else:
            axes = axis if isinstance(axis, tuple) else (axis,)
            if not keepdims:
                for ax in sorted([x % a.data.ndim for x in axes]):
                    g = np.expand_dims(g, axis=ax)
            a.grad += np.broadcast_to(g, a.data.shape)

    out._backward = _backward
    return out


def mean_(a, axis=None, keepdims=False) -> Tensor:
    a = ensure_tensor(a)
    if axis is None:
        count = a.data.size
    else:
        axes = axis if isinstance(axis, tuple) else (axis,)
        count = math.prod(a.data.shape[ax] for ax in axes)
    return div(sum_(a, axis=axis, keepdims=keepdims), float(count))


def reshape(a, shape: Tuple[int, ...]) -> Tensor:
    a = ensure_tensor(a)
    out = Tensor(
        a.data.reshape(shape),
        requires_grad=a.requires_grad,
        _children=(a,),
        _op="reshape",
    )

    def _backward():
        if a.requires_grad:
            a.grad += out.grad.reshape(a.data.shape)

    out._backward = _backward
    return out


def transpose(a, axes: Tuple[int, ...]) -> Tensor:
    a = ensure_tensor(a)
    out = Tensor(
        np.transpose(a.data, axes),
        requires_grad=a.requires_grad,
        _children=(a,),
        _op="transpose",
    )

    inv = np.argsort(axes)

    def _backward():
        if a.requires_grad:
            a.grad += np.transpose(out.grad, inv)

    out._backward = _backward
    return out


def slice_(a: Tensor, index) -> Tensor:
    """
    Tensor slicing with reverse-mode gradient scatter-add.
    """
    a = ensure_tensor(a)
    out = Tensor(
        a.data[index],
        requires_grad=a.requires_grad,
        _children=(a,),
        _op="slice",
    )

    def _backward():
        if a.requires_grad:
            np.add.at(a.grad, index, out.grad)

    out._backward = _backward
    return out


def embedding_lookup(weight: Tensor, ids: Array) -> Tensor:
    """
    Gather rows from an embedding matrix.
    Gradient is accumulated back into the selected rows.
    """
    weight = ensure_tensor(weight)
    ids = np.asarray(ids, dtype=np.int64)
    out = Tensor(
        weight.data[ids],
        requires_grad=weight.requires_grad,
        _children=(weight,),
        _op="embedding",
    )

    def _backward():
        if weight.requires_grad:
            np.add.at(weight.grad, ids, out.grad)

    out._backward = _backward
    return out


def sum_to_scalar(a: Tensor) -> Tensor:
    return sum_(a)


# ============================================================
# 2. Neural-network helper functions
# ============================================================

def relu(x: Tensor) -> Tensor:
    out = Tensor(
        np.maximum(x.data, 0.0),
        requires_grad=x.requires_grad,
        _children=(x,),
        _op="relu",
    )

    def _backward():
        if x.requires_grad:
            x.grad += out.grad * (x.data > 0)

    out._backward = _backward
    return out


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    """
    Numerically stable softmax.

    max(x) is treated as a constant for backprop because its derivative
    is irrelevant almost everywhere and the standard stable softmax
    derivative is computed through the output itself.
    """
    shifted = x.data - np.max(x.data, axis=axis, keepdims=True)
    e = np.exp(shifted)
    y = e / np.sum(e, axis=axis, keepdims=True)

    out = Tensor(
        y,
        requires_grad=x.requires_grad,
        _children=(x,),
        _op="softmax",
    )

    def _backward():
        if x.requires_grad:
            # Jacobian-vector product:
            # dx = y * (dy - sum(dy*y))
            dot = np.sum(out.grad * out.data, axis=axis, keepdims=True)
            x.grad += out.data * (out.grad - dot)

    out._backward = _backward
    return out


def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    # Stable enough for our tiny educational model.
    m = np.max(x.data, axis=axis, keepdims=True)
    shifted = x.data - m
    logsum = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    out_data = shifted - logsum

    out = Tensor(
        out_data,
        requires_grad=x.requires_grad,
        _children=(x,),
        _op="log_softmax",
    )

    def _backward():
        if x.requires_grad:
            probs = np.exp(out.data)
            g = out.grad
            summed = np.sum(g, axis=axis, keepdims=True)
            x.grad += g - probs * summed

    out._backward = _backward
    return out


def cross_entropy(logits: Tensor, targets: Array) -> Tensor:
    """
    Mean token-level cross entropy.

    logits: (..., vocab)
    targets: (...)
    """
    targets = np.asarray(targets, dtype=np.int64)
    flat_logits = reshape(logits, (-1, logits.data.shape[-1]))
    flat_targets = targets.reshape(-1)

    lp = log_softmax(flat_logits, axis=-1)
    rows = np.arange(flat_targets.shape[0])
    chosen = slice_(lp, (rows, flat_targets))
    loss = neg(mean_(chosen))
    return loss


def layer_norm(x: Tensor, gamma: Tensor, beta: Tensor, eps: float = 1e-5) -> Tensor:
    mean = mean_(x, axis=-1, keepdims=True)
    centered = sub(x, mean)
    var = mean_(mul(centered, centered), axis=-1, keepdims=True)
    inv_std = power(add(var, eps), -0.5)
    normalized = mul(centered, inv_std)
    return add(mul(normalized, gamma), beta)


# ============================================================
# 3. Parameter / module system
# ============================================================

class Module:
    def parameters(self) -> List[Tensor]:
        params: List[Tensor] = []
        for value in self.__dict__.values():
            params.extend(_collect_parameters(value))
        return params


def _collect_parameters(value) -> List[Tensor]:
    if isinstance(value, Tensor):
        return [value] if value.requires_grad else []
    if isinstance(value, Module):
        return value.parameters()
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            out.extend(_collect_parameters(item))
        return out
    if isinstance(value, dict):
        out = []
        for item in value.values():
            out.extend(_collect_parameters(item))
        return out
    return []


def init_weight(shape: Tuple[int, ...], scale: Optional[float] = None) -> Tensor:
    if scale is None:
        scale = 1.0 / math.sqrt(shape[0])
    return parameter(np.random.randn(*shape) * scale)


class Linear(Module):
    def __init__(self, in_dim: int, out_dim: int):
        self.weight = init_weight((in_dim, out_dim))
        self.bias = parameter(np.zeros((out_dim,), dtype=np.float64))

    def __call__(self, x: Tensor) -> Tensor:
        return add(matmul(x, self.weight), self.bias)


class LayerNorm(Module):
    def __init__(self, dim: int):
        self.gamma = parameter(np.ones((dim,), dtype=np.float64))
        self.beta = parameter(np.zeros((dim,), dtype=np.float64))

    def __call__(self, x: Tensor) -> Tensor:
        return layer_norm(x, self.gamma, self.beta)


class FeedForward(Module):
    def __init__(self, d_model: int, d_ff: int):
        self.fc1 = Linear(d_model, d_ff)
        self.fc2 = Linear(d_ff, d_model)

    def __call__(self, x: Tensor) -> Tensor:
        return self.fc2(relu(self.fc1(x)))


# ============================================================
# 4. Positional encoding
# ============================================================

def sinusoidal_positions(max_len: int, d_model: int) -> Array:
    pe = np.zeros((max_len, d_model), dtype=np.float64)

    for pos in range(max_len):
        for i in range(0, d_model, 2):
            angle = pos / (10000.0 ** (i / d_model))
            pe[pos, i] = math.sin(angle)
            if i + 1 < d_model:
                pe[pos, i + 1] = math.cos(angle)

    return pe


# ============================================================
# 5. Multi-head attention
# ============================================================

class MultiHeadAttention(Module):
    """
    Multi-head attention:

        Q = X W_Q
        K = X W_K
        V = X W_V

        scores = Q K^T / sqrt(d_k)

        attention = softmax(scores + mask)

        output = attention V
    """

    def __init__(self, d_model: int, n_heads: int):
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.wq = Linear(d_model, d_model)
        self.wk = Linear(d_model, d_model)
        self.wv = Linear(d_model, d_model)
        self.wo = Linear(d_model, d_model)

    def _split_heads(self, x: Tensor) -> Tensor:
        # [B, T, D] -> [B, H, T, Dh]
        b, t, _ = x.data.shape
        x = reshape(x, (b, t, self.n_heads, self.head_dim))
        return transpose(x, (0, 2, 1, 3))

    def _merge_heads(self, x: Tensor) -> Tensor:
        # [B, H, T, Dh] -> [B, T, D]
        b, h, t, dh = x.data.shape
        x = transpose(x, (0, 2, 1, 3))
        return reshape(x, (b, t, h * dh))

    def __call__(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Optional[Array] = None,
    ) -> Tensor:
        q = self._split_heads(self.wq(query))
        k = self._split_heads(self.wk(key))
        v = self._split_heads(self.wv(value))

        kt = transpose(k, (0, 1, 3, 2))
        scores = div(
            matmul(q, kt),
            math.sqrt(self.head_dim),
        )

        if mask is not None:
            # mask should be broadcastable to [B, H, Tq, Tk].
            scores = add(scores, Tensor(mask))

        weights = softmax(scores, axis=-1)
        context = matmul(weights, v)
        merged = self._merge_heads(context)

        return self.wo(merged)


# ============================================================
# 6. Transformer blocks
# ============================================================

class EncoderBlock(Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ln1 = LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)
        self.ln2 = LayerNorm(d_model)

    def __call__(
        self,
        x: Tensor,
        src_mask: Optional[Array] = None,
    ) -> Tensor:
        x = self.ln1(add(x, self.attn(x, x, x, src_mask)))
        x = self.ln2(add(x, self.ffn(x)))
        return x


class DecoderBlock(Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.ln1 = LayerNorm(d_model)

        self.cross_attn = MultiHeadAttention(d_model, n_heads)
        self.ln2 = LayerNorm(d_model)

        self.ffn = FeedForward(d_model, d_ff)
        self.ln3 = LayerNorm(d_model)

    def __call__(
        self,
        x: Tensor,
        memory: Tensor,
        self_mask: Optional[Array] = None,
        memory_mask: Optional[Array] = None,
    ) -> Tensor:
        x = self.ln1(
            add(
                x,
                self.self_attn(x, x, x, self_mask),
            )
        )

        x = self.ln2(
            add(
                x,
                self.cross_attn(x, memory, memory, memory_mask),
            )
        )

        x = self.ln3(add(x, self.ffn(x)))
        return x


# ============================================================
# 7. Embeddings
# ============================================================

class TokenAndPositionEmbedding(Module):
    def __init__(self, vocab_size: int, d_model: int, max_len: int):
        self.token_embedding = parameter(
            np.random.randn(vocab_size, d_model) / math.sqrt(d_model)
        )
        self.position = sinusoidal_positions(max_len, d_model)
        self.d_model = d_model
        self.max_len = max_len

    def __call__(self, token_ids: Array) -> Tensor:
        token_ids = np.asarray(token_ids, dtype=np.int64)
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence]")

        seq_len = token_ids.shape[1]
        if seq_len > self.max_len:
            raise ValueError("sequence length exceeds max_len")

        tok = embedding_lookup(self.token_embedding, token_ids)
        pos = Tensor(self.position[:seq_len][None, :, :])
        return add(tok, pos)


# ============================================================
# 8. Full Transformer
# ============================================================

@dataclass
class TransformerConfig:
    src_vocab_size: int
    tgt_vocab_size: int
    max_src_len: int = 32
    max_tgt_len: int = 32
    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 128
    n_encoder_layers: int = 2
    n_decoder_layers: int = 2


class Transformer(Module):
    """
    Original encoder-decoder Transformer.

    Input:
        src_tokens [B, S]
        tgt_tokens [B, T]

    Output:
        logits [B, T, tgt_vocab_size]

    During training the target input should be shifted right:
        decoder_input = <BOS> + target[:-1]

    The loss compares model output to:
        target = target_sequence
    """

    def __init__(self, cfg: TransformerConfig):
        self.cfg = cfg

        self.src_embed = TokenAndPositionEmbedding(
            cfg.src_vocab_size,
            cfg.d_model,
            cfg.max_src_len,
        )

        self.tgt_embed = TokenAndPositionEmbedding(
            cfg.tgt_vocab_size,
            cfg.d_model,
            cfg.max_tgt_len,
        )

        self.encoder = [
            EncoderBlock(cfg.d_model, cfg.n_heads, cfg.d_ff)
            for _ in range(cfg.n_encoder_layers)
        ]

        self.decoder = [
            DecoderBlock(cfg.d_model, cfg.n_heads, cfg.d_ff)
            for _ in range(cfg.n_decoder_layers)
        ]

        self.output_projection = Linear(cfg.d_model, cfg.tgt_vocab_size)

    def encode(self, src_tokens: Array) -> Tensor:
        x = self.src_embed(src_tokens)

        for block in self.encoder:
            x = block(x)

        return x

    def decode(
        self,
        tgt_tokens: Array,
        memory: Tensor,
    ) -> Tensor:
        x = self.tgt_embed(tgt_tokens)

        t = tgt_tokens.shape[1]

        # Causal mask:
        # future positions receive a very negative score.
        causal = np.triu(
            np.ones((t, t), dtype=np.float64),
            k=1,
        )
        causal = np.where(causal == 1, -1e9, 0.0)
        causal = causal[None, None, :, :]

        for block in self.decoder:
            x = block(
                x,
                memory,
                self_mask=causal,
            )

        return self.output_projection(x)

    def __call__(
        self,
        src_tokens: Array,
        tgt_input_tokens: Array,
    ) -> Tensor:
        memory = self.encode(src_tokens)
        return self.decode(tgt_input_tokens, memory)

    def generate(
        self,
        src_tokens: Array,
        bos_id: int,
        eos_id: int,
        max_new_tokens: int,
    ) -> Array:
        """
        Greedy autoregressive decoding for a batch of one.
        """
        if src_tokens.shape[0] != 1:
            raise ValueError("generate() currently expects batch size 1")

        generated = np.array([[bos_id]], dtype=np.int64)

        for _ in range(max_new_tokens):
            logits = self(src_tokens, generated)
            next_id = int(np.argmax(logits.data[0, -1]))
            generated = np.concatenate(
                [generated, np.array([[next_id]], dtype=np.int64)],
                axis=1,
            )

            if next_id == eos_id:
                break

        return generated


# ============================================================
# 9. Adam optimizer
# ============================================================

class Adam:
    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        self.params = list(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()

    def step(self):
        self.t += 1

        for i, p in enumerate(self.params):
            if p.grad is None:
                continue

            self.m[i] = (
                self.beta1 * self.m[i]
                + (1.0 - self.beta1) * p.grad
            )

            self.v[i] = (
                self.beta2 * self.v[i]
                + (1.0 - self.beta2) * (p.grad ** 2)
            )

            m_hat = self.m[i] / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1.0 - self.beta2 ** self.t)

            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ============================================================
# 10. Tiny vocabulary and toy dataset
# ============================================================

class TinyVocab:
    PAD = 0
    BOS = 1
    EOS = 2

    def __init__(self, symbols: Sequence[str]):
        self.symbols = list(symbols)

        self.token_to_id = {
            "<PAD>": self.PAD,
            "<BOS>": self.BOS,
            "<EOS>": self.EOS,
        }

        offset = 3
        for i, symbol in enumerate(self.symbols):
            self.token_to_id[symbol] = offset + i

        self.id_to_token = {
            v: k for k, v in self.token_to_id.items()
        }

    def encode(self, tokens: Sequence[str]) -> List[int]:
        return [self.token_to_id[token] for token in tokens]

    def decode(self, ids: Sequence[int]) -> List[str]:
        return [self.id_to_token[int(i)] for i in ids]


def make_reverse_dataset(
    vocab: TinyVocab,
    n_examples: int = 128,
    max_len: int = 5,
    seed: int = 7,
):
    """
    Toy seq2seq task:
        source: random token sequence
        target: reversed source sequence

    Example:
        source = [a, c, b]
        target = [BOS, b, c, a, EOS]
    """
    rng = np.random.default_rng(seed)
    symbols = vocab.symbols
    datasets = []

    for _ in range(n_examples):
        n = int(rng.integers(2, max_len + 1))
        src = list(rng.choice(symbols, size=n, replace=True))

        tgt = list(reversed(src))

        src_ids = vocab.encode(src)
        tgt_ids = [vocab.BOS] + vocab.encode(tgt) + [vocab.EOS]
        datasets.append((src_ids, tgt_ids))

    return datasets


def pad_sequences(
    sequences: Sequence[Sequence[int]],
    pad_id: int,
    max_len: Optional[int] = None,
) -> Array:
    if max_len is None:
        max_len = max(len(x) for x in sequences)

    out = np.full(
        (len(sequences), max_len),
        pad_id,
        dtype=np.int64,
    )

    for i, seq in enumerate(sequences):
        n = min(len(seq), max_len)
        out[i, :n] = np.asarray(seq[:n], dtype=np.int64)

    return out


# ============================================================
# 11. Training loop
# ============================================================

def train_toy_transformer(
    steps: int = 500,
    batch_size: int = 16,
    seed: int = 7,
):
    np.random.seed(seed)

    vocab = TinyVocab(["a", "b", "c", "d", "e"])

    dataset = make_reverse_dataset(
        vocab,
        n_examples=256,
        max_len=5,
        seed=seed,
    )

    cfg = TransformerConfig(
        src_vocab_size=len(vocab.token_to_id),
        tgt_vocab_size=len(vocab.token_to_id),
        max_src_len=8,
        max_tgt_len=8,
        d_model=32,
        n_heads=4,
        d_ff=64,
        n_encoder_layers=2,
        n_decoder_layers=2,
    )

    model = Transformer(cfg)
    optimizer = Adam(model.parameters(), lr=2e-3)

    rng = np.random.default_rng(seed + 1)

    for step in range(1, steps + 1):
        batch = [
            dataset[int(i)]
            for i in rng.integers(
                0,
                len(dataset),
                size=batch_size,
            )
        ]

        src_list = [x[0] for x in batch]
        tgt_full_list = [x[1] for x in batch]

        src = pad_sequences(
            src_list,
            vocab.PAD,
            max_len=cfg.max_src_len,
        )

        tgt_full = pad_sequences(
            tgt_full_list,
            vocab.PAD,
            max_len=cfg.max_tgt_len,
        )

        # Teacher forcing:
        # input:  <BOS> a b c
        # target: a b c <EOS>
        tgt_in = tgt_full[:, :-1]
        tgt_out = tgt_full[:, 1:]

        optimizer.zero_grad()

        logits = model(src, tgt_in)
        loss = cross_entropy(logits, tgt_out)

        loss.backward()

        # Simple global gradient clipping.
        params = model.parameters()
        total_norm = math.sqrt(
            sum(float(np.sum(p.grad ** 2)) for p in params)
        )

        clip_norm = 1.0
        if total_norm > clip_norm:
            scale = clip_norm / (total_norm + 1e-12)
            for p in params:
                p.grad *= scale

        optimizer.step()

        if step == 1 or step % 50 == 0:
            print(
                f"step={step:4d} "
                f"loss={loss.data.item():.4f} "
                f"grad_norm={total_norm:.4f}"
            )

    return model, vocab


# ============================================================
# 12. Demonstration
# ============================================================

def demo_generation(model: Transformer, vocab: TinyVocab):
    examples = [
        ["a", "b", "c"],
        ["a", "d", "b", "e"],
        ["c", "c", "a", "d"],
    ]

    print("\n=== Greedy decoding ===")

    for src_tokens in examples:
        src = np.array(
            [vocab.encode(src_tokens)],
            dtype=np.int64,
        )

        generated = model.generate(
            src,
            bos_id=vocab.BOS,
            eos_id=vocab.EOS,
            max_new_tokens=8,
        )

        decoded = vocab.decode(generated[0])

        print(f"source : {src_tokens}")
        print(f"output : {decoded}")


def inspect_attention_formula():
    print("\n=== Attention formula ===")
    print("Q = XW_Q")
    print("K = XW_K")
    print("V = XW_V")
    print("scores = QK^T / sqrt(d_k)")
    print("weights = softmax(scores + mask)")
    print("context = weights V")
    print("output = context W_O")


def main():
    print("Transformer from scratch using NumPy + custom autodiff.")
    inspect_attention_formula()

    model, vocab = train_toy_transformer(
        steps=500,
        batch_size=16,
    )

    demo_generation(model, vocab)

    print("\nTraining finished.")
    print(f"Number of trainable tensors: {len(model.parameters())}")
    print(
        "This implementation contains the original encoder-decoder "
        "Transformer rather than a library wrapper."
    )


if __name__ == "__main__":
    main()
