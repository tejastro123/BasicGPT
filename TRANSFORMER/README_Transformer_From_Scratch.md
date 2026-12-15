
# Transformer From Scratch

This project implements an educational Transformer using only **Python + NumPy**.

## What is actually written from scratch?

The project does not import PyTorch, TensorFlow, JAX, Hugging Face, or any autodiff engine.

It includes:

- a reverse-mode automatic differentiation engine
- tensors and backward propagation
- trainable parameters
- linear layers
- ReLU
- softmax and log-softmax
- cross-entropy
- LayerNorm
- Adam
- token embeddings
- sinusoidal positional encoding
- multi-head attention
- causal masking
- encoder self-attention
- decoder masked self-attention
- decoder cross-attention
- feed-forward networks
- residual connections
- encoder stack
- decoder stack
- final vocabulary projection
- autoregressive greedy generation
- end-to-end toy training

## Architecture

```text
SOURCE TOKENS
     |
     v
Token Embedding + Positional Encoding
     |
     v
+-------------------------+
| Encoder Block           |
|                         |
| Self-Attention          |
| Add + LayerNorm         |
| Feed-Forward Network    |
| Add + LayerNorm         |
+-------------------------+
     |
    x N
     |
     v
ENCODER MEMORY
     |
     +------------------------+
                              |
TARGET TOKENS                 |
     |                        |
     v                        |
Token Embedding               |
+ Positional Encoding        |
     |                        |
     v                        |
+-------------------------+   |
| Decoder Block           |   |
|                         |   |
| Masked Self-Attention   |   |
| Add + LayerNorm         |   |
| Cross-Attention <-------+---+
| Add + LayerNorm
| Feed-Forward Network
| Add + LayerNorm
+-------------------------+
     |
    x N
     |
     v
Linear Vocabulary Head
     |
     v
Logits
     |
     v
Softmax / Token Selection
```

## Run

```bash
pip install numpy
python transformer_from_scratch.py
```

The program trains on a tiny reverse-sequence task.

Example:

```text
input  : a b c
target : c b a
```

The purpose is not performance. The purpose is to make the complete computational path visible.

## Important educational path

Read the source in this order:

1. `Tensor`
2. autodiff operators
3. `softmax`
4. `cross_entropy`
5. `LayerNorm`
6. `MultiHeadAttention`
7. `EncoderBlock`
8. `DecoderBlock`
9. `Transformer`
10. `Adam`
11. toy dataset
12. training loop
13. greedy generation

## The central equation

The core attention calculation is:

```text
Q = X W_Q
K = X W_K
V = X W_V

Attention(Q,K,V)
    = softmax( Q K^T / sqrt(d_k) + mask ) V
```

For multi-head attention, this happens independently in several heads and their results are concatenated and projected back to `d_model`.

## Notes

This is intentionally a teaching implementation:

- NumPy arrays are used instead of GPU tensors.
- The autodiff engine is simple.
- It is not optimized for speed.
- It does not implement dropout, learning-rate warmup, mixed precision, distributed training, BPE/SentencePiece tokenization, KV caching, beam search, or large-scale data pipelines.
- The original Transformer uses an encoder-decoder architecture; modern GPT-style LLMs are generally decoder-only.

## Natural next upgrades

A useful progression is:

```text
1. Understand this implementation
2. Add dropout
3. Add train/eval modes
4. Add padding masks
5. Add a proper tokenizer
6. Convert to decoder-only GPT
7. Add causal LM training on text
8. Add KV cache for fast inference
9. Add checkpoint save/load
10. Move the same architecture to CUDA/PyTorch
11. Train on a real corpus
```
