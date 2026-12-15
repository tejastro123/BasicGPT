# Modern GPT-Style Decoder-Only Transformer

This is a **decoder-only language model** implemented directly with PyTorch modules rather than Hugging Face or `nn.Transformer`.

It is intentionally **GPT-style**, not a claim to reproduce a private OpenAI model. The exact internal designs and training systems of current proprietary OpenAI models are not public.

## Architecture

```text
Tokens
  |
  v
Token Embedding
  |
  v
+----------------------------------------------+
| GPT Block x N                                |
|                                              |
|  RMSNorm                                     |
|     |                                        |
|     v                                        |
|  Q/K/V projections                           |
|     |                                        |
|     +--> RoPE                                |
|     |                                        |
|     +--> Grouped-Query Self-Attention        |
|     |        |                               |
|     |        +--> KV Cache during inference  |
|     |                                        |
|     +--> Residual connection                 |
|                                              |
|  RMSNorm                                     |
|     |                                        |
|     v                                        |
|  SwiGLU MLP                                  |
|     |                                        |
|     +--> Residual connection                 |
+----------------------------------------------+
  |
  v
Final RMSNorm
  |
  v
LM Head (weight tied to embedding)
  |
  v
Next-token logits
```

## Main components

### 1. Decoder-only causal attention

For each token:

```text
Q = X W_Q
K = X W_K
V = X W_V

Attention = softmax(Q K^T / sqrt(d_head) + causal_mask) V
```

The causal mask prevents position `t` from reading positions `> t`.

### 2. GQA

The model supports:

```text
n_heads = 8
n_kv_heads = 2
```

Eight query heads share two key/value groups. This reduces KV-cache memory and inference bandwidth compared with full multi-head attention.

### 3. RoPE

Rotary Position Embeddings are applied directly to query/key vectors, allowing position information to participate in the attention operation without a learned position embedding table.

### 4. RMSNorm

The model uses pre-normalization:

```text
x = x + Attention(RMSNorm(x))
x = x + MLP(RMSNorm(x))
```

### 5. SwiGLU

The feed-forward block is:

```text
SwiGLU(x) = Down( SiLU(Gate(x)) * Up(x) )
```

### 6. Weight tying

The token embedding matrix is shared with the final language-model head:

```text
LM_Head.weight = Token_Embedding.weight
```

### 7. KV cache

During generation, the model does not recompute every earlier token's K/V states. It stores them and processes the newly generated token against the cached context.

### 8. Modern optimization stack

Included:

- AdamW
- beta1=0.9, beta2=0.95
- weight decay
- warmup
- cosine decay
- gradient clipping
- gradient accumulation
- optional AMP
- checkpointing
- validation loss
- perplexity

## Run the demo

```bash
pip install torch numpy
python gpt_style_transformer.py --mode demo
```

For the CPU environment used to validate this file, a small 2.89M-parameter configuration successfully completed forward propagation, backward propagation, checkpointing, and KV-cache generation.

The tiny demo is **not expected to produce useful prose** after only a handful of CPU steps; it exists to validate the pipeline.

## Train on your own text

```bash
python gpt_style_transformer.py \
  --mode train \
  --data corpus.txt \
  --device cuda \
  --seq-len 1024 \
  --d-model 768 \
  --layers 12 \
  --heads 12 \
  --kv-heads 4 \
  --batch-size 4 \
  --grad-accum 8 \
  --steps 20000 \
  --lr 3e-4 \
  --min-lr 3e-5 \
  --warmup 1000 \
  --amp
```

## Generate from a checkpoint

```bash
python gpt_style_transformer.py \
  --mode generate \
  --checkpoint checkpoints/best.pt \
  --device cuda \
  --prompt "Quantum mechanics is " \
  --max-new-tokens 300 \
  --temperature 0.8 \
  --top-k 50 \
  --top-p 0.95
```

## Important limitation: tokenizer

The provided tokenizer is a UTF-8 byte tokenizer with a fixed 256-token vocabulary. This is excellent for demonstrating the model without external dependencies, but it is **not** the tokenizer you would normally use for a serious LLM training run.

For a stronger training pipeline, replace it with a BPE-style tokenizer such as a tiktoken/SentencePiece-equivalent implementation, then update `vocab_size`.

## What this does and does not represent

This code is a modern engineering model for learning GPT internals. It is not an exact implementation of GPT-4, GPT-5, Claude, or any other proprietary production model.

Production-scale systems additionally require very large curated datasets, sophisticated tokenization, distributed parallelism, data/model sharding, optimizer-state partitioning, robust checkpointing, evaluation suites, safety/alignment training, inference serving, monitoring, and large-scale GPU infrastructure.

## Suggested next build stages

```text
Stage 1  -> Understand this implementation
Stage 2  -> Implement a real BPE tokenizer
Stage 3  -> Train a small GPT on a real corpus
Stage 4  -> Add packed datasets + efficient dataloading
Stage 5  -> Add FlashAttention / SDPA benchmarking
Stage 6  -> Add distributed DDP/FSDP training
Stage 7  -> Add gradient checkpointing
Stage 8  -> Add model parallelism / tensor parallelism
Stage 9  -> Add inference server + streaming generation
Stage 10 -> Build evaluation + perplexity + benchmark suite
```
