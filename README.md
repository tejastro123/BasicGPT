# MiniGPT From Scratch

Small autoregressive transformer (GPT-style), built module-by-module with no
pre-built model libraries — only PyTorch tensors/autograd. Trains on a small
text corpus and generates text via sampling.

## Layout

```
minigpt/
  tokenizer/
    char_tokenizer.py     # 1 char = 1 token
    word_tokenizer.py     # whitespace/punct word tokenizer + specials
    bpe_tokenizer.py      # BPE trained from scratch (merge-rule based)
  data/
    dataset.py            # load/clean text, encode, chunk into (x,y) blocks
    sample_corpus.txt      # tiny demo corpus (Shakespeare snippets)
  model/
    embedding.py           # token embedding (scaled)
    positional.py          # learned + sinusoidal positional embeddings
    attention.py           # scaled dot-product attention + single-head module
    mha.py                 # vectorized causal multi-head attention
    feedforward.py         # position-wise FFN (Linear-GELU-Linear)
    layernorm.py            # LayerNorm implemented from scratch
    transformer_block.py   # pre-norm block: x+Attn(LN(x)), x+FFN(LN(x))
    gpt.py                  # full model: embed -> N blocks -> LN -> LM head
  config.py                 # GPTConfig / TrainConfig dataclasses
  train.py                  # pretraining loop (AdamW, warmup+cosine, loss plot)
  generate.py                # load checkpoint, sample text (temp/top-k/top-p)
  finetune.py                 # continue training on a task-specific text file
  app.py                       # Gradio web UI: load checkpoint, generate live
  requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt

# 1. Pretrain on the bundled sample corpus (char-level, CPU-friendly)
py train.py --corpus data/sample_corpus.txt --tokenizer char --max_iters 3000 --batch_size 32 --block_size 128 --device cpu

# 2. Generate
py generate.py --checkpoint checkpoints/minigpt.pt --prompt "To be" --max_new_tokens 200 --temperature 0.8 --top_k 40

# 3. Fine-tune on a new text file (reuses pretrained tokenizer/vocab)
py finetune.py --checkpoint checkpoints/minigpt.pt --data data/my_task_corpus.txt --iters 500 --lr 1e-4

# 4. Launch web demo
py app.py --checkpoint checkpoints/minigpt.pt
```

## Swapping tokenizers

`--tokenizer char|word|bpe` in `train.py`. BPE trains merges directly on your
corpus (no external tokenizer library — see `tokenizer/bpe_tokenizer.py`).
Word-level uses `<pad>/<unk>/<bos>/<eos>` specials. Char-level has no unknowns
(vocab = every character seen at train time).

## Using a bigger dataset

`data/dataset.py` only needs raw text. To pull one via Hugging Face
`datasets` (data loading only — not used for model/tokenizer code):

```python
from datasets import load_dataset
ds = load_dataset("tiny_shakespeare")  # or any text dataset
text = "\n".join(ds["train"]["text"])
```

Then point `train.py --corpus` at a `.txt` file you've saved from `text`, or
adapt `load_text()` in `data/dataset.py` to accept a string directly.

## Notes on scale

Default config (`config.py`): `d_model=128, n_heads=4, n_layers=4,
block_size=128` → ~0.8M–2M params depending on vocab size. This is deliberately
small — meant to train in minutes on CPU/single GPU and demonstrate every
architectural piece, not to produce fluent long-form text. Scale `d_model`,
`n_layers`, `max_iters`, and corpus size up for better generations.

## Architecture reference

Pre-norm GPT block (used throughout):

```
x = x + MultiHeadAttention(LayerNorm(x))   # causal self-attention + residual
x = x + FeedForward(LayerNorm(x))          # position-wise FFN + residual
```

Weight tying: `lm_head.weight` shares storage with the token embedding matrix
(standard GPT-2 trick, halves embedding-related params).
