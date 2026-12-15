"""Pretraining loop for MiniGPT on a small text corpus.

Usage:
    python train.py --corpus data/sample_corpus.txt --tokenizer char --max_iters 2000
"""
import argparse
import math
import os
import time

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import GPTConfig, TrainConfig
from model.gpt import MiniGPT
from data.dataset import load_text, build_dataset, get_batch
from tokenizer.char_tokenizer import CharTokenizer
from tokenizer.word_tokenizer import WordTokenizer
from tokenizer.bpe_tokenizer import BPETokenizer


def build_tokenizer(kind, text, bpe_merges=500):
    if kind == "char":
        return CharTokenizer.from_text(text)
    if kind == "word":
        return WordTokenizer.from_text(text)
    if kind == "bpe":
        tok = BPETokenizer()
        tok.train(text, num_merges=bpe_merges)
        return tok
    raise ValueError(f"unknown tokenizer kind: {kind}")


def get_lr(it, cfg: TrainConfig):
    if it < cfg.warmup_iters:
        return cfg.learning_rate * (it + 1) / cfg.warmup_iters
    decay_ratio = (it - cfg.warmup_iters) / max(1, cfg.max_iters - cfg.warmup_iters)
    decay_ratio = min(decay_ratio, 1.0)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return coeff * cfg.learning_rate


@torch.no_grad()
def estimate_loss(model, train_ds, val_ds, cfg: TrainConfig, device):
    model.eval()
    out = {}
    for name, ds in [("train", train_ds), ("val", val_ds)]:
        if len(ds) == 0:
            ds = train_ds
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            x, y = get_batch(ds, cfg.batch_size, device=device)
            _, loss, _ = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=str, default=None)
    parser.add_argument("--tokenizer", type=str, default=None, choices=["char", "word", "bpe"])
    parser.add_argument("--max_iters", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--block_size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    train_cfg = TrainConfig()
    if args.corpus:
        train_cfg.corpus_path = args.corpus
    if args.tokenizer:
        train_cfg.tokenizer = args.tokenizer
    if args.max_iters:
        train_cfg.max_iters = args.max_iters
    if args.batch_size:
        train_cfg.batch_size = args.batch_size
    if args.block_size:
        train_cfg.block_size = args.block_size
    if args.device:
        train_cfg.device = args.device

    torch.manual_seed(train_cfg.seed)
    device = train_cfg.device if torch.cuda.is_available() and train_cfg.device == "cuda" else "cpu"
    print(f"device: {device}")

    raw_text = load_text(train_cfg.corpus_path)
    tokenizer = build_tokenizer(train_cfg.tokenizer, raw_text)
    print(f"tokenizer: {train_cfg.tokenizer}, vocab_size: {tokenizer.vocab_size}")

    train_ds, val_ds = build_dataset(raw_text, tokenizer, train_cfg.block_size)
    print(f"train tokens: {len(train_ds.data)}, val tokens: {len(val_ds.data)}")

    gpt_cfg = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=train_cfg.block_size,
    )
    model = MiniGPT(
        vocab_size=gpt_cfg.vocab_size,
        d_model=gpt_cfg.d_model,
        n_heads=gpt_cfg.n_heads,
        n_layers=gpt_cfg.n_layers,
        max_seq_len=gpt_cfg.max_seq_len,
        d_ff=gpt_cfg.d_ff,
        dropout=gpt_cfg.dropout,
    ).to(device)
    print(f"model params: {model.num_params():,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay
    )

    os.makedirs(train_cfg.checkpoint_dir, exist_ok=True)
    tok_path = os.path.join(train_cfg.checkpoint_dir, f"tokenizer_{train_cfg.tokenizer}.json")
    tokenizer.save(tok_path)

    history = {"iter": [], "train_loss": [], "val_loss": []}
    t0 = time.time()

    for it in range(train_cfg.max_iters):
        lr = get_lr(it, train_cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        x, y = get_batch(train_ds, train_cfg.batch_size, device=device)
        _, loss, _ = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optimizer.step()

        if it % train_cfg.eval_interval == 0 or it == train_cfg.max_iters - 1:
            losses = estimate_loss(model, train_ds, val_ds, train_cfg, device)
            elapsed = time.time() - t0
            print(f"iter {it:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | {elapsed:.1f}s")
            history["iter"].append(it)
            history["train_loss"].append(losses["train"])
            history["val_loss"].append(losses["val"])

    ckpt_path = os.path.join(train_cfg.checkpoint_dir, train_cfg.checkpoint_name)
    torch.save({
        "model_state": model.state_dict(),
        "gpt_config": gpt_cfg.__dict__,
        "tokenizer_kind": train_cfg.tokenizer,
        "tokenizer_path": tok_path,
    }, ckpt_path)
    print(f"saved checkpoint: {ckpt_path}")

    plt.figure(figsize=(6, 4))
    plt.plot(history["iter"], history["train_loss"], label="train")
    plt.plot(history["iter"], history["val_loss"], label="val")
    plt.xlabel("iteration")
    plt.ylabel("loss")
    plt.title("MiniGPT pretraining loss")
    plt.legend()
    plt.tight_layout()
    plot_path = os.path.join(train_cfg.checkpoint_dir, "loss_curve.png")
    plt.savefig(plot_path)
    print(f"saved loss curve: {plot_path}")


if __name__ == "__main__":
    main()
