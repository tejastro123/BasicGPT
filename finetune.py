"""Fine-tune a pretrained MiniGPT checkpoint on a new (smaller, task-specific) text file.

Reuses the checkpoint's tokenizer (vocab is fixed after pretraining, so fine-tune
data should reuse the same character/word/BPE set — out-of-vocab tokens map to
<unk> for word/BPE, or will KeyError for char tokenizer if new chars appear).

Usage:
    python finetune.py --checkpoint checkpoints/minigpt.pt --data data/task.txt \
        --iters 500 --lr 1e-4
"""
import argparse
import os
import torch

from config import TrainConfig
from data.dataset import load_text, build_dataset, get_batch
from generate import load_model_and_tokenizer
from train import estimate_loss, get_lr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/minigpt.pt")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out", type=str, default="checkpoints/minigpt_finetuned.pt")
    parser.add_argument("--freeze_layers", type=int, default=0,
                         help="freeze first N transformer blocks, fine-tune the rest")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu"
    model, tokenizer = load_model_and_tokenizer(args.checkpoint, device=device)

    if args.freeze_layers > 0:
        for i, block in enumerate(model.blocks):
            if i < args.freeze_layers:
                for p in block.parameters():
                    p.requires_grad = False
        print(f"froze first {args.freeze_layers} transformer blocks")

    text = load_text(args.data)
    train_ds, val_ds = build_dataset(text, tokenizer, model.max_seq_len)
    print(f"finetune tokens: train={len(train_ds.data)} val={len(val_ds.data)}")

    cfg = TrainConfig(
        batch_size=args.batch_size, max_iters=args.iters, learning_rate=args.lr,
        warmup_iters=min(50, args.iters // 10 + 1), eval_interval=max(1, args.iters // 10),
    )

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.learning_rate, weight_decay=cfg.weight_decay,
    )

    model.train()
    for it in range(cfg.max_iters):
        lr = get_lr(it, cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        x, y = get_batch(train_ds, cfg.batch_size, device=device)
        _, loss, _ = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        if it % cfg.eval_interval == 0 or it == cfg.max_iters - 1:
            losses = estimate_loss(model, train_ds, val_ds, cfg, device)
            print(f"iter {it:5d} | train {losses['train']:.4f} | val {losses['val']:.4f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    torch.save({
        "model_state": model.state_dict(),
        "gpt_config": ckpt["gpt_config"],
        "tokenizer_kind": ckpt["tokenizer_kind"],
        "tokenizer_path": ckpt["tokenizer_path"],
    }, args.out)
    print(f"saved fine-tuned checkpoint: {args.out}")


if __name__ == "__main__":
    main()
