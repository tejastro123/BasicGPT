"""Load a trained checkpoint and generate text.

Usage:
    python generate.py --prompt "To be" --max_new_tokens 200 --temperature 0.8 --top_k 40
"""
import argparse
import torch

from model.gpt import MiniGPT
from tokenizer.char_tokenizer import CharTokenizer
from tokenizer.word_tokenizer import WordTokenizer
from tokenizer.bpe_tokenizer import BPETokenizer

TOKENIZER_CLASSES = {"char": CharTokenizer, "word": WordTokenizer, "bpe": BPETokenizer}


def load_model_and_tokenizer(checkpoint_path, device="cpu"):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    gpt_cfg = ckpt["gpt_config"]
    model = MiniGPT(**gpt_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    tok_cls = TOKENIZER_CLASSES[ckpt["tokenizer_kind"]]
    tokenizer = tok_cls.load(ckpt["tokenizer_path"])
    return model, tokenizer


def generate_text(model, tokenizer, prompt, max_new_tokens=200, temperature=0.8,
                   top_k=None, top_p=None, device="cpu"):
    ids = tokenizer.encode(prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature,
                          top_k=top_k, top_p=top_p)
    return tokenizer.decode(out[0].tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/minigpt.pt")
    parser.add_argument("--prompt", type=str, default="To be")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu"
    model, tokenizer = load_model_and_tokenizer(args.checkpoint, device=device)
    text = generate_text(
        model, tokenizer, args.prompt,
        max_new_tokens=args.max_new_tokens, temperature=args.temperature,
        top_k=args.top_k, top_p=args.top_p, device=device,
    )
    print(text)


if __name__ == "__main__":
    main()
