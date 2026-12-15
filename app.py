"""Gradio web interface for MiniGPT: load a checkpoint, generate text interactively.

Usage:
    python app.py --checkpoint checkpoints/minigpt.pt
"""
import argparse
import gradio as gr
import torch

from generate import load_model_and_tokenizer, generate_text

_STATE = {"model": None, "tokenizer": None, "device": "cpu", "checkpoint": None}


def load_checkpoint(checkpoint_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model, tokenizer = load_model_and_tokenizer(checkpoint_path, device=device)
    except Exception as e:
        return f"Failed to load checkpoint: {e}"
    _STATE["model"] = model
    _STATE["tokenizer"] = tokenizer
    _STATE["device"] = device
    _STATE["checkpoint"] = checkpoint_path
    n_params = model.num_params()
    return (f"Loaded `{checkpoint_path}` on {device}. "
            f"Params: {n_params:,} | vocab: {tokenizer.vocab_size} | "
            f"block size: {model.max_seq_len}")


def run_generate(prompt, max_new_tokens, temperature, top_k, top_p):
    if _STATE["model"] is None:
        return "Load a checkpoint first (see above)."
    top_k = int(top_k) if top_k and top_k > 0 else None
    top_p = float(top_p) if top_p and top_p > 0 else None
    text = generate_text(
        _STATE["model"], _STATE["tokenizer"], prompt,
        max_new_tokens=int(max_new_tokens), temperature=float(temperature),
        top_k=top_k, top_p=top_p, device=_STATE["device"],
    )
    return text


def build_ui(default_checkpoint):
    with gr.Blocks(title="MiniGPT Demo") as demo:
        gr.Markdown("# MiniGPT — from-scratch mini language model demo")

        with gr.Row():
            ckpt_box = gr.Textbox(value=default_checkpoint, label="Checkpoint path", scale=3)
            load_btn = gr.Button("Load checkpoint", scale=1)
        status = gr.Markdown("No checkpoint loaded yet.")
        load_btn.click(load_checkpoint, inputs=ckpt_box, outputs=status)

        gr.Markdown("## Generate")
        with gr.Row():
            with gr.Column(scale=2):
                prompt = gr.Textbox(value="To be", label="Prompt", lines=3)
                output = gr.Textbox(label="Generated text", lines=10)
                gen_btn = gr.Button("Generate", variant="primary")
            with gr.Column(scale=1):
                max_new_tokens = gr.Slider(10, 500, value=200, step=10, label="Max new tokens")
                temperature = gr.Slider(0.1, 2.0, value=0.8, step=0.05, label="Temperature")
                top_k = gr.Slider(0, 100, value=40, step=1, label="Top-k (0 = off)")
                top_p = gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="Top-p (0 = off)")

        gen_btn.click(
            run_generate,
            inputs=[prompt, max_new_tokens, temperature, top_k, top_p],
            outputs=output,
        )

        # auto-load on startup
        demo.load(load_checkpoint, inputs=ckpt_box, outputs=status)

    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/minigpt.pt")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    demo = build_ui(args.checkpoint)
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
