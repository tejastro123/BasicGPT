from typing import Optional, List

from generation import sample_decode, GenerationConfig


def build_gradio_ui(
    model,
    tokenizer,
    config,
    title: str = "BasicGPT v2",
    description: str = "Interactive GPT inference",
    examples: Optional[List[str]] = None,
):
    try:
        import gradio as gr
    except ImportError:
        raise ImportError("Gradio is required for the UI. Install with: pip install gradio")

    gen_config = GenerationConfig(
        max_new_tokens=config.generate_max_new_tokens,
        temperature=config.generate_temperature,
        top_k=config.generate_top_k,
        top_p=config.generate_top_p,
        repetition_penalty=config.generate_repetition_penalty,
        frequency_penalty=config.generate_frequency_penalty,
        presence_penalty=config.generate_presence_penalty,
        no_repeat_ngram_size=config.generate_no_repeat_ngram_size,
        stop_sequences=config.generate_stop_sequences or [],
    )

    def generate(prompt, temperature, top_k, top_p, max_new_tokens, seed):
        import torch
        from .utils import set_seed
        set_seed(seed)
        model.eval()
        input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
        input_ids = input_ids.to(next(model.parameters()).device)
        cfg = GenerationConfig(
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_k=int(top_k),
            top_p=float(top_p),
            repetition_penalty=float(gen_config.repetition_penalty),
            frequency_penalty=float(gen_config.frequency_penalty),
            presence_penalty=float(gen_config.presence_penalty),
            no_repeat_ngram_size=int(gen_config.no_repeat_ngram_size),
            stop_sequences=gen_config.stop_sequences,
        )
        output_ids = sample_decode(model, input_ids, cfg)
        output = tokenizer.decode(output_ids[0].tolist())
        return output

    with gr.Blocks(title=title) as demo:
        gr.Markdown(f"# {title}")
        gr.Markdown(description)

        with gr.Row():
            with gr.Column(scale=2):
                prompt_input = gr.Textbox(
                    label="Prompt",
                    lines=3,
                    placeholder="Enter your prompt here...",
                )
                with gr.Row():
                    temperature = gr.Slider(0.0, 2.0, value=1.0, step=0.1, label="Temperature")
                    top_k = gr.Slider(0, 100, value=0, step=1, label="Top-K (0=disabled)")
                    top_p = gr.Slider(0.0, 1.0, value=0.9, step=0.05, label="Top-P")
                    max_new_tokens = gr.Slider(1, 512, value=128, step=1, label="Max New Tokens")
                    seed = gr.Slider(0, 4294967295, value=42, step=1, label="Seed")
                generate_btn = gr.Button("Generate", variant="primary")
                output_text = gr.Textbox(label="Output", lines=10)

            with gr.Column(scale=1):
                gr.Markdown("### Configuration")
                gr.Markdown(f"**Model Config**")
                gr.Markdown(f"- Layers: {config.n_layers}")
                gr.Markdown(f"- Heads: {config.n_heads}")
                gr.Markdown(f"- d_model: {config.d_model}")
                gr.Markdown(f"- Vocab: {config.vocab_size}")
                gr.Markdown(f"- Seq Len: {config.seq_len}")
                gr.Markdown(f"**Generation**")
                gr.Markdown(f"- Temperature: {gen_config.temperature}")
                gr.Markdown(f"- Top-K: {gen_config.top_k}")
                gr.Markdown(f"- Top-P: {gen_config.top_p}")

        if examples:
            gr.Examples(examples=examples, inputs=[prompt_input])

        generate_btn.click(
            fn=generate,
            inputs=[prompt_input, temperature, top_k, top_p, max_new_tokens, seed],
            outputs=[output_text],
        )

    return demo