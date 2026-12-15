# GPT Studio — Web App

A local browser interface for `gpt_style_transformer.py`.

## Features

- Dark, polished GPT-style chat interface
- Local FastAPI inference backend
- Prompt + response history in the browser
- Temperature, top-k, top-p and max-token controls
- Runtime/model status panel
- Works with a saved `gpt_style_transformer.py` checkpoint
- No external API required

## Project layout

```text
gpt_webapp/
├── app.py
├── requirements.txt
├── README.md
└── static/
    ├── index.html
    ├── styles.css
    └── app.js
```

The app imports the GPT model directly from the sibling file:

```text
gpt_webapp/../gpt_style_transformer.py
```

## Run

From `/mnt/data`:

```bash
python -m pip install -r gpt_webapp/requirements.txt
```

Start with a checkpoint:

```bash
python gpt_webapp/app.py \
  --checkpoint checkpoints/ckpt_step_001000.pt \
  --device auto \
  --host 127.0.0.1 \
  --port 8000
```

Or start the UI with a small randomly initialized model for interface testing:

```bash
python gpt_webapp/app.py
```

Open:

```text
http://127.0.0.1:8000
```

## Important

A randomly initialized GPT model will not produce meaningful language. The UI is immediately usable for testing, but a trained checkpoint is needed for useful generation.

## Architecture

```text
Browser
  │
  │ POST /api/chat
  ▼
FastAPI
  │
  ▼
gpt_style_transformer.py
  │
  ├── Tokenizer
  ├── GPTModel
  ├── RoPE
  ├── RMSNorm
  ├── GQA attention
  ├── SwiGLU
  └── KV-cache generation
  │
  ▼
Generated text
```
