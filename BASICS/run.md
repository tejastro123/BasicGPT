# HOW TO RUN

## Install dependencies

pip install torch numpy

## Optional extras

pip install gradio matplotlib scikit-learn onnx tensorboard rich

## or all at once

pip install -e ".[all]"

## Run training (from repo root)

py -m app.py

## Train

model, tokenizer, trainer = train(
    dataset_path='data.txt',
    seq_len=256,
    max_steps=5000,
)

## Generate

output = generate('Hello, the meaning of life is', model, tokenizer)
print(output)

## Evaluate

ppl = evaluate(model, tokenizer)
print(f'Perplexity: {ppl:.2f}')
"
