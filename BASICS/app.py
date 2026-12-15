import os
import sys

import torch

from config import GPTConfig
from model import GPT, build_model
from tokenizer import build_tokenizer
from datasets import load_dataset
from dataloader import build_dataloader
from trainer import Trainer
from generation import GenerationConfig, sample_decode, greedy_decode, generate_stream
from evaluation import compute_perplexity, benchmark_generation, generate_text_samples
from checkpoint import CheckpointManager
from utils import set_seed, get_device, get_dtype, create_logger


def main():
    config = GPTConfig()

    if config.seed >= 0:
        set_seed(config.seed)

    device = get_device(config.device)
    dtype = get_dtype(config.dtype, device)

    logger = create_logger(config.log_dir)
    logger.info(f"BasicGPT v2 - Configuration")
    logger.info(f"Device: {device}")
    logger.info(f"Dtype: {dtype}")

    tokenizer = build_tokenizer(
        config.tokenizer_type,
        vocab_size=config.bpe_vocab_size,
        merges_file=config.bpe_merge_file,
    )

    if config.dataset_path:
        train_dataset, val_dataset, test_dataset = load_dataset(config)
        train_loader = build_dataloader(
            train_dataset,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
        )
        val_loader = build_dataloader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
        ) if val_dataset else None
    else:
        train_loader = None
        val_loader = None

    model = build_model(config)
    model.to(device)
    model.train()

    logger.info(f"Model parameters: {model.num_params:,}")
    logger.info(f"Trainable parameters: {model.num_trainable_params:,}")

    if config.compile_model and hasattr(torch, "compile"):
        model = torch.compile(model)

    trainer = Trainer(model, config, train_loader, val_loader)
    trainer.run()

    stats = trainer.get_training_stats()
    logger.info(f"Training complete. Best val loss: {stats['best_val_loss']:.4f}")

    if config.push_to_hub and config.hub_model_id:
        from .export import export_model
        export_model(model, None, config, save_dir="./exports")

    return model, tokenizer, trainer


def train(config: Optional[GPTConfig] = None, **kwargs):
    if config is None:
        config = GPTConfig()
    for k, v in kwargs.items():
        if hasattr(config, k):
            setattr(config, k, v)
    return main()


def generate(prompt: str, model=None, tokenizer=None, config=None, **kwargs):
    if model is None or tokenizer is None:
        model, tokenizer, _ = main()
    model.eval()
    device = next(model.parameters()).device
    gen_config = GenerationConfig(**kwargs)
    input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    with torch.no_grad():
        output_ids = sample_decode(model, input_ids, gen_config)
    return tokenizer.decode(output_ids[0].tolist())


def evaluate(model=None, tokenizer=None, config=None, dataloader=None):
    if model is None or tokenizer is None:
        model, tokenizer, _ = main()
    if dataloader is None:
        _, _, test_dataset = load_dataset(config or GPTConfig())
        dataloader = build_dataloader(test_dataset, batch_size=1)
    device = next(model.parameters()).device
    perplexity = compute_perplexity(model, dataloader, device)
    return perplexity


if __name__ == "__main__":
    main()