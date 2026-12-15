"""Central config for MiniGPT. Edit here or override via CLI flags in train.py."""
from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int = 65
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    max_seq_len: int = 128
    d_ff: int = None
    dropout: float = 0.1


@dataclass
class TrainConfig:
    batch_size: int = 32
    block_size: int = 128
    max_iters: int = 3000
    eval_interval: int = 200
    eval_iters: int = 50
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_iters: int = 100
    grad_clip: float = 1.0
    device: str = "cuda"  # falls back to cpu automatically if unavailable
    seed: int = 1337
    tokenizer: str = "char"  # char | word | bpe
    corpus_path: str = "data/sample_corpus.txt"
    checkpoint_dir: str = "checkpoints"
    checkpoint_name: str = "minigpt.pt"
