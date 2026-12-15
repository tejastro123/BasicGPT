from dataclasses import dataclass, field
from typing import Optional, List, Literal


@dataclass
class GPTConfig:
    vocab_size: int = 50257
    seq_len: int = 1024
    n_layers: int = 12
    n_heads: int = 12
    d_model: int = 768
    d_ff: int = 3072
    dropout: float = 0.1
    bias: bool = True
    tie_weights: bool = True
    init_std: float = 0.02
    norm_eps: float = 1e-5

    pos_embed: Literal["learned", "sinusoidal", "rope", "alibi", "none"] = "learned"
    rope_theta: float = 10000.0
    rope_scaling: Optional[float] = None
    alibi_heads: Optional[int] = None

    ffn_activation: Literal["gelu", "swiglu", "geglu", "relu2", "gelu_fast", "gelu_pytorch_tanh"] = "gelu"
    ffn_mult: float = 4.0

    attn_impl: Literal["manual", "sdpa", "flash"] = "sdpa"
    attn_dropout: float = 0.1
    use_causal_mask: bool = True

    tokenizer_type: Literal["char", "word", "bpe", "byte_level_bpe", "sentencepiece", "huggingface"] = "bpe"
    bpe_vocab_size: int = 50257
    bpe_merge_file: Optional[str] = None

    optimizer: Literal["adamw", "adam", "lion", "sgd", "rmsprop", "adafactor"] = "adamw"
    lr: float = 3e-4
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    eps: float = 1e-8
    adam_eps: float = 1e-8
    lion_lr: float = 1e-3
    lion_beta: float = 0.9

    scheduler: Literal["linear", "cosine", "cosine_restart", "constant", "polynomial", "onecycle", "reduce_on_plateau"] = "cosine"
    warmup_steps: int = 2000
    warmup_ratio: float = 0.06
    lr_min: float = 1e-6
    lr_max: float = 3e-4
    cosine_restart_cycles: int = 1
    onecycle_pct_start: float = 0.3
    reduce_patience: int = 5
    reduce_factor: float = 0.5

    batch_size: int = 64
    gradient_accumulation_steps: int = 1
    max_steps: int = 10000
    epochs: int = 10
    seq_len_short: int = 256

    precision: Literal["fp32", "fp16", "bf16", "auto"] = "auto"
    grad_clip: float = 1.0
    grad_clip_val: float = 1.0
    use_gradient_checkpointing: bool = False
    use_activation_checkpointing: bool = False

    ema_decay: float = 0.9999
    use_ema: bool = False
    use_swa: bool = False
    swa_start: int = 1000

    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.001

    mixed_precision: bool = True
    compile_model: bool = False

    seed: int = 42
    device: str = "auto"
    dtype: Optional[str] = None

    save_dir: str = "./checkpoints"
    save_every: int = 1000
    save_best: bool = True
    resume: bool = False
    resume_from: Optional[str] = None

    log_dir: str = "./logs"
    log_tensorboard: bool = True
    log_csv: bool = True
    log_json: bool = True
    log_rich: bool = True
    log_every: int = 10

    eval_every: int = 500
    eval_iters: int = 100
    val_split: float = 0.1
    test_split: float = 0.05

    dataset_name: Optional[str] = None
    dataset_path: Optional[str] = None
    dataset_format: Literal["txt", "jsonl", "csv", "parquet", "hf"] = "txt"
    streaming: bool = False
    num_workers: int = 4

    generate_max_new_tokens: int = 256
    generate_temperature: float = 1.0
    generate_top_k: int = 0
    generate_top_p: float = 0.9
    generate_typical_p: float = 0.0
    generate_min_p: float = 0.0
    generate_repetition_penalty: float = 1.0
    generate_frequency_penalty: float = 0.0
    generate_presence_penalty: float = 0.0
    generate_no_repeat_ngram_size: int = 0
    generate_length_penalty: float = 1.0
    generate_beam_size: int = 1
    generate_stream: bool = False
    generate_stop_sequences: Optional[List[str]] = None

    export_onnx: bool = False
    export_torchscript: bool = False
    quantize_dynamic: bool = False
    quantize_static: bool = False
    quantize_bits: int = 8

    push_to_hub: bool = False
    hub_model_id: Optional[str] = None

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.gradient_accumulation_steps

    @property
    def total_steps(self) -> int:
        return self.max_steps if self.max_steps > 0 else self.epochs * 1000