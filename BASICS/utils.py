import os
import json
import math
import random
import hashlib
import logging
from typing import Any, Dict, List, Optional, Tuple, Union
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from datetime import datetime

import torch
import numpy as np

logger = logging.getLogger("basicgpt")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(device_str: str = "auto") -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def get_dtype(dtype_str: Optional[str], device: torch.device) -> torch.dtype:
    if dtype_str is not None:
        mapping = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        return mapping.get(dtype_str, torch.float32)
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def get_activation(activation: str):
    if activation == "gelu":
        return torch.nn.GELU(approximate="none")
    if activation == "gelu_fast":
        return torch.nn.GELU(approximate="tanh")
    if activation == "gelu_pytorch_tanh":
        return torch.nn.GELU(approximate="tanh")
    if activation == "swiglu":
        return torch.nn.SiLU()
    if activation == "geglu":
        return torch.nn.GELU()
    if activation == "relu2":
        return torch.nn.ReLU()
    raise ValueError(f"Unknown activation: {activation}")


def round_up(x: int, multiple: int) -> int:
    return ((x + multiple - 1) // multiple) * multiple


def format_bytes(nbytes: int) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(nbytes) < 1024.0:
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024.0
    return f"{nbytes:.1f} PB"


def format_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        m, s = divmod(seconds, 60)
        return f"{int(m)}m {int(s)}s"
    h, m = divmod(seconds, 3600)
    return f"{int(h)}h {int(m)}m"


def get_gpu_memory() -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {"allocated_gb": 0.0, "reserved_gb": 0.0, "max_allocated_gb": 0.0}
    return {
        "allocated_gb": torch.cuda.memory_allocated() / 1e9,
        "reserved_gb": torch.cuda.memory_reserved() / 1e9,
        "max_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
    }


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "non_trainable": total - trainable}


def count_flops_gpt(config: Any, seq_len: int, batch_size: int) -> float:
    d_model = config.d_model
    n_layers = config.n_layers
    n_heads = config.n_heads
    d_head = d_model // n_heads
    d_ff = config.d_ff if hasattr(config, "d_ff") else 4 * d_model
    vocab = config.vocab_size

    attn_flops = 2 * batch_size * seq_len * seq_len * d_model
    ffn_flops = 2 * batch_size * seq_len * d_model * d_ff * 2
    embed_flops = batch_size * seq_len * d_model * vocab
    total_per_token = attn_flops / seq_len + ffn_flops / seq_len + embed_flops / seq_len
    return total_per_token * seq_len * batch_size * n_layers


def get_lr(
    lr: float,
    step: int,
    warmup_steps: int,
    total_steps: int,
    scheduler: str = "cosine",
    lr_min: float = 1e-6,
    lr_max: float = 3e-4,
    cycles: int = 1,
    pct_start: float = 0.3,
    patience: int = 0,
    factor: float = 0.5,
) -> float:
    if step < warmup_steps and warmup_steps > 0:
        return lr * (step + 1) / warmup_steps

    if scheduler == "constant":
        return lr

    if scheduler == "linear":
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return lr_max * (1 - progress) + lr_min * progress

    if scheduler == "cosine":
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(progress, 1.0)
        return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * progress))

    if scheduler == "cosine_restart":
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(progress, 1.0)
        cycle_len = total_steps / cycles
        cycle_pos = (step - warmup_steps) % cycle_len
        cycle_progress = cycle_pos / max(1, cycle_len)
        return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * cycle_progress))

    if scheduler == "polynomial":
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(progress, 1.0)
        return lr_min + (lr_max - lr_min) * (1 - progress) ** 2

    if scheduler == "onecycle":
        total_warmup = int(total_steps * pct_start)
        total_cooldown = total_steps - total_warmup
        if step < total_warmup:
            return lr_max * (step + 1) / total_warmup
        progress = (step - total_warmup) / max(1, total_cooldown)
        progress = min(progress, 1.0)
        return lr_max * (1 - progress) + lr_min * progress

    if scheduler == "reduce_on_plateau":
        return lr

    return lr


def create_logger(log_dir: str, name: str = "basicgpt") -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if logger.handlers:
        logger.handlers.clear()
    fh = logging.FileHandler(os.path.join(log_dir, "training.log"))
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh.setFormatter(fmt)
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def save_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


def load_json(path: str) -> Any:
    with open(path, "r") as f:
        return json.load(f)


def save_pkl(path: str, data: Any) -> None:
    import pickle
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f)


def load_pkl(path: str) -> Any:
    import pickle
    with open(path, "rb") as f:
        return pickle.load(f)


def git_commit_hash() -> str:
    try:
        import subprocess
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        )
        if result.returncode == 0:
            return result.stdout.strip()[:12]
    except Exception:
        pass
    return "unknown"


def get_memory_usage() -> Dict[str, float]:
    result = {"cpu_ram_gb": 0.0}
    if torch.cuda.is_available():
        result["gpu_allocated_gb"] = torch.cuda.memory_allocated() / 1e9
        result["gpu_reserved_gb"] = torch.cuda.memory_reserved() / 1e9
        result["gpu_max_allocated_gb"] = torch.cuda.max_memory_allocated() / 1e9
    try:
        import psutil
        result["cpu_ram_gb"] = psutil.virtual_memory().used / 1e9
    except ImportError:
        pass
    return result


@contextmanager
def no_grad():
    with torch.no_grad():
        yield


@contextmanager
def eval_mode(*models):
    old_modes = [m.training for m in models]
    for m in models:
        m.eval()
    try:
        yield
    finally:
        for m, old in zip(models, old_modes):
            m.train(old)


def flatten_dict(d: Dict, parent_key: str = "", sep: str = ".") -> Dict:
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def tensor_info(tensor: torch.Tensor) -> str:
    return f"shape={tuple(tensor.shape)}, dtype={tensor.dtype}, device={tensor.device}"


class Timer:
    def __init__(self):
        self.start_time = None
        self.elapsed = 0.0

    def __enter__(self):
        self.start_time = datetime.now()
        return self

    def __exit__(self, *args):
        self.elapsed = (datetime.now() - self.start_time).total_seconds()

    def reset(self):
        self.elapsed = 0.0
        self.start_time = None

    @property
    def seconds(self) -> float:
        if self.start_time is not None:
            return (datetime.now() - self.start_time).total_seconds() + self.elapsed
        return self.elapsed


class EMA:
    def __init__(self, decay: float = 0.9999):
        self.decay = decay
        self.shadow = {}

    def update(self, model: torch.nn.Module) -> None:
        for name, param in model.named_parameters():
            if param.requires_grad:
                if name not in self.shadow:
                    self.shadow[name] = param.detach().clone()
                else:
                    self.shadow[name] = self.decay * self.shadow[name] + (1 - self.decay) * param.detach()

    def apply_shadow(self, model: torch.nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.data.copy_(self.shadow[name])

    def restore(self, model: torch.nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.data.copy_(self.shadow[name])

    def state_dict(self) -> Dict:
        return self.shadow.copy()

    def load_state_dict(self, state: Dict) -> None:
        self.shadow = state.copy()