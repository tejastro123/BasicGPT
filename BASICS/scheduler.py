import math
from typing import Optional


def build_scheduler(optimizer, config, num_training_steps: int):
    sched_type = getattr(config, "scheduler", "cosine")
    warmup_steps = getattr(config, "warmup_steps", 2000)
    lr_min = getattr(config, "lr_min", 1e-6)
    lr_max = getattr(config, "lr_max", 3e-4)
    cycles = getattr(config, "cosine_restart_cycles", 1)
    pct_start = getattr(config, "onecycle_pct_start", 0.3)
    patience = getattr(config, "reduce_patience", 5)
    factor = getattr(config, "reduce_factor", 0.5)

    if sched_type == "constant":
        return _ConstantScheduler(optimizer, lr_max)
    if sched_type == "linear":
        return _LinearScheduler(optimizer, warmup_steps, num_training_steps, lr_max, lr_min)
    if sched_type == "cosine":
        return _CosineScheduler(optimizer, warmup_steps, num_training_steps, lr_max, lr_min)
    if sched_type == "cosine_restart":
        return _CosineRestartScheduler(optimizer, warmup_steps, num_training_steps, lr_max, lr_min, cycles)
    if sched_type == "polynomial":
        return _PolynomialScheduler(optimizer, warmup_steps, num_training_steps, lr_max, lr_min)
    if sched_type == "onecycle":
        total_warmup = int(num_training_steps * pct_start)
        return _OneCycleScheduler(optimizer, total_warmup, num_training_steps, lr_max, lr_min)
    if sched_type == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=patience, factor=factor, min_lr=lr_min
        )
    return _CosineScheduler(optimizer, warmup_steps, num_training_steps, lr_max, lr_min)


class _ConstantScheduler:
    def __init__(self, optimizer, lr):
        self.optimizer = optimizer
        self.lr = lr

    def step(self, step):
        pass

    def get_last_lr(self):
        return [self.lr]


class _LinearScheduler:
    def __init__(self, optimizer, warmup_steps, total_steps, lr_max, lr_min):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.lr_max = lr_max
        self.lr_min = lr_min

    def step(self, step):
        lr = self.lr_max
        if step < self.warmup_steps and self.warmup_steps > 0:
            lr = self.lr_max * (step + 1) / self.warmup_steps
        else:
            progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            lr = self.lr_max * (1 - progress) + self.lr_min * progress
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def get_last_lr(self):
        return [pg["lr"] for pg in self.optimizer.param_groups]


class _CosineScheduler:
    def __init__(self, optimizer, warmup_steps, total_steps, lr_max, lr_min):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.lr_max = lr_max
        self.lr_min = lr_min

    def step(self, step):
        lr = self.lr_max
        if step < self.warmup_steps and self.warmup_steps > 0:
            lr = self.lr_max * (step + 1) / self.warmup_steps
        else:
            progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            progress = min(progress, 1.0)
            lr = self.lr_min + 0.5 * (self.lr_max - self.lr_min) * (1 + math.cos(math.pi * progress))
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def get_last_lr(self):
        return [pg["lr"] for pg in self.optimizer.param_groups]


class _CosineRestartScheduler:
    def __init__(self, optimizer, warmup_steps, total_steps, lr_max, lr_min, cycles):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.lr_max = lr_max
        self.lr_min = lr_min
        self.cycles = cycles

    def step(self, step):
        lr = self.lr_max
        if step < self.warmup_steps and self.warmup_steps > 0:
            lr = self.lr_max * (step + 1) / self.warmup_steps
        else:
            progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            progress = min(progress, 1.0)
            cycle_len = self.total_steps / self.cycles
            cycle_pos = (step - self.warmup_steps) % cycle_len
            cycle_progress = cycle_pos / max(1, cycle_len)
            lr = self.lr_min + 0.5 * (self.lr_max - self.lr_min) * (1 + math.cos(math.pi * cycle_progress))
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def get_last_lr(self):
        return [pg["lr"] for pg in self.optimizer.param_groups]


class _PolynomialScheduler:
    def __init__(self, optimizer, warmup_steps, total_steps, lr_max, lr_min):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.lr_max = lr_max
        self.lr_min = lr_min

    def step(self, step):
        lr = self.lr_max
        if step < self.warmup_steps and self.warmup_steps > 0:
            lr = self.lr_max * (step + 1) / self.warmup_steps
        else:
            progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            progress = min(progress, 1.0)
            lr = self.lr_min + (self.lr_max - self.lr_min) * (1 - progress) ** 2
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def get_last_lr(self):
        return [pg["lr"] for pg in self.optimizer.param_groups]


class _OneCycleScheduler:
    def __init__(self, optimizer, warmup_steps, total_steps, lr_max, lr_min):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.lr_max = lr_max
        self.lr_min = lr_min

    def step(self, step):
        lr = self.lr_max
        if step < self.warmup_steps:
            lr = self.lr_max * (step + 1) / self.warmup_steps
        else:
            progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            progress = min(progress, 1.0)
            lr = self.lr_max * (1 - progress) + self.lr_min * progress
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def get_last_lr(self):
        return [pg["lr"] for pg in self.optimizer.param_groups]