import torch
from torch.optim import AdamW, SGD, Adam, RMSprop
from typing import Optional


def build_optimizer(model: torch.nn.Module, config) -> torch.optim.Optimizer:
    opt_type = getattr(config, "optimizer", "adamw")
    lr = getattr(config, "lr", 3e-4)
    weight_decay = getattr(config, "weight_decay", 0.1)
    betas = getattr(config, "betas", (0.9, 0.95))
    eps = getattr(config, "adam_eps", 1e-8)

    param_groups = [
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and "bias" not in n and p.dim() != 1],
         "weight_decay": weight_decay},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and ("bias" in n or p.dim() == 1)],
         "weight_decay": 0.0},
    ]

    if opt_type == "adamw":
        return AdamW(param_groups, lr=lr, betas=betas, eps=eps)
    if opt_type == "adam":
        return Adam(param_groups, lr=lr, betas=betas, eps=eps)
    if opt_type == "sgd":
        return SGD(param_groups, lr=lr, momentum=0.9, nesterov=True)
    if opt_type == "rmsprop":
        return RMSprop(param_groups, lr=lr, alpha=0.9, eps=eps)
    if opt_type == "lion":
        return Lion(param_groups, lr=getattr(config, "lion_lr", 1e-3), betas=(getattr(config, "lion_beta", 0.9), 0.999))
    raise ValueError(f"Unknown optimizer: {opt_type}")


class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), weight_decay: float = 0.0):
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                state["step"] += 1
                exp_avg = state["exp_avg"]
                beta1, beta2 = group["betas"]
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                update = exp_avg.clone()
                if group["weight_decay"] != 0.0:
                    update.add_(p, alpha=group["weight_decay"])
                p.add_(update, alpha=-group["lr"])
        return loss