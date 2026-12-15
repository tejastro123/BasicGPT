import torch
import torch.nn as nn
import math
from typing import Optional, Tuple

from config import GPTConfig
from attention import Attention
from embeddings import build_positional_embedding, apply_rope
from feedforward import build_ffn
from utils import count_parameters


class GPTBlock(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.d_model, eps=config.norm_eps, bias=config.bias)
        self.attn = Attention(config)
        self.ln_2 = nn.LayerNorm(config.d_model, eps=config.norm_eps, bias=config.bias)
        self.ffn = build_ffn(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        attn_weights_out: bool = False,
    ) -> torch.Tensor:
        residual = x
        x = self.ln_1(x)
        attn_out = self.attn(x, rope_cos=rope_cos, rope_sin=rope_sin, attn_weights_out=attn_weights_out)
        if attn_weights_out:
            x, attn_weights = attn_out
            residual = self.dropout(x) + residual
            x = self.ln_2(residual)
            x = self.ffn(x) + x
            return x, attn_weights
        residual = self.dropout(attn_out) + residual
        x = self.ln_2(residual)
        x = self.ffn(x) + x
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.wte = nn.Embedding(config.vocab_size, config.d_model)
        self.wpe = build_positional_embedding(config)
        self.drop = nn.Dropout(config.dropout)

        self.h = nn.ModuleList([GPTBlock(config) for _ in range(config.n_layers)])

        self.ln_f = nn.LayerNorm(config.d_model, eps=config.norm_eps, bias=config.bias)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.wte.weight

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            elif isinstance(module, nn.LayerNorm):
                torch.nn.init.zeros_(module.bias)
                torch.nn.init.ones_(module.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        return_attn_weights: bool = False,
    ) -> dict:
        B, T = input_ids.shape
        device = input_ids.device

        tok_emb = self.wte(input_ids)
        pos_emb = self.wpe(input_ids)
        x = self.drop(tok_emb + pos_emb)

        attn_weights_list = []
        for block in self.h:
            if return_attn_weights:
                x, attn_w = block(x, mask=mask, attn_weights_out=True)
                attn_weights_list.append(attn_w)
            else:
                x = block(x, mask=mask)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )

        output = {"logits": logits, "loss": loss}
        if return_attn_weights:
            output["attn_weights"] = attn_weights_list
        return output

    def configure_optimizers(self, config):
        from optimizer import build_optimizer
        return build_optimizer(self, config)

    def configure_scheduler(self, optimizer, num_steps):
        from scheduler import build_scheduler
        return build_scheduler(optimizer, self.config, num_steps)

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(config: GPTConfig) -> GPT:
    model = GPT(config)
    return model