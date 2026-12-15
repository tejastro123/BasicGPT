"""Full MiniGPT model: token+positional embedding -> N transformer blocks -> LN -> LM head."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .embedding import TokenEmbedding
from .positional import LearnedPositionalEmbedding
from .transformer_block import TransformerBlock
from .layernorm import LayerNorm


class MiniGPT(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=4,
                 max_seq_len=256, d_ff=None, dropout=0.1):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.token_embed = TokenEmbedding(vocab_size, d_model)
        self.pos_embed = LearnedPositionalEmbedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, max_seq_len, d_ff=d_ff, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.ln_f = LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # weight tying: share embedding and output projection weights (standard GPT trick)
        self.lm_head.weight = self.token_embed.embed.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        # idx: (batch, seq_len)
        batch, seq_len = idx.shape
        assert seq_len <= self.max_seq_len, f"sequence length {seq_len} > max_seq_len {self.max_seq_len}"

        tok_emb = self.token_embed(idx)                      # (batch, seq_len, d_model)
        pos_emb = self.pos_embed(seq_len, idx.device)         # (seq_len, d_model)
        x = self.drop(tok_emb + pos_emb)

        attn_maps = []
        for block in self.blocks:
            x, attn = block(x)
            attn_maps.append(attn)

        x = self.ln_f(x)
        logits = self.lm_head(x)  # (batch, seq_len, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
        return logits, loss, attn_maps

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, eos_token_id=None):
        """Autoregressive sampling. idx: (batch, seq_len) prompt token ids."""
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_seq_len:]
            logits, _, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            if top_p is not None:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                probs = F.softmax(sorted_logits, dim=-1)
                cum_probs = torch.cumsum(probs, dim=-1)
                remove = cum_probs > top_p
                remove[:, 1:] = remove[:, :-1].clone()
                remove[:, 0] = False
                sorted_logits[remove] = float("-inf")
                logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)

            if eos_token_id is not None and (next_id == eos_token_id).all():
                break
        return idx

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    model = MiniGPT(vocab_size=65, d_model=64, n_heads=4, n_layers=2, max_seq_len=32)
    x = torch.randint(0, 65, (2, 16))
    y = torch.randint(0, 65, (2, 16))
    logits, loss, _ = model(x, y)
    print("logits:", logits.shape, "loss:", loss.item())
    print("params:", model.num_params())
    gen = model.generate(x[:, :4], max_new_tokens=10)
    print("generated shape:", gen.shape)
