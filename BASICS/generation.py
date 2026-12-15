import torch
import torch.nn.functional as F
from typing import Optional, List, Callable, Iterator, Tuple


class GenerationConfig:
    def __init__(
        self,
        max_new_tokens: int = 256,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.9,
        typical_p: float = 0.0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        no_repeat_ngram_size: int = 0,
        length_penalty: float = 1.0,
        beam_size: int = 1,
        stop_sequences: Optional[List[str]] = None,
        stream: bool = False,
    ):
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.typical_p = typical_p
        self.min_p = min_p
        self.repetition_penalty = repetition_penalty
        self.frequency_penalty = frequency_penalty
        self.presence_penalty = presence_penalty
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.length_penalty = length_penalty
        self.beam_size = beam_size
        self.stop_sequences = stop_sequences or []
        self.stream = stream


class KVCache:
    def __init__(self, batch_size: int, n_heads: int, d_head: int, seq_len: int, device: torch.device):
        self.n_heads = n_heads
        self.d_head = d_head
        self.k_cache = torch.zeros(batch_size, n_heads, seq_len, d_head, device=device)
        self.v_cache = torch.zeros(batch_size, n_heads, seq_len, d_head, device=device)
        self.current_length = 0

    def update(self, key: torch.Tensor, value: torch.Tensor, layer_idx: int) -> None:
        seq_len = key.shape[2]
        self.k_cache[:, :, self.current_length: self.current_length + seq_len, :] = key
        self.v_cache[:, :, self.current_length: self.current_length + seq_len, :] = value
        self.current_length += seq_len

    def get(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.k_cache[:, :, : self.current_length, :], self.v_cache[:, :, : self.current_length, :]

    def reset(self) -> None:
        self.current_length = 0
        self.k_cache.zero_()
        self.v_cache.zero_()


def sample_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.9,
    typical_p: float = 0.0,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    no_repeat_ngram_size: int = 0,
    generated_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if temperature != 1.0:
        logits = logits / temperature

    if repetition_penalty != 1.0 and generated_ids is not None:
        for token_id in generated_ids:
            logits[token_id] /= repetition_penalty

    if frequency_penalty != 0.0 and generated_ids is not None:
        unique_ids, counts = generated_ids.unique(return_counts=True)
        for uid, cnt in zip(unique_ids, counts):
            logits[uid] -= frequency_penalty * cnt

    if presence_penalty != 0.0 and generated_ids is not None:
        unique_ids = generated_ids.unique()
        for uid in unique_ids:
            logits[uid] -= presence_penalty

    if no_repeat_ngram_size > 0 and generated_ids is not None:
        if generated_ids.shape[0] >= no_repeat_ngram_size:
            ngram = tuple(generated_ids[-no_repeat_ngram_size:].tolist())
            logits[ngram[-1]] = float("-inf")

    if top_k > 0:
        top_k = min(top_k, logits.shape[-1])
        top_k_values, _ = torch.topk(logits, top_k)
        min_top_k = top_k_values[:, -1, None]
        logits = torch.where(logits < min_top_k, torch.full_like(logits, float("-inf")), logits)

    if top_p < 1.0 and top_p > 0.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= top_p
        sorted_logits = torch.where(mask, torch.full_like(sorted_logits, float("-inf")), sorted_logits)
        logits = sorted_logits.scatter(-1, sorted_indices, sorted_logits)

    if typical_p > 0.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(probs, dim=-1)
        mask = torch.abs(cumulative_probs - 0.5) < typical_p
        sorted_logits = torch.where(mask, sorted_logits, torch.full_like(sorted_logits, float("-inf")))
        logits = sorted_logits.scatter(-1, sorted_indices, sorted_logits)

    if min_p > 0.0:
        max_probs, _ = torch.max(F.softmax(logits, dim=-1), dim=-1, keepdim=True)
        min_threshold = max_probs * min_p
        logits = torch.where(F.softmax(logits, dim=-1) < min_threshold, torch.full_like(logits, float("-inf")), logits)

    return logits


def greedy_decode(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int = 256,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.9,
    repetition_penalty: float = 1.0,
    stop_sequences: Optional[List[str]] = None,
) -> torch.Tensor:
    model.eval()
    generated = input_ids.clone()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            outputs = model(generated)
            logits = outputs["logits"][:, -1, :]
            if temperature != 1.0:
                logits = logits / temperature
            if top_k > 0:
                top_k = min(top_k, logits.shape[-1])
                top_k_values, _ = torch.topk(logits, top_k)
                min_top_k = top_k_values[:, -1, None]
                logits = torch.where(logits < min_top_k, torch.full_like(logits, float("-inf")), logits)
            probs = F.softmax(logits, dim=-1)
            next_token = torch.argmax(probs, dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=-1)
            if stop_sequences:
                decoded = decode_tokens(next_token.squeeze(-1).tolist())
                for stop in stop_sequences:
                    if stop in decoded:
                        return generated
    return generated


def sample_decode(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    gen_config: GenerationConfig,
) -> torch.Tensor:
    model.eval()
    generated = input_ids.clone()
    with torch.no_grad():
        for _ in range(gen_config.max_new_tokens):
            outputs = model(generated)
            logits = outputs["logits"][:, -1, :]
            logits = sample_logits(
                logits,
                temperature=gen_config.temperature,
                top_k=gen_config.top_k,
                top_p=gen_config.top_p,
                typical_p=gen_config.typical_p,
                min_p=gen_config.min_p,
                repetition_penalty=gen_config.repetition_penalty,
                frequency_penalty=gen_config.frequency_penalty,
                presence_penalty=gen_config.presence_penalty,
                no_repeat_ngram_size=gen_config.no_repeat_ngram_size,
                generated_ids=generated,
            )
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=-1)
            if gen_config.stop_sequences:
                decoded = decode_tokens(next_token.squeeze(-1).tolist())
                for stop in gen_config.stop_sequences:
                    if stop in decoded:
                        return generated
    return generated


def beam_search_decode(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int = 256,
    beam_size: int = 4,
    temperature: float = 1.0,
    length_penalty: float = 1.0,
) -> torch.Tensor:
    model.eval()
    batch_size = input_ids.shape[0]
    beams = [(input_ids, 0.0)]

    with torch.no_grad():
        for _ in range(max_new_tokens):
            all_candidates = []
            for beam_seq, beam_score in beams:
                outputs = model(beam_seq)
                logits = outputs["logits"][:, -1, :]
                if temperature != 1.0:
                    logits = logits / temperature
                log_probs = F.log_softmax(logits, dim=-1)
                top_log_probs, top_indices = torch.topk(log_probs, beam_size, dim=-1)
                for i in range(beam_size):
                    new_seq = torch.cat([beam_seq, top_indices[:, i:i+1]], dim=-1)
                    new_score = beam_score + top_log_probs[:, i].item()
                    all_candidates.append((new_seq, new_score))

            all_candidates.sort(key=lambda x: x[1] / (len(x[0][0]) ** length_penalty), reverse=True)
            beams = all_candidates[:beam_size]

            if all(len(b[0][0]) > 1 and b[0][0][-1] == 0 for b in beams):
                break

    best_beam = beams[0][0]
    return best_beam


def generate_stream(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    gen_config: GenerationConfig,
) -> Iterator[torch.Tensor]:
    model.eval()
    generated = input_ids.clone()
    with torch.no_grad():
        for _ in range(gen_config.max_new_tokens):
            outputs = model(generated)
            logits = outputs["logits"][:, -1, :]
            logits = sample_logits(
                logits,
                temperature=gen_config.temperature,
                top_k=gen_config.top_k,
                top_p=gen_config.top_p,
                typical_p=gen_config.typical_p,
                min_p=gen_config.min_p,
                repetition_penalty=gen_config.repetition_penalty,
                frequency_penalty=gen_config.frequency_penalty,
                presence_penalty=gen_config.presence_penalty,
                no_repeat_ngram_size=gen_config.no_repeat_ngram_size,
                generated_ids=generated,
            )
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=-1)
            yield next_token
            if gen_config.stop_sequences:
                decoded = decode_tokens(next_token.squeeze(-1).tolist())
                for stop in gen_config.stop_sequences:
                    if stop in decoded:
                        return


def decode_tokens(token_ids: List[int], tokenizer=None) -> str:
    if tokenizer is not None:
        return tokenizer.decode(token_ids)
    return "".join(chr(t) for t in token_ids if t < 256)