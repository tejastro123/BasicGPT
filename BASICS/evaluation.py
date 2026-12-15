import torch
import torch.nn.functional as F
from typing import List, Dict, Optional, Tuple


def compute_perplexity(model: torch.nn.Module, dataloader, device: torch.device, max_iters: int = 100) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= max_iters:
                break
            input_ids, targets = batch
            input_ids = input_ids.to(device)
            targets = targets.to(device)
            outputs = model(input_ids, targets=targets)
            loss = outputs["loss"]
            total_loss += loss.item() * input_ids.numel()
            total_tokens += input_ids.numel()
    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = float(torch.exp(torch.tensor(avg_loss)).item())
    model.train()
    return perplexity


def compute_loss(model: torch.nn.Module, dataloader, device: torch.device, max_iters: int = 100) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= max_iters:
                break
            input_ids, targets = batch
            input_ids = input_ids.to(device)
            targets = targets.to(device)
            outputs = model(input_ids, targets=targets)
            loss = outputs["loss"]
            total_loss += loss.item() * input_ids.numel()
            total_tokens += input_ids.numel()
    avg_loss = total_loss / max(total_tokens, 1)
    model.train()
    return avg_loss


def compute_bits_per_char(model: torch.nn.Module, dataloader, device: torch.device, max_iters: int = 100) -> float:
    loss = compute_loss(model, dataloader, device, max_iters)
    return loss * float(torch.log(torch.tensor(2.0)).item())


def benchmark_generation(
    model: torch.nn.Module,
    tokenizer,
    prompts: List[str],
    device: torch.device,
    max_new_tokens: int = 128,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.9,
) -> Dict:
    model.eval()
    results = []
    total_time = 0.0
    total_tokens = 0

    with torch.no_grad():
        for prompt in prompts:
            input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
            start = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
            end = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None

            if start is not None:
                start.record()

            generated = greedy_decode(
                model, input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )

            if end is not None:
                end.record()
                torch.cuda.synchronize()
                elapsed = start.elapsed_time(end) / 1000.0
            else:
                elapsed = 0.0

            output_text = tokenizer.decode(generated[0].tolist())
            new_tokens = generated.shape[1] - input_ids.shape[1]
            total_time += elapsed
            total_tokens += new_tokens
            results.append({
                "prompt": prompt,
                "output": output_text,
                "new_tokens": new_tokens,
                "time_sec": elapsed,
                "tokens_per_sec": new_tokens / max(elapsed, 1e-6),
            })

    avg_time = total_time / max(len(prompts), 1)
    avg_tok_per_sec = total_tokens / max(total_time, 1e-6)

    return {
        "results": results,
        "avg_time_per_prompt_sec": avg_time,
        "avg_tokens_per_sec": avg_tok_per_sec,
        "total_tokens_generated": total_tokens,
    }


def greedy_decode(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int = 256,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.9,
) -> torch.Tensor:
    generated = input_ids.clone()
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
    return generated


def generate_text_samples(
    model: torch.nn.Module,
    tokenizer,
    prompts: List[str],
    device: torch.device,
    max_new_tokens: int = 128,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.9,
    num_samples: int = 5,
) -> List[Dict]:
    model.eval()
    samples = []
    with torch.no_grad():
        for i, prompt in enumerate(prompts[:num_samples]):
            input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
            generated = greedy_decode(model, input_ids, max_new_tokens, temperature, top_k, top_p)
            output = tokenizer.decode(generated[0].tolist())
            samples.append({"prompt": prompt, "output": output, "prompt_len": len(prompt), "output_len": len(output)})
    model.train()
    return samples


def compare_configs(
    model, tokenizer, prompts, device, configs: List[Dict], max_new_tokens: int = 64
) -> List[Dict]:
    results = []
    for cfg in configs:
        gen_cfg = GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=cfg.get("temperature", 1.0),
            top_k=cfg.get("top_k", 0),
            top_p=cfg.get("top_p", 0.9),
        )
        benchmark = benchmark_generation(model, tokenizer, prompts, device, max_new_tokens=max_new_tokens,
                                        temperature=cfg.get("temperature", 1.0),
                                        top_k=cfg.get("top_k", 0),
                                        top_p=cfg.get("top_p", 0.9))
        results.append({"config": cfg, "benchmark": benchmark})
    return results