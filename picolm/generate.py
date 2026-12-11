"""Streaming generation engine with unified hybrid cache (DeltaNet O(1) + KV Cache + Engram)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from picolm.model import PicoLM
from picolm.tokenizer import BilingualTokenizer


@dataclass
class GenerationConfig:
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    stop_token_ids: tuple[int, ...] = (1, 3)  # <|endoftext|>, <|im_end|>


def _sample_next_token(
    logits: torch.Tensor,
    seen_tokens: list[int],
    cfg: GenerationConfig,
) -> int:
    """Sample a single next token ID from 1D logits (vocab_size,)."""
    logits = logits.float().clone()

    # Apply repetition penalty to previously seen tokens
    if cfg.repetition_penalty != 1.0 and seen_tokens:
        unique_ids = torch.tensor(list(set(seen_tokens)), device=logits.device, dtype=torch.long)
        scores = logits.index_select(0, unique_ids)
        scores = torch.where(
            scores < 0, scores * cfg.repetition_penalty, scores / cfg.repetition_penalty
        )
        logits.index_copy_(0, unique_ids, scores)

    if cfg.temperature <= 0.0:
        return int(torch.argmax(logits).item())

    logits = logits / cfg.temperature

    # Top-k filtering
    if cfg.top_k > 0 and cfg.top_k < logits.size(-1):
        top_vals, _ = torch.topk(logits, cfg.top_k)
        logits = logits.masked_fill(logits < top_vals[-1], float("-inf"))

    # Top-p (nucleus) filtering
    if 0.0 < cfg.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove_mask = cum_probs > cfg.top_p
        # Keep at least the highest-probability token
        remove_mask[1:] = remove_mask[:-1].clone()
        remove_mask[0] = False
        indices_to_remove = sorted_indices[remove_mask]
        logits[indices_to_remove] = float("-inf")

    probs = F.softmax(logits, dim=-1)
    if torch.isnan(probs).any() or probs.sum() <= 0:
        return int(torch.argmax(logits).item())
    return int(torch.multinomial(probs, num_samples=1).item())


@torch.no_grad()
def generate_stream(
    model: PicoLM,
    input_ids: list[int],
    gen_config: GenerationConfig,
    device: torch.device | str,
) -> Iterator[int]:
    """Yield generated token IDs one by one using ModelCache (O(1) DeltaNet + 25% KV cache)."""
    was_training = model.training
    model.eval()
    try:
        max_len = model.config.max_seq_len
        if len(input_ids) >= max_len:
            input_ids = input_ids[-(max_len - 1) :]

        prompt_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
        seen = list(input_ids)

        # Prefill phase
        logits, _, cache = model(prompt_tensor, past_cache=None, use_cache=True)
        next_token = _sample_next_token(logits[0, -1], seen, gen_config)

        for _ in range(gen_config.max_new_tokens):
            if next_token in gen_config.stop_token_ids:
                break
            yield next_token
            seen.append(next_token)

            if cache is not None and cache.seen_tokens >= max_len:
                break

            step_input = torch.tensor([[next_token]], dtype=torch.long, device=device)
            logits, _, cache = model(step_input, past_cache=cache, use_cache=True)
            next_token = _sample_next_token(logits[0, -1], seen, gen_config)
    finally:
        if was_training:
            model.train()


def generate_text(
    model: PicoLM,
    tokenizer: BilingualTokenizer,
    prompt: str,
    device: torch.device | str,
    gen_config: GenerationConfig | None = None,
) -> str:
    """Generate a raw text continuation (used to inspect pretraining progress)."""
    cfg = gen_config or GenerationConfig(
        max_new_tokens=80,
        stop_token_ids=(tokenizer.eos_id, tokenizer.im_end_id),
    )
    input_ids = tokenizer.encode(prompt)
    if not input_ids:
        input_ids = [tokenizer.eos_id]
    generated = list(generate_stream(model, input_ids, cfg, device))
    return tokenizer.decode(generated, skip_special_tokens=True)


def generate_reply(
    model: PicoLM,
    tokenizer: BilingualTokenizer,
    messages: list[dict[str, str]],
    device: torch.device | str,
    gen_config: GenerationConfig | None = None,
    on_delta: Callable[[str], None] | None = None,
) -> tuple[str, int]:
    """Generate a ChatML assistant reply with clean UTF-8 streaming callback.

    Returns:
        (full_reply_text, num_generated_tokens)
    """
    cfg = gen_config or GenerationConfig(
        max_new_tokens=256,
        stop_token_ids=(tokenizer.eos_id, tokenizer.im_end_id),
    )
    input_ids, _ = tokenizer.encode_chat_messages(messages, add_generation_prompt=True)

    generated: list[int] = []
    printed_text = ""
    for tok_id in generate_stream(model, input_ids, cfg, device):
        generated.append(tok_id)
        if on_delta is not None:
            decoded = tokenizer.decode(generated, skip_special_tokens=True)
            # Avoid flushing incomplete trailing UTF-8 replacement chars mid-character
            if "\ufffd" not in decoded[len(printed_text) :]:
                delta = decoded[len(printed_text) :]
                if delta:
                    on_delta(delta)
                    printed_text = decoded

    final_text = tokenizer.decode(generated, skip_special_tokens=True)
    if on_delta is not None and len(final_text) > len(printed_text):
        on_delta(final_text[len(printed_text) :])
    return final_text, len(generated)
