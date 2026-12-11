"""Interactive multi-turn bilingual terminal chat for picolm (runs fast on CPU or GPU)."""

from __future__ import annotations

import argparse
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch

from picolm.config import ModelConfig
from picolm.generate import GenerationConfig, generate_reply
from picolm.model import PicoLM
from picolm.tokenizer import BilingualTokenizer


def resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def trim_history(
    messages: list[dict[str, str]],
    tokenizer: BilingualTokenizer,
    max_prompt_tokens: int,
) -> list[dict[str, str]]:
    """Keep system prompt (if any) + most recent turns within max_prompt_tokens."""
    if not messages:
        return messages
    system_msgs = [m for m in messages[:1] if m["role"] == "system"]
    turns = messages[len(system_msgs) :]

    while len(turns) > 1:
        ids, _ = tokenizer.encode_chat_messages(system_msgs + turns, add_generation_prompt=True)
        if len(ids) <= max_prompt_tokens:
            break
        # Drop the oldest user+assistant pair (or single oldest message)
        turns = turns[2:] if len(turns) > 2 else turns[1:]
    return system_msgs + turns


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with a trained picolm checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best.pt / latest.pt")
    parser.add_argument("--tokenizer", type=str, required=True, help="Path to tokenizer.json")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--system", type=str, default=None, help="Optional system prompt")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--once", type=str, default=None, help="Single prompt non-interactive mode")
    args = parser.parse_args()

    device = resolve_device(args.device)
    tokenizer = BilingualTokenizer.load(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ModelConfig.from_dict(ckpt["config"])

    model = PicoLM(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    stats = model.count_parameters()
    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        stop_token_ids=(tokenizer.eos_id, tokenizer.im_end_id),
    )

    base_messages: list[dict[str, str]] = []
    if args.system:
        base_messages.append({"role": "system", "content": args.system})

    if args.once is not None:
        msgs = base_messages + [{"role": "user", "content": args.once}]
        t0 = time.perf_counter()
        reply, n_toks = generate_reply(model, tokenizer, msgs, device, gen_cfg)
        dt = max(1e-6, time.perf_counter() - t0)
        print(reply)
        print(f"[{n_toks} tokens in {dt:.2f}s ({n_toks / dt:.1f} tok/s)]", file=sys.stderr)
        return

    print(
        f"picolm ready on {device} | "
        f"Total {stats['total'] / 1e6:.2f}M / Active {stats['active'] / 1e6:.2f}M | "
        f"Mode: {config.attention_mode} | Type /clear to reset, /exit to quit.\n"
    )
    history = list(base_messages)
    max_prompt_tokens = max(32, config.max_seq_len - min(64, args.max_new_tokens))

    while True:
        try:
            user_input = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_input:
            continue
        if user_input in ("/exit", "/quit"):
            print("Bye!")
            break
        if user_input == "/clear":
            history = list(base_messages)
            print("[History cleared]\n")
            continue

        history.append({"role": "user", "content": user_input})
        history = trim_history(history, tokenizer, max_prompt_tokens)

        print("Assistant > ", end="", flush=True)
        t0 = time.perf_counter()
        reply, n_toks = generate_reply(
            model,
            tokenizer,
            history,
            device,
            gen_cfg,
            on_delta=lambda delta: print(delta, end="", flush=True),
        )
        dt = max(1e-6, time.perf_counter() - t0)
        print(f"\n  ({n_toks} tokens, {n_toks / dt:.1f} tok/s)\n")
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
