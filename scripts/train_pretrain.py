"""Pure-PyTorch pretraining script for picolm (Qwen4-style hybrid or dense baseline).

Features:
  - Auto BF16 (A100/L4/H100) / FP16+GradScaler (T4) / FP32 (CPU)
  - Cosine LR schedule with linear warmup, gradient accumulation, gradient clipping
  - Atomic checkpointing (latest.pt + best.pt) with seamless `--resume auto`
  - Periodic validation loss + Main/MTP/MoE breakdown + live bilingual continuation samples
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
from torch.utils.data import DataLoader

from picolm.config import PRESETS, ModelConfig
from picolm.data import PretrainDataset
from picolm.generate import GenerationConfig, generate_text
from picolm.kernels import describe_active_kernels
from picolm.model import PicoLM
from picolm.tokenizer import BilingualTokenizer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device_and_dtype(device_arg: str, dtype_arg: str) -> tuple[torch.device, torch.dtype]:
    if device_arg == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_arg)

    if dtype_arg == "auto":
        if device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
    else:
        mapping = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
        dtype = mapping[dtype_arg]
    return device, dtype


def get_lr(step: int, max_steps: int, max_lr: float, warmup_steps: int) -> float:
    min_lr = max_lr * 0.1
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


def atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".{target_path.name}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def unwrap_model(model: PicoLM) -> PicoLM:
    return getattr(model, "_orig_mod", model)


@torch.no_grad()
def evaluate(
    model: PicoLM,
    val_loader: DataLoader,
    device: torch.device,
    autocast_ctx,
    max_batches: int = 20,
) -> float:
    model.eval()
    losses: list[float] = []
    for idx, (x, y) in enumerate(val_loader):
        if idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast_ctx:
            _, loss, _ = model(x, targets=y, return_logits=False)
        # Report main CE loss for apples-to-apples perplexity comparison
        main_l = unwrap_model(model).last_loss_breakdown.get("main", float(loss.item()))
        losses.append(main_l)
    model.train()
    return float(sum(losses) / max(1, len(losses)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain picolm from scratch.")
    parser.add_argument("--data-dir", type=str, required=True, help="Dir with train.bin & val.bin")
    parser.add_argument("--tokenizer", type=str, required=True, help="Path to tokenizer.json")
    parser.add_argument("--out-dir", type=str, required=True, help="Output checkpoint directory")
    parser.add_argument("--preset", type=str, default="small", choices=list(PRESETS.keys()))
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--save-interval", type=int, default=200)
    parser.add_argument("--sample-interval", type=int, default=200)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--resume", type=str, default=None, help="'auto' or checkpoint path")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "fp32", "bf16", "fp16"])
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device, dtype = resolve_device_and_dtype(args.device, args.dtype)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = BilingualTokenizer.load(args.tokenizer)
    overrides: dict[str, Any] = {"vocab_size": tokenizer.vocab_size}
    if args.max_seq_len is not None:
        overrides["max_seq_len"] = args.max_seq_len

    # Check for resume checkpoint first so config matches exactly
    resume_path: Path | None = None
    if args.resume == "auto":
        candidate = out_dir / "latest.pt"
        if candidate.exists():
            resume_path = candidate
    elif args.resume:
        resume_path = Path(args.resume)

    ckpt: dict[str, Any] | None = None
    if resume_path is not None and resume_path.exists():
        print(f"Resuming pretraining from {resume_path}...")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        config = ModelConfig.from_dict(ckpt["config"])
    else:
        config = ModelConfig.from_preset(args.preset, **overrides)

    model = PicoLM(config).to(device)
    param_stats = model.count_parameters()
    print(
        f"Model [{args.preset}] on {device} ({dtype}) | "
        f"Total: {param_stats['total'] / 1e6:.2f}M | "
        f"Active/tok: {param_stats['active'] / 1e6:.2f}M | "
        f"Engram: {param_stats['engram'] / 1e6:.2f}M | "
        f"MTP: {param_stats['mtp'] / 1e6:.2f}M"
    )
    print(f"Kernels: {describe_active_kernels(device, dtype)}")

    if args.compile and hasattr(torch, "compile"):
        print("Compiling model with torch.compile...")
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            torch._dynamo.config.capture_scalar_outputs = True
        model = torch.compile(model)  # type: ignore[assignment]

    optimizer = unwrap_model(model).configure_optimizers(
        weight_decay=args.weight_decay,
        lr=args.lr,
        device_type=device.type,
    )
    use_scaler = device.type == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    if ckpt is not None:
        unwrap_model(model).load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if use_scaler and "scaler" in ckpt and ckpt["scaler"] is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt.get("step", 0))
        tokens_seen = int(ckpt.get("tokens_seen", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"Resumed at step {start_step} (tokens_seen={tokens_seen:,}, best_val={best_val_loss:.4f})")

    data_dir = Path(args.data_dir)
    train_ds = PretrainDataset(data_dir / "train.bin", seq_len=config.max_seq_len)
    val_ds = PretrainDataset(data_dir / "val.bin", seq_len=config.max_seq_len)
    print(f"Train samples: {len(train_ds):,} | Val samples: {len(val_ds):,} | seq_len={config.max_seq_len}")

    train_workers = 2 if device.type == "cuda" else 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=len(train_ds) >= args.batch_size,
        num_workers=train_workers,
        persistent_workers=(train_workers > 0),
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    autocast_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=dtype)
        if device.type == "cuda" and dtype != torch.float32
        else contextlib.nullcontext()
    )

    def infinite_batches():
        while True:
            for batch in train_loader:
                yield batch

    batch_iter = infinite_batches()
    metrics_path = out_dir / "metrics.jsonl"
    model.train()
    t0 = time.perf_counter()

    for step in range(start_step, args.max_steps):
        lr = get_lr(step, args.max_steps, args.lr, args.warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_total = torch.zeros((), device=device, dtype=torch.float32)
        accum_main = torch.zeros((), device=device, dtype=torch.float32)
        accum_mtp = torch.zeros((), device=device, dtype=torch.float32)
        accum_moe = torch.zeros((), device=device, dtype=torch.float32)
        step_tokens = 0

        for _ in range(args.grad_accum):
            x, y = next(batch_iter)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            step_tokens += x.numel()

            with autocast_ctx:
                _, loss, _ = model(x, targets=y, return_logits=False)
                scaled_loss = loss / args.grad_accum

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            accum_total = accum_total + loss.detach().float()
            bd = unwrap_model(model)._last_loss_tensors
            m_val = bd.get("main")
            if isinstance(m_val, torch.Tensor):
                accum_main = accum_main + m_val.float()
            mtp_val = bd.get("mtp")
            if isinstance(mtp_val, torch.Tensor):
                accum_mtp = accum_mtp + mtp_val.float()
            moe_val = bd.get("moe_aux")
            if isinstance(moe_val, torch.Tensor):
                accum_moe = accum_moe + moe_val.float()

        if args.grad_clip > 0:
            if use_scaler:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        tokens_seen += step_tokens
        cur_step = step + 1

        if cur_step % args.log_interval == 0 or cur_step == 1 or cur_step == args.max_steps:
            inv_ga = 1.0 / args.grad_accum
            tot_f = float(accum_total.item()) * inv_ga
            main_f = float(accum_main.item()) * inv_ga
            mtp_f = float(accum_mtp.item()) * inv_ga
            moe_f = float(accum_moe.item()) * inv_ga
            dt = max(1e-6, time.perf_counter() - t0)
            tps = (step_tokens * args.log_interval) / dt if cur_step > 1 else step_tokens / dt
            t0 = time.perf_counter()
            print(
                f"step {cur_step:5d}/{args.max_steps} | "
                f"loss {tot_f:.4f} (main {main_f:.4f}, mtp {mtp_f:.4f}, moe {moe_f:.3f}) | "
                f"lr {lr:.2e} | {tps:,.0f} tok/s | tokens {tokens_seen:,}"
            )
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(
                    json.dumps(
                        {
                            "step": cur_step,
                            "tokens_seen": tokens_seen,
                            "loss": tot_f,
                            "main_loss": main_f,
                            "mtp_loss": mtp_f,
                            "moe_aux": moe_f,
                            "lr": lr,
                        }
                    )
                    + "\n"
                )

        if cur_step % args.eval_interval == 0 or cur_step == args.max_steps:
            val_loss = evaluate(model, val_loader, device, autocast_ctx)
            print(f"  [eval] step {cur_step} | val_main_loss {val_loss:.4f} (best {best_val_loss:.4f})")
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps({"step": cur_step, "val_loss": val_loss}) + "\n")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                atomic_torch_save(
                    {
                        "config": config.to_dict(),
                        "model": unwrap_model(model).state_dict(),
                        "step": cur_step,
                        "tokens_seen": tokens_seen,
                        "best_val_loss": best_val_loss,
                    },
                    out_dir / "best.pt",
                )

        if cur_step % args.sample_interval == 0 or cur_step == args.max_steps:
            sample_cfg = GenerationConfig(
                max_new_tokens=48,
                temperature=0.8,
                stop_token_ids=(tokenizer.eos_id, tokenizer.im_end_id),
            )
            zh_out = generate_text(unwrap_model(model), tokenizer, "人工智能是", device, sample_cfg)
            en_out = generate_text(
                unwrap_model(model), tokenizer, "Artificial intelligence is", device, sample_cfg
            )
            print(f"  [sample ZH] 人工智能是{zh_out}")
            print(f"  [sample EN] Artificial intelligence is{en_out}")

        if cur_step % args.save_interval == 0 or cur_step == args.max_steps:
            atomic_torch_save(
                {
                    "config": config.to_dict(),
                    "model": unwrap_model(model).state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict() if use_scaler else None,
                    "step": cur_step,
                    "tokens_seen": tokens_seen,
                    "best_val_loss": best_val_loss,
                },
                out_dir / "latest.pt",
            )

    print(f"Pretraining finished at step {args.max_steps}! Best val_loss={best_val_loss:.4f}")


if __name__ == "__main__":
    main()
