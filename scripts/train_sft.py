"""Supervised Fine-Tuning (SFT) script teaching picolm bilingual chat & stopping."""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

# Ensure repo root is on sys.path whether run as `python scripts/train_sft.py` or `-m scripts.train_sft`
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
from torch.utils.data import DataLoader

from picolm.config import ModelConfig
from picolm.data import SFTDataset, load_sft_records, make_sft_collate_fn
from picolm.generate import GenerationConfig, generate_reply
from picolm.kernels import describe_active_kernels
from picolm.model import PicoLM
from picolm.tokenizer import BilingualTokenizer
from scripts.train_pretrain import (
    atomic_torch_save,
    get_lr,
    resolve_device_and_dtype,
    set_seed,
    unwrap_model,
)


@torch.no_grad()
def evaluate_sft(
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
        main_l = unwrap_model(model).last_loss_breakdown.get("main", float(loss.item()))
        losses.append(main_l)
    model.train()
    return float(sum(losses) / max(1, len(losses)))


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT chat fine-tuning for picolm.")
    parser.add_argument("--sft-data", type=str, required=True, help="Path to sft.jsonl")
    parser.add_argument("--tokenizer", type=str, required=True, help="Path to tokenizer.json")
    parser.add_argument(
        "--init-from",
        type=str,
        required=True,
        help="Pretrained checkpoint (best.pt or latest.pt)",
    )
    parser.add_argument("--out-dir", type=str, required=True, help="Output SFT checkpoint dir")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=None, help="Optional hard cap on steps")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--save-interval", type=int, default=200)
    parser.add_argument("--sample-interval", type=int, default=200)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--resume", type=str, default=None, help="'auto' or SFT checkpoint path")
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

    # Check if resuming an existing SFT run
    resume_path: Path | None = None
    if args.resume == "auto":
        candidate = out_dir / "latest.pt"
        if candidate.exists():
            resume_path = candidate
    elif args.resume:
        resume_path = Path(args.resume)

    resuming_sft = resume_path is not None and resume_path.exists()
    ckpt_path = resume_path if resuming_sft else Path(args.init_from)
    assert ckpt_path is not None
    print(f"Loading checkpoint from {ckpt_path} (resuming_sft={resuming_sft})...")
    ckpt: dict[str, Any] = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = ModelConfig.from_dict(ckpt["config"])

    model = PicoLM(config).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"Kernels: {describe_active_kernels(device, dtype)}")
    if args.compile and hasattr(torch, "compile"):
        print("Compiling SFT model with torch.compile...")
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            torch._dynamo.config.capture_scalar_outputs = True
        model = torch.compile(model)  # type: ignore[assignment]

    # Load & deterministically split SFT records
    records = load_sft_records(args.sft_data)
    rng = random.Random(args.seed)
    rng.shuffle(records)
    val_count = max(1, int(len(records) * args.val_ratio))
    val_records = records[:val_count]
    train_records = records[val_count:] if len(records) > val_count else records

    train_ds = SFTDataset(train_records, tokenizer, max_seq_len=config.max_seq_len)
    val_ds = SFTDataset(val_records, tokenizer, max_seq_len=config.max_seq_len)
    print(
        f"SFT train dialogues: {len(train_ds):,} (skipped {train_ds.skipped}) | "
        f"val dialogues: {len(val_ds):,}"
    )

    collate_fn = make_sft_collate_fn(pad_id=tokenizer.pad_id, max_seq_len=config.max_seq_len)
    train_workers = 2 if device.type == "cuda" else 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=train_workers,
        persistent_workers=(train_workers > 0),
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    steps_per_epoch = max(1, len(train_loader) // max(1, args.grad_accum))
    max_steps = args.max_steps if args.max_steps is not None else steps_per_epoch * args.epochs
    max_steps = max(1, max_steps)

    optimizer = unwrap_model(model).configure_optimizers(
        weight_decay=args.weight_decay,
        lr=args.lr,
        device_type=device.type,
    )
    use_scaler = device.type == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 0
    best_val_loss = float("inf")
    if resuming_sft:
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if use_scaler and "scaler" in ckpt and ckpt["scaler"] is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt.get("step", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"Resumed SFT at step {start_step}/{max_steps} (best_val={best_val_loss:.4f})")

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

    for step in range(start_step, max_steps):
        lr = get_lr(step, max_steps, args.lr, min(args.warmup_steps, max_steps // 4))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_total = torch.zeros((), device=device, dtype=torch.float32)
        accum_main = torch.zeros((), device=device, dtype=torch.float32)
        accum_mtp = torch.zeros((), device=device, dtype=torch.float32)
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

        if args.grad_clip > 0:
            if use_scaler:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        cur_step = step + 1
        if cur_step % args.log_interval == 0 or cur_step == 1 or cur_step == max_steps:
            inv_ga = 1.0 / args.grad_accum
            tot_f = float(accum_total.item()) * inv_ga
            main_f = float(accum_main.item()) * inv_ga
            mtp_f = float(accum_mtp.item()) * inv_ga
            dt = max(1e-6, time.perf_counter() - t0)
            tps = (step_tokens * args.log_interval) / dt if cur_step > 1 else step_tokens / dt
            t0 = time.perf_counter()
            print(
                f"sft step {cur_step:5d}/{max_steps} | "
                f"loss {tot_f:.4f} (main {main_f:.4f}, mtp {mtp_f:.4f}) | "
                f"lr {lr:.2e} | {tps:,.0f} tok/s"
            )
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(
                    json.dumps(
                        {
                            "step": cur_step,
                            "loss": tot_f,
                            "main_loss": main_f,
                            "mtp_loss": mtp_f,
                            "lr": lr,
                        }
                    )
                    + "\n"
                )

        if cur_step % args.eval_interval == 0 or cur_step == max_steps:
            val_loss = evaluate_sft(model, val_loader, device, autocast_ctx)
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
                        "best_val_loss": best_val_loss,
                    },
                    out_dir / "best.pt",
                )

        if cur_step % args.sample_interval == 0 or cur_step == max_steps:
            gen_cfg = GenerationConfig(
                max_new_tokens=64,
                temperature=0.7,
                stop_token_ids=(tokenizer.eos_id, tokenizer.im_end_id),
            )
            zh_reply, _ = generate_reply(
                unwrap_model(model),
                tokenizer,
                [{"role": "user", "content": "你好，请介绍一下你自己。"}],
                device,
                gen_cfg,
            )
            en_reply, _ = generate_reply(
                unwrap_model(model),
                tokenizer,
                [{"role": "user", "content": "Hello! What can you do?"}],
                device,
                gen_cfg,
            )
            print(f"  [chat ZH] Assistant: {zh_reply}")
            print(f"  [chat EN] Assistant: {en_reply}")

        if cur_step % args.save_interval == 0 or cur_step == max_steps:
            atomic_torch_save(
                {
                    "config": config.to_dict(),
                    "model": unwrap_model(model).state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict() if use_scaler else None,
                    "step": cur_step,
                    "best_val_loss": best_val_loss,
                },
                out_dir / "latest.pt",
            )

    print(f"SFT finished at step {max_steps}! Best val_loss={best_val_loss:.4f}")


if __name__ == "__main__":
    main()
