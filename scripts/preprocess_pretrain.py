"""Encode pretrain JSONL text into compact uint16 binary files (train.bin / val.bin)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from picolm.tokenizer import BilingualTokenizer


def preprocess_pretrain(
    input_path: str | Path,
    tokenizer_path: str | Path,
    out_dir: str | Path,
    val_ratio: float = 0.02,
    flush_tokens: int = 2_000_000,
) -> dict[str, int]:
    tok = BilingualTokenizer.load(tokenizer_path)
    if tok.vocab_size > 65535:
        raise ValueError(f"vocab_size ({tok.vocab_size}) exceeds uint16 max (65535)")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_bin = out / "train.bin"
    val_bin = out / "val.bin"

    # Count total lines for deterministic val split (last val_docs go to val.bin)
    with open(input_path, encoding="utf-8") as f:
        total_docs = sum(1 for line in f if line.strip())
    val_docs = max(1, int(total_docs * val_ratio))
    train_docs = max(1, total_docs - val_docs)

    train_buf: list[int] = []
    val_buf: list[int] = []
    train_tokens = 0
    val_tokens = 0

    with (
        open(input_path, encoding="utf-8") as fin,
        open(train_bin, "wb") as f_train,
        open(val_bin, "wb") as f_val,
    ):
        doc_idx = 0
        for line in tqdm(fin, total=total_docs, desc="Tokenizing pretrain"):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = obj.get("text", "")
            if not isinstance(text, str) or not text.strip():
                continue

            ids = tok.encode(text)
            ids.append(tok.eos_id)

            if doc_idx < train_docs:
                train_buf.extend(ids)
                if len(train_buf) >= flush_tokens:
                    np.asarray(train_buf, dtype=np.uint16).tofile(f_train)
                    train_tokens += len(train_buf)
                    train_buf.clear()
            else:
                val_buf.extend(ids)
                if len(val_buf) >= flush_tokens:
                    np.asarray(val_buf, dtype=np.uint16).tofile(f_val)
                    val_tokens += len(val_buf)
                    val_buf.clear()
            doc_idx += 1

        if train_buf:
            np.asarray(train_buf, dtype=np.uint16).tofile(f_train)
            train_tokens += len(train_buf)
        if val_buf:
            np.asarray(val_buf, dtype=np.uint16).tofile(f_val)
            val_tokens += len(val_buf)

    meta = {
        "vocab_size": tok.vocab_size,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "total_docs": doc_idx,
        "dtype": "uint16",
    }
    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        f"Preprocessed {doc_idx:,} docs -> "
        f"train: {train_tokens:,} tokens ({train_bin}), "
        f"val: {val_tokens:,} tokens ({val_bin})"
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode pretrain JSONL to uint16 train.bin/val.bin.")
    parser.add_argument("--input", type=str, required=True, help="Input pretrain.jsonl")
    parser.add_argument("--tokenizer", type=str, required=True, help="Path to tokenizer.json")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for .bin files")
    parser.add_argument("--val-ratio", type=float, default=0.02)
    args = parser.parse_args()

    preprocess_pretrain(args.input, args.tokenizer, args.out_dir, val_ratio=args.val_ratio)


if __name__ == "__main__":
    main()
