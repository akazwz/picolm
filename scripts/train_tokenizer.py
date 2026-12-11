"""Train a Byte-Level BPE bilingual (Chinese + English) tokenizer from JSONL files."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path

from picolm.tokenizer import BilingualTokenizer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def iter_jsonl_texts(paths: list[str], max_docs: int | None = None) -> Iterator[str]:
    count = 0
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "text" in obj and isinstance(obj["text"], str):
                    yield obj["text"]
                    count += 1
                elif "messages" in obj and isinstance(obj["messages"], list):
                    joined = "\n".join(
                        str(m.get("content", "")) for m in obj["messages"] if isinstance(m, dict)
                    )
                    if joined.strip():
                        yield joined
                        count += 1
                if max_docs is not None and count >= max_docs:
                    return


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Byte-Level BPE bilingual tokenizer.")
    parser.add_argument("--input", type=str, nargs="+", required=True, help="Input JSONL file(s)")
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--max-docs", type=int, default=None, help="Optional cap on training docs")
    parser.add_argument("--out", type=str, default="data/tokenizer.json")
    args = parser.parse_args()

    print(f"Training Byte-Level BPE tokenizer (vocab_size={args.vocab_size}) on {args.input}...")
    tok = BilingualTokenizer.train(
        iter_jsonl_texts(args.input, max_docs=args.max_docs),
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        save_path=args.out,
    )
    print(f"Saved tokenizer to {Path(args.out)} (actual vocab_size={tok.vocab_size})")

    # Bilingual round-trip sanity check
    samples = [
        "你好，世界！我正在从零训练一个中英双语小模型 picolm。",
        "Hello, world! I am training picolm, a bilingual small language model from scratch.",
    ]
    for s in samples:
        ids = tok.encode(s)
        decoded = tok.decode(ids, skip_special_tokens=True)
        ratio = len(s.encode("utf-8")) / max(1, len(ids))
        print(f"  Text ({len(s)} chars -> {len(ids)} tokens, {ratio:.2f} bytes/tok): {s}")
        assert decoded == s, f"Round-trip mismatch: {decoded!r} != {s!r}"
    print("Round-trip sanity check passed!")


if __name__ == "__main__":
    main()
