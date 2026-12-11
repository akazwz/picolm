"""Stream open bilingual (Chinese + English) datasets from HuggingFace without login.

Datasets used (all open, Parquet/JSON-native, streamable):
  - Pretrain EN: HuggingFaceFW/fineweb-edu (subset: sample-10BT)
  - Pretrain ZH: opencsg/chinese-fineweb-edu
  - SFT EN:      HuggingFaceH4/ultrachat_200k (split: train_sft)
  - SFT ZH:      BelleGroup/train_0.5M_CN (split: train)

By default, SFT preparation enables `--casual-chat` filtering to drop heavy code blocks,
URLs, HTML/markdown tables, and overly long essays so a small (~45M) model focuses on
fluent, natural bilingual conversation.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from datasets import load_dataset
from tqdm import tqdm

_NON_CHAT_MARKERS = (
    "```",
    "http://",
    "https://",
    "|---",
    "| ---",
    "<div",
    "<html",
    "<table",
    "<script",
    '{"',
)

IDENTITY_DIALOGUES: list[list[dict[str, str]]] = [
    [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好呀！今天过得怎么样？"},
    ],
    [
        {"role": "user", "content": "你好，请介绍一下你自己。"},
        {
            "role": "assistant",
            "content": "你好！我是 picolm，一个从零训练的中英双语闲聊小模型，可以陪你用中文或英文聊聊天、回答一些日常小问题。",
        },
    ],
    [
        {"role": "user", "content": "你是谁？"},
        {
            "role": "assistant",
            "content": "我是 picolm，一个轻量级的中英双语小语言模型，很高兴认识你！",
        },
    ],
    [
        {"role": "user", "content": "早上好！"},
        {"role": "assistant", "content": "早上好！祝你今天精力充沛，一切顺利！"},
    ],
    [
        {"role": "user", "content": "晚安"},
        {"role": "assistant", "content": "晚安，祝你做个好梦！"},
    ],
    [
        {"role": "user", "content": "今天心情怎么样？"},
        {"role": "assistant", "content": "我今天状态很不错！你呢，有什么开心或者想吐槽的事吗？"},
    ],
    [
        {"role": "user", "content": "你会说英语吗？"},
        {
            "role": "assistant",
            "content": "会的！我可以同时用中文和英文聊天。Yes, I can chat in both Chinese and English!",
        },
    ],
    [
        {"role": "user", "content": "给我讲个有趣的小知识吧。"},
        {
            "role": "assistant",
            "content": "你知道吗？章鱼有三颗心脏，而且它们的血液是蓝色的，因为里面含铜而不是铁！",
        },
    ],
    [
        {"role": "user", "content": "Hello!"},
        {"role": "assistant", "content": "Hello! How is your day going?"},
    ],
    [
        {"role": "user", "content": "Hi, how are you?"},
        {"role": "assistant", "content": "I'm doing great, thanks for asking! How about you?"},
    ],
    [
        {"role": "user", "content": "Who are you?"},
        {
            "role": "assistant",
            "content": "I am picolm, a small bilingual language model trained from scratch for casual Chinese and English chat.",
        },
    ],
    [
        {"role": "user", "content": "What can you do?"},
        {
            "role": "assistant",
            "content": "I can have casual conversations with you in English and Chinese and answer simple everyday questions.",
        },
    ],
    [
        {"role": "user", "content": "Can you speak Chinese?"},
        {"role": "assistant", "content": "当然可以！我支持中文和英文双语对话。"},
    ],
    [
        {"role": "user", "content": "Tell me a fun fact."},
        {
            "role": "assistant",
            "content": "Honey never really spoils! Archaeologists have found pots of honey in ancient tombs that are still edible.",
        },
    ],
    [
        {"role": "user", "content": "Good night!"},
        {"role": "assistant", "content": "Good night! Sleep well and talk to you next time."},
    ],
    [
        {"role": "user", "content": "Thank you!"},
        {"role": "assistant", "content": "You're welcome! Let me know if you want to chat more."},
    ],
]


def is_casual_chat_text(text: str, min_chars: int = 2, max_chars: int = 380) -> bool:
    """Return True if text is concise and free of heavy code/HTML/URL/table artifacts."""
    cleaned = text.strip()
    if len(cleaned) < min_chars or len(cleaned) > max_chars:
        return False
    lowered = cleaned.lower()
    return not any(marker in lowered for marker in _NON_CHAT_MARKERS)


def _extract_text(row: dict[str, Any]) -> str:
    for key in ("text", "content", "article"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def prepare_pretrain(
    out_path: Path,
    target_mb: float,
    zh_ratio: float,
    min_chars: int = 80,
    max_chars: int = 8000,
    seed: int = 42,
) -> None:
    target_bytes = int(target_mb * 1024 * 1024)
    rng = random.Random(seed)

    print("Opening streaming pretrain datasets (EN: fineweb-edu, ZH: chinese-fineweb-edu)...")
    ds_en = iter(
        load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name="sample-10BT",
            split="train",
            streaming=True,
        )
    )
    ds_zh = iter(
        load_dataset(
            "opencsg/chinese-fineweb-edu",
            split="train",
            streaming=True,
        )
    )

    written_bytes = 0
    zh_docs = 0
    en_docs = 0
    zh_exhausted = False
    en_exhausted = False

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pbar = tqdm(total=target_bytes, unit="B", unit_scale=True, desc="Pretrain text")

    with open(out_path, "w", encoding="utf-8") as f:
        while written_bytes < target_bytes and not (zh_exhausted and en_exhausted):
            pick_zh = (rng.random() < zh_ratio and not zh_exhausted) or en_exhausted
            try:
                row = next(ds_zh if pick_zh else ds_en)
            except StopIteration:
                if pick_zh:
                    zh_exhausted = True
                else:
                    en_exhausted = True
                continue

            text = _extract_text(row)
            if len(text) < min_chars:
                continue
            if len(text) > max_chars:
                text = text[:max_chars]

            line = json.dumps({"text": text}, ensure_ascii=False) + "\n"
            f.write(line)
            n_bytes = len(text.encode("utf-8"))
            written_bytes += n_bytes
            pbar.update(n_bytes)
            if pick_zh:
                zh_docs += 1
            else:
                en_docs += 1

    pbar.close()
    print(
        f"Saved pretrain data to {out_path}: "
        f"{zh_docs + en_docs:,} docs (ZH: {zh_docs:,}, EN: {en_docs:,}, "
        f"{written_bytes / (1024 * 1024):.1f} MB text)"
    )


def _clean_messages(messages: Any) -> list[dict[str, str]] | None:
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    cleaned: list[dict[str, str]] = []
    for m in messages:
        if not isinstance(m, dict):
            return None
        role = str(m.get("role", "")).strip().lower()
        content = str(m.get("content", "")).strip()
        if role not in ("system", "user", "assistant") or not content:
            continue
        cleaned.append({"role": role, "content": content})
    has_user = any(m["role"] == "user" for m in cleaned)
    has_assistant = any(m["role"] == "assistant" for m in cleaned)
    return cleaned if (has_user and has_assistant) else None


def _passes_sft_filter(
    msgs: list[dict[str, str]],
    casual_chat: bool,
    max_user_chars: int,
    max_assistant_chars: int,
) -> bool:
    for m in msgs:
        role = m["role"]
        content = m["content"]
        if casual_chat:
            if role == "assistant":
                if not is_casual_chat_text(content, min_chars=4, max_chars=max_assistant_chars):
                    return False
            else:
                if not is_casual_chat_text(content, min_chars=2, max_chars=max_user_chars):
                    return False
        else:
            if len(content) > 2000:
                return False
    return True


def prepare_sft(
    out_path: Path,
    target_samples: int,
    zh_ratio: float,
    casual_chat: bool = True,
    max_user_chars: int = 260,
    max_assistant_chars: int = 380,
    seed: int = 42,
) -> None:
    rng = random.Random(seed)
    print(
        f"Opening streaming SFT datasets (EN: ultrachat_200k, ZH: BelleGroup/train_0.5M_CN) "
        f"[casual_chat={casual_chat}, user<={max_user_chars}, assistant<={max_assistant_chars}]..."
    )
    ds_en = iter(load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True))
    ds_zh = iter(load_dataset("BelleGroup/train_0.5M_CN", split="train", streaming=True))

    records: list[list[dict[str, str]]] = []
    # Inject built-in bilingual casual identity & greeting dialogues
    for _ in range(8):
        records.extend(IDENTITY_DIALOGUES)

    zh_count = 0
    en_count = 0
    zh_exhausted = False
    en_exhausted = False

    pbar = tqdm(total=target_samples, desc="SFT dialogues")
    while (zh_count + en_count) < target_samples and not (zh_exhausted and en_exhausted):
        pick_zh = (rng.random() < zh_ratio and not zh_exhausted) or en_exhausted
        try:
            row = next(ds_zh if pick_zh else ds_en)
        except StopIteration:
            if pick_zh:
                zh_exhausted = True
            else:
                en_exhausted = True
            continue

        if pick_zh:
            inst = str(row.get("instruction", "")).strip()
            inp = str(row.get("input", "")).strip()
            out = str(row.get("output", "")).strip()
            if not inst or not out:
                continue
            user_text = f"{inst}\n{inp}".strip() if inp else inst
            msgs = [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": out},
            ]
            if not _passes_sft_filter(msgs, casual_chat, max_user_chars, max_assistant_chars):
                continue
            records.append(msgs)
            zh_count += 1
            pbar.update(1)
        else:
            msgs = _clean_messages(row.get("messages"))
            if msgs is None:
                continue
            # Keep up to 2 turns (4 messages) so small models fit cleanly in max_seq_len
            msgs = msgs[:4]
            if not _passes_sft_filter(msgs, casual_chat, max_user_chars, max_assistant_chars):
                continue
            records.append(msgs)
            en_count += 1
            pbar.update(1)

    pbar.close()
    rng.shuffle(records)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for msgs in records:
            f.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")

    print(
        f"Saved SFT data to {out_path}: {len(records):,} dialogues "
        f"(ZH: {zh_count:,}, EN: {en_count:,}, Identity: {len(IDENTITY_DIALOGUES) * 8})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream bilingual pretrain & SFT datasets.")
    parser.add_argument("--out-dir", type=str, default="data/bilingual")
    parser.add_argument("--pretrain-mb", type=float, default=250.0, help="Target pretrain UTF-8 MB")
    parser.add_argument("--sft-samples", type=int, default=60000, help="Target SFT dialogue count")
    parser.add_argument("--zh-ratio", type=float, default=0.5, help="Chinese data proportion (0..1)")
    parser.add_argument(
        "--no-casual-chat",
        action="store_true",
        help="Disable concise casual-chat SFT filtering (allow long essays/code)",
    )
    parser.add_argument("--max-user-chars", type=int, default=260)
    parser.add_argument("--max-assistant-chars", type=int, default=380)
    parser.add_argument("--skip-pretrain", action="store_true")
    parser.add_argument("--skip-sft", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if not args.skip_pretrain:
        prepare_pretrain(
            out_dir / "pretrain.jsonl",
            target_mb=args.pretrain_mb,
            zh_ratio=args.zh_ratio,
            seed=args.seed,
        )
    if not args.skip_sft:
        prepare_sft(
            out_dir / "sft.jsonl",
            target_samples=args.sft_samples,
            zh_ratio=args.zh_ratio,
            casual_chat=not args.no_casual_chat,
            max_user_chars=args.max_user_chars,
            max_assistant_chars=args.max_assistant_chars,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
