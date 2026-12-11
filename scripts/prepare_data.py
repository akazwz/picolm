"""Stream open bilingual (Chinese + English) datasets from HuggingFace without login.

Datasets used (all open, Parquet/JSON-native, streamable):
  - Pretrain EN: HuggingFaceFW/fineweb-edu (subset: sample-10BT)
  - Pretrain ZH: opencsg/chinese-fineweb-edu
  - SFT EN:      HuggingFaceTB/smol-smoltalk (split: train)
  - SFT ZH:      shibing624/alpaca-zh (split: train) + Mxode/Chinese-Instruct (split: train)

By default, SFT preparation enables `--casual-chat` filtering to drop heavy code blocks,
URLs, HTML/markdown tables, long essays, and stiff AI refusal / missing-context boilerplate
so small/medium models focus on natural, on-topic bilingual conversation.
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

_BOILERPLATE_PHRASES = (
    "作为一个语言模型",
    "作为人工智能",
    "作为ai",
    "无法为您提供实时",
    "以上文章",
    "上述文章",
    "提供的文章",
    "提供的文本",
    "根据文章",
    "as an ai",
    "as a language model",
    "don't have access to",
    "do not have access to",
    "the article",
    "provided text",
    "above text",
    "the passage",
    "you are referring to",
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
            "content": "你好！我是 picolm，一个从零训练的中英双语闲聊小模型，可以陪你用中文或英文聊聊天、回答日常小问题。",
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
        {"role": "user", "content": "你叫什么名字？"},
        {"role": "assistant", "content": "我叫 picolm，很高兴和你聊天！"},
    ],
    [
        {"role": "user", "content": "早上好！"},
        {"role": "assistant", "content": "早上好！祝你今天精力充沛，一切顺利！"},
    ],
    [
        {"role": "user", "content": "晚上好"},
        {"role": "assistant", "content": "晚上好！今天忙了一天辛苦了，想聊点什么放松一下吗？"},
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
        {"role": "user", "content": "今天天气真好，适合做什么？"},
        {
            "role": "assistant",
            "content": "好天气最适合出门走走啦！可以去公园散步、骑骑车、晒晒太阳，或者找家喜欢的咖啡馆坐一会儿。",
        },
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
        {"role": "user", "content": "谢谢你！"},
        {"role": "assistant", "content": "不客气！随时欢迎再来找我聊天。"},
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
        {"role": "user", "content": "Hello! Who are you?"},
        {
            "role": "assistant",
            "content": "Hi there! I'm picolm, a lightweight bilingual chat model trained from scratch. Nice to meet you!",
        },
    ],
    [
        {"role": "user", "content": "What is your name?"},
        {"role": "assistant", "content": "My name is picolm. It's nice to chat with you!"},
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
        {"role": "user", "content": "Good morning!"},
        {"role": "assistant", "content": "Good morning! Hope you have a wonderful and productive day ahead."},
    ],
    [
        {"role": "user", "content": "Good night!"},
        {"role": "assistant", "content": "Good night! Sleep well and talk to you next time."},
    ],
    [
        {"role": "user", "content": "Thank you!"},
        {"role": "assistant", "content": "You're welcome! Let me know anytime you want to chat."},
    ],
    [
        {"role": "user", "content": "Bye!"},
        {"role": "assistant", "content": "Bye! Take care and see you next time!"},
    ],
]


def is_casual_chat_text(text: str, min_chars: int = 2, max_chars: int = 750) -> bool:
    """Return True if text is concise and free of code/HTML/URL/table & refusal boilerplate."""
    cleaned = text.strip()
    if len(cleaned) < min_chars or len(cleaned) > max_chars:
        return False
    lowered = cleaned.lower()
    if any(marker in lowered for marker in _NON_CHAT_MARKERS):
        return False
    if any(phrase in lowered for phrase in _BOILERPLATE_PHRASES):
        return False
    return True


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


def _iter_zh_sft_sources():
    """Yield clean Chinese (user, assistant) pairs from alpaca-zh first, then Mxode/Chinese-Instruct."""
    ds_alpaca = load_dataset("shibing624/alpaca-zh", split="train", streaming=True)
    for row in ds_alpaca:
        inst = str(row.get("instruction", "")).strip()
        inp = str(row.get("input", "")).strip()
        out = str(row.get("output", "")).strip()
        if inst and out:
            yield (f"{inst}\n{inp}".strip() if inp else inst), out

    ds_mxode = load_dataset("Mxode/Chinese-Instruct", split="train", streaming=True)
    for row in ds_mxode:
        prompt = str(row.get("prompt", "")).strip()
        resp = str(row.get("response", "")).strip()
        if prompt and resp:
            yield prompt, resp


def prepare_sft(
    out_path: Path,
    target_samples: int,
    zh_ratio: float,
    casual_chat: bool = True,
    max_user_chars: int = 400,
    max_assistant_chars: int = 750,
    seed: int = 42,
) -> None:
    rng = random.Random(seed)
    print(
        f"Opening streaming SFT datasets (EN: smol-smoltalk, ZH: alpaca-zh + Mxode/Chinese-Instruct) "
        f"[casual_chat={casual_chat}, user<={max_user_chars}, assistant<={max_assistant_chars}]..."
    )
    ds_en = iter(load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True))
    ds_zh = iter(_iter_zh_sft_sources())

    records: list[list[dict[str, str]]] = []
    # Mix ~1% clean bilingual casual identity & greeting dialogues so greetings are rock-solid
    identity_reps = max(8, target_samples // (100 * len(IDENTITY_DIALOGUES)))
    for _ in range(identity_reps):
        records.extend(IDENTITY_DIALOGUES)

    zh_count = 0
    en_count = 0
    zh_exhausted = False
    en_exhausted = False

    pbar = tqdm(total=target_samples, desc="SFT dialogues")
    while (zh_count + en_count) < target_samples and not (zh_exhausted and en_exhausted):
        pick_zh = (rng.random() < zh_ratio and not zh_exhausted) or en_exhausted
        try:
            if pick_zh:
                user_text, out = next(ds_zh)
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
                row = next(ds_en)
                msgs = _clean_messages(row.get("messages"))
                if msgs is None:
                    continue
                # Drop verbose system prompts and keep up to 2 turns (4 messages)
                msgs = [m for m in msgs if m["role"] != "system"][:4]
                if len(msgs) < 2 or msgs[0]["role"] != "user":
                    continue
                if not _passes_sft_filter(msgs, casual_chat, max_user_chars, max_assistant_chars):
                    continue
                records.append(msgs)
                en_count += 1
                pbar.update(1)
        except StopIteration:
            if pick_zh:
                zh_exhausted = True
            else:
                en_exhausted = True
            continue

    pbar.close()
    rng.shuffle(records)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for msgs in records:
            f.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")

    print(
        f"Saved SFT data to {out_path}: {len(records):,} dialogues "
        f"(ZH: {zh_count:,}, EN: {en_count:,}, Identity: {len(IDENTITY_DIALOGUES) * identity_reps})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream bilingual pretrain & SFT datasets.")
    parser.add_argument("--out-dir", type=str, default="data/bilingual")
    parser.add_argument("--pretrain-mb", type=float, default=1200.0, help="Target pretrain UTF-8 MB")
    parser.add_argument("--sft-samples", type=int, default=100000, help="Target SFT dialogue count")
    parser.add_argument("--zh-ratio", type=float, default=0.5, help="Chinese data proportion (0..1)")
    parser.add_argument(
        "--no-casual-chat",
        action="store_true",
        help="Disable concise casual-chat SFT filtering (allow long essays/code)",
    )
    parser.add_argument("--max-user-chars", type=int, default=400)
    parser.add_argument("--max-assistant-chars", type=int, default=750)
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
