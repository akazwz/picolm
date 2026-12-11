"""Generate offline bilingual (Chinese + English) toy datasets for instant local testing."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ZH_PRETRAIN_TEMPLATES = [
    "人工智能是计算机科学的重要分支，它研究如何让机器具备感知、推理、学习和自然语言交互的能力。现代大语言模型通过预测下一个词元，从海量中英文语料中习得语法结构与世界知识。",
    "在混合注意力架构中，线性注意力层能够以固定大小的循环状态记住历史信息，而周期性穿插的门控全注意力层则负责精准的全局信息检索。这种设计大幅降低了长上下文推理时的显存占用。",
    "稀疏混合专家模型把前馈网络拆分成多个独立专家和一个共享专家。每处理一个词元时，路由器只激活少数最相关的专家，从而在不显著增加计算量的前提下大幅提升模型容量。",
    "多词元预测让语言模型在训练阶段同时预测未来的多个词元。这不仅提供了更密集的监督信号，帮助模型学会提前规划句子结构，还为推理阶段的投机解码打下了基础。",
    "分词器是大语言模型理解文本的第一道桥梁。字节级 BPE 算法可以将中文、英文、标点符号和表情符号无损地切分为数字编号，永远不会出现未知词错误。",
    "监督微调教会预训练模型如何进行礼貌、清晰、有条理的对话。通过在对话模板中只对助手回复部分计算损失，模型能准确学会在何时开口回答以及何时输出结束标记停下来。",
    "今天天气晴朗，微风轻拂过公园的湖面。许多人在树荫下散步、阅读或讨论最新的深度学习技术，享受宁静而充实的周末时光。",
    "太阳系共有八大行星，地球位于距离太阳第三近的轨道上。适宜的温度、液态水和大气层共同孕育了丰富多彩的生命生态系统。",
    "Python 是深度学习领域最受欢迎的编程语言，配合 PyTorch 框架可以直观地表达矩阵乘法、自动求导与神经网络模块，同时底层由高效的 C++ 与 CUDA 内核执行计算。",
    "阅读和思考是掌握复杂技术的最佳途径。把每一个核心公式拆解成几十行干净的代码，再亲手跑通训练与测试，往往比死记硬背概念更有效。",
]

EN_PRETRAIN_TEMPLATES = [
    "Artificial intelligence enables machines to understand language, reason about problems, and assist humans across science, engineering, and everyday communication.",
    "Hybrid attention architectures combine linear-time recurrent mixers like Gated DeltaNet with periodic gated full-attention layers. This balances constant memory inference with sharp global retrieval.",
    "Sparse Mixture-of-Experts models route each token to a small subset of specialized feed-forward experts alongside an always-active shared expert, decoupling total parameter capacity from compute cost.",
    "Multi-Token Prediction trains a language model to forecast multiple future tokens at each step, improving sample efficiency and encouraging longer-horizon planning during generation.",
    "Byte-level BPE tokenization encodes Chinese, English, code, and punctuation cleanly into integer IDs without out-of-vocabulary errors, making bilingual modeling straightforward.",
    "Supervised fine-tuning transforms a raw next-token predictor into a helpful assistant by masking out prompt tokens from the loss and supervising only the assistant response and stop token.",
    "The morning sun rose over the quiet valley as engineers tested their new neural network on a laptop CPU before launching a longer training run on cloud GPUs.",
    "Earth orbits the Sun once every year, while the Moon orbits Earth roughly once a month, creating ocean tides and rhythmic cycles observed since ancient times.",
    "PyTorch provides automatic differentiation, dynamic computation graphs, and fast scaled dot-product attention kernels, allowing clean and readable implementations of frontier architectures.",
    "Building a small language model from scratch is one of the best ways to understand tokenization, optimization, loss curves, caching, and sampling in practice.",
]

BILINGUAL_SFT_PAIRS = [
    (
        "你好，请介绍一下你自己。",
        "你好！我是 picolm，一个从零训练的中英双语小语言模型，支持混合注意力、稀疏专家和多词元预测。",
    ),
    (
        "Hello! Who are you?",
        "Hello! I am picolm, a bilingual small language model trained from scratch using a Qwen4-style hybrid architecture.",
    ),
    (
        "什么是大语言模型的预训练？",
        "预训练是让模型在大量纯文本上不断学习预测下一个词元的过程，帮助模型掌握语言规律和基础常识。",
    ),
    (
        "What is Supervised Fine-Tuning (SFT)?",
        "Supervised Fine-Tuning trains a pretrained model on formatted user-assistant dialogues, computing loss only on the assistant responses so it learns how to chat and when to stop.",
    ),
    (
        "为什么前沿模型要使用混合注意力架构？",
        "因为线性注意力层（如 Gated DeltaNet）只需要固定大小的推理状态，节省显存，而间隔加入的全注意力层保留了精准的全局检索能力。",
    ),
    (
        "Why do modern LLMs use Mixture-of-Experts (MoE)?",
        "MoE activates only a few experts per token plus a shared expert, allowing the model to hold much more knowledge while keeping per-token compute fast.",
    ),
    (
        "帮我用一句话鼓励正在学编程的朋友。",
        "每一行亲手跑通的代码都在让你变得更强，保持好奇心，慢慢来反而最快！",
    ),
    (
        "Can you speak both Chinese and English?",
        "Yes! I can communicate in both Chinese and English. 当然可以，我支持中英双语对话。",
    ),
    (
        "1 加 1 等于几？",
        "1 加 1 等于 2。",
    ),
    (
        "What is the capital of France?",
        "The capital of France is Paris.",
    ),
]


def build_toy_datasets(
    out_dir: str | Path,
    n_pretrain: int = 400,
    n_sft: int = 300,
    seed: int = 42,
) -> tuple[Path, Path]:
    rng = random.Random(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    pretrain_path = out / "pretrain.jsonl"
    sft_path = out / "sft.jsonl"

    with open(pretrain_path, "w", encoding="utf-8") as f:
        for i in range(n_pretrain):
            if i % 2 == 0:
                p1, p2 = rng.sample(ZH_PRETRAIN_TEMPLATES, 2)
                text = f"{p1} {p2}"
            else:
                p1, p2 = rng.sample(EN_PRETRAIN_TEMPLATES, 2)
                text = f"{p1} {p2}"
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")

    with open(sft_path, "w", encoding="utf-8") as f:
        for i in range(n_sft):
            if i % 3 == 0:
                # Multi-turn bilingual conversation
                (q1, a1), (q2, a2) = rng.sample(BILINGUAL_SFT_PAIRS, 2)
                messages = [
                    {"role": "user", "content": q1},
                    {"role": "assistant", "content": a1},
                    {"role": "user", "content": q2},
                    {"role": "assistant", "content": a2},
                ]
            else:
                q, a = rng.choice(BILINGUAL_SFT_PAIRS)
                messages = [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ]
            f.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")

    return pretrain_path, sft_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate offline bilingual toy data.")
    parser.add_argument("--out-dir", type=str, default="data/toy")
    parser.add_argument("--n-pretrain", type=int, default=400)
    parser.add_argument("--n-sft", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pretrain_path, sft_path = build_toy_datasets(
        args.out_dir, n_pretrain=args.n_pretrain, n_sft=args.n_sft, seed=args.seed
    )
    print(f"Generated toy pretrain data: {pretrain_path} ({args.n_pretrain} docs)")
    print(f"Generated toy SFT data:      {sft_path} ({args.n_sft} dialogues)")


if __name__ == "__main__":
    main()
