# picolm — 从零手写前沿架构的中英双语闲聊小模型

**picolm** (`akazwz/picolm`) 是一个用 **纯 PyTorch** 从零搭建、零黑盒训练框架的教学与实战项目。它用几百行清晰可读的代码浓缩了 **2026 最前沿开源权重模型（如 Qwen3.5 / Qwen4 / DeepSeek 系列）** 的核心架构，带你从随机权重出发，在单张 Colab GPU 上亲手炼出一个能顺畅中英文日常闲聊的袖珍语言模型。

---

## 1. 前沿架构全景与源码导航

所有核心架构都浓缩在干净可读的 [`picolm/model.py`](picolm/model.py) 里，直接对照源码就能看透现代大模型的 5 大关键进化：

| 前沿技术（Qwen4 / DeepSeek 同源） | 本项目对应实现 | 解决什么问题 |
| :--- | :--- | :--- |
| **3:1 混合注意力（Hybrid Attention）** | `GatedDeltaNet` + `GatedFullAttention` (`picolm/model.py`) | 每 4 层 = 3 层 **Gated DeltaNet**（跨块并行 WY 分解训练 `chunk_size=64`，推理 $O(1)$ 固定大小状态矩阵）+ 1 层 **门控全注意力**（精准全局检索） |
| **QK-Norm + 注意力输出门控** | `GatedFullAttention` (`picolm/model.py`) | Q/K 进点积前先做 RMSNorm 防止梯度发散；输出前乘 Sigmoid 门控消除 Attention Sink |
| **稀疏 MoE + 共享专家 + 无辅助损失均衡** | `SparseMoE` (`picolm/model.py`) | 每层 8 个路由专家（Top-2 激活，零循环批量 `torch.bmm` 训练 + 零同步 `einsum` 解码）+ 1 个常驻共享专家，动态 bias 负载均衡 |
| **Engram N-gram 条件记忆查表** | `EngramModule` (`picolm/model.py`) | 在浅层对 2-gram / 3-gram 做确定性哈希查表 + 上下文门控融合，把常见词组记忆卸载到 $O(1)$ 查表 |
| **MTP（Multi-Token Prediction）** | `MTPHead` (`picolm/model.py`) | 训练时同时预测 `t+1` 与 `t+2`，提供更密集的监督信号并提升样本效率 |

完整炼丹流程对应 4 个核心环节：
1. **分词器（Tokenizer）**：[`picolm/tokenizer.py`](picolm/tokenizer.py) — Byte-Level BPE（中英无 `<unk>`，ChatML 逐段拼接保证精确 Mask）
2. **预训练（Pre-training）**：[`scripts/train_pretrain.py`](scripts/train_pretrain.py) — Next-Token + MTP 预测，学会“说中英文人话”
3. **监督微调（SFT）**：[`scripts/train_sft.py`](scripts/train_sft.py) — 过滤长作文/代码，留干净简短中英对话，仅对 Assistant 回复与 `<|im_end|>` 算 Loss
4. **流式推理（Inference）**：[`picolm/generate.py`](picolm/generate.py) + [`scripts/chat.py`](scripts/chat.py) — 统一 `ModelCache`（DeltaNet $O(1)$ 状态 + 25% KV Cache + Engram 历史窗）

---

## 2. 四档模型预设与 Colab 算力预算

| 预设 (`--preset`) | 架构类型 | 总参数量 | 单次激活参数 | 推荐用途 | Colab 预估消耗（L4 / A100） |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `tiny` | picolm (Hybrid) | ~2.0M | ~1.4M | 本地 CPU 几秒冒烟测试、调试代码 | 0 积分（本地 CPU 跑） |
| `small` | picolm (Hybrid) | ~45M | ~22M | 快速端到端验证、轻量闲聊 | 约 10～30 积分 |
| `medium` ⭐ | picolm (Hybrid) | ~161M | ~74M | **v2 主力推荐**（1.2GB 语料 + 10万条干净中英对话），语义相关度与流畅度显著跃升 | 约 30～100 积分 |
| `small-dense` | 经典 Dense | ~24M | ~24M | 传统全注意力 + Dense SwiGLU 对照组，用于 A/B 对比 | 约 30～60 积分 |

---

## 3. 本地 CPU 快速跑通全流程（无需显卡、无需联网，30 秒验证）

### 安装本地环境（推荐 `uv`，只装轻量 CPU 版 PyTorch）
```bash
uv venv .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python tokenizers datasets numpy tqdm pytest
uv pip install --python .venv/bin/python --no-deps -e .
```

### 运行自动化单元测试（验证 DeltaNet 分块与递归数值一致、全模型缓存一致、闲聊过滤器、全流程 Loss 下降）
```bash
.venv/bin/pytest tests/test_smoke.py -v
```

### 手动体验完整 6 步炼丹闭环（离线玩具语料）
```bash
# 1. 生成本地中英双语微型语料
.venv/bin/python scripts/make_toy_data.py --out-dir data/toy

# 2. 训练 Byte-Level BPE 双语分词器
.venv/bin/python scripts/train_tokenizer.py \
    --input data/toy/pretrain.jsonl data/toy/sft.jsonl \
    --vocab-size 2048 \
    --out data/toy/tokenizer.json

# 3. 编码预训练语料为紧凑 uint16 二进制分片
.venv/bin/python scripts/preprocess_pretrain.py \
    --input data/toy/pretrain.jsonl \
    --tokenizer data/toy/tokenizer.json \
    --out-dir data/toy/bin

# 4. 预训练 tiny 模型（支持 --resume auto 断点续训）
.venv/bin/python scripts/train_pretrain.py \
    --data-dir data/toy/bin \
    --tokenizer data/toy/tokenizer.json \
    --out-dir runs/toy_pretrain \
    --preset tiny \
    --batch-size 4 --grad-accum 2 --max-steps 40 \
    --eval-interval 20 --save-interval 20 --sample-interval 20 --resume auto

# 5. SFT 对话微调
.venv/bin/python scripts/train_sft.py \
    --sft-data data/toy/sft.jsonl \
    --tokenizer data/toy/tokenizer.json \
    --init-from runs/toy_pretrain/best.pt \
    --out-dir runs/toy_sft \
    --batch-size 4 --grad-accum 2 --max-steps 40 \
    --eval-interval 20 --save-interval 20 --sample-interval 20 --resume auto

# 6. 本地纯 CPU 终端流式对话
.venv/bin/python scripts/chat.py \
    --checkpoint runs/toy_sft/best.pt \
    --tokenizer data/toy/tokenizer.json
```

---

## 4. Google Colab GPU 实战训练

直接将 [`colab_train.ipynb`](colab_train.ipynb) 上传到 Google Colab，选择 **A100 / L4** 运行时，按单元格顺序执行即可：
1. **自动挂载 Google Drive**：所有 `latest.pt` / `best.pt` / `metrics.jsonl` 均以原子写入方式存到 Drive (`/content/drive/MyDrive/picolm_runs/medium`)，断连重跑即自动 `--resume auto` 续训。
2. **高速本机盘读数据**：通过 [`scripts/prepare_data.py`](scripts/prepare_data.py) 从 HuggingFace 免费流式拉取（预训练：英文 `FineWeb-Edu` + 中文 `chinese-fineweb-edu`；对话微调：英文 `HuggingFaceTB/smol-smoltalk` + 中文 `shibing624/alpaca-zh` & `Mxode/Chinese-Instruct`），默认开启流畅闲聊与拒答套话过滤，存于 Colab 本机 SSD `/content/data`。
3. **把训好的模型下回本地 CPU 聊**：Notebook 最后一步会导出精简权重（`medium` 约 315MB / `small` 约 98MB）+ `tokenizer.json` 到你的 Drive，下载回本地后运行：
   ```bash
   PYTHONUTF8=1 .venv/bin/python scripts/chat.py --checkpoint model_fp16.pt --tokenizer tokenizer.json
   ```

## License

MIT License — see [LICENSE](LICENSE).
