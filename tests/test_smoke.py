"""Comprehensive smoke & mathematical exactness tests for picolm."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from picolm.config import PRESETS, ModelConfig
from picolm.data import PretrainDataset, SFTDataset, make_sft_collate_fn
from picolm.generate import GenerationConfig, generate_reply, generate_text
from picolm.kernels import describe_active_kernels
from picolm.model import PicoLM, deltanet_chunk, deltanet_recurrent
from picolm.tokenizer import BilingualTokenizer
from scripts.make_toy_data import build_toy_datasets
from scripts.prepare_data import is_casual_chat_text
from scripts.preprocess_pretrain import preprocess_pretrain


def test_presets_and_parameter_counts() -> None:
    for name in PRESETS:
        cfg = ModelConfig.from_preset(name)
        model = PicoLM(cfg)
        stats = model.count_parameters()
        assert stats["total"] > 0
        assert stats["active"] > 0
        if cfg.use_moe:
            assert stats["active"] < stats["total"]
        else:
            assert stats["active"] == stats["total"]
            assert stats["engram"] == 0
            assert stats["mtp"] == 0


def test_casual_chat_filter() -> None:
    assert is_casual_chat_text("你好呀！今天天气真不错。", min_chars=2, max_chars=260)
    assert is_casual_chat_text("Hello! How is your day going?", min_chars=2, max_chars=260)
    # Reject code blocks, URLs, markdown tables, HTML, JSON blobs, and overly long essays
    assert not is_casual_chat_text("```python\nprint('hi')\n```", min_chars=2, max_chars=260)
    assert not is_casual_chat_text("Visit https://example.com for more.", min_chars=2, max_chars=260)
    assert not is_casual_chat_text("| col1 | col2 |\n|---|---|\n| 1 | 2 |", min_chars=2, max_chars=260)
    assert not is_casual_chat_text("<div>hello</div>", min_chars=2, max_chars=260)
    assert not is_casual_chat_text('{"key": "value"}', min_chars=2, max_chars=260)
    assert not is_casual_chat_text("长" * 400, min_chars=2, max_chars=260)
    assert not is_casual_chat_text("a", min_chars=2, max_chars=260)
    # Reject stiff AI refusal & missing-article boilerplate
    assert not is_casual_chat_text("很抱歉，作为一个语言模型，我无法为您提供实时天气。", min_chars=2, max_chars=260)
    assert not is_casual_chat_text("I don't have access to the article you mentioned.", min_chars=2, max_chars=260)


def test_sparse_moe_batched_matches_tiny_exact() -> None:
    """Verify batched torch.bmm SparseMoE path matches zero-sync einsum tiny path."""
    torch.manual_seed(7)
    cfg = ModelConfig.from_preset("tiny", vocab_size=256, max_seq_len=32)
    model = PicoLM(cfg)
    model.eval()
    moe = model.layers[0].ffn
    x = torch.randn(2, 6, cfg.d_model)  # 12 tokens -> triggers batched bmm path

    with torch.no_grad():
        out_batched, _ = moe(x)
        # Run token-by-token (n_tokens=1 -> triggers tiny einsum path)
        out_tiny_parts = []
        for b in range(x.size(0)):
            tok_parts = []
            for t in range(x.size(1)):
                o_t, _ = moe(x[b : b + 1, t : t + 1])
                tok_parts.append(o_t)
            out_tiny_parts.append(torch.cat(tok_parts, dim=1))
        out_tiny = torch.cat(out_tiny_parts, dim=0)

    assert torch.allclose(out_batched, out_tiny, atol=1e-4, rtol=1e-4), (
        f"SparseMoE bmm vs einsum max diff: {(out_batched - out_tiny).abs().max().item()}"
    )


def test_legacy_moe_checkpoint_loads_if_present() -> None:
    """Verify v1 ModuleList SparseMoE checkpoint loads transparently into stacked 3D SparseMoE."""
    legacy_path = Path("runs/small_v1/model_fp16.pt")
    if not legacy_path.exists():
        pytest.skip("runs/small_v1/model_fp16.pt not present")
    ckpt = torch.load(legacy_path, map_location="cpu", weights_only=False)
    model = PicoLM(ModelConfig.from_dict(ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.eval()
    with torch.no_grad():
        logits, _, _ = model(torch.randint(4, 100, (1, 8)))
    assert logits.shape == (1, 8, model.config.vocab_size) and torch.isfinite(logits).all()


def test_tokenizer_bilingual_and_chat_mask(tmp_path: Path) -> None:
    corpus = [
        "你好，世界！这是一个中英双语闲聊小模型 picolm。",
        "Hello, world! This is picolm, a bilingual small language model. 🚀",
        "混合注意力包含 Gated DeltaNet 和门控全注意力。",
        "Sparse MoE activates 2 routed experts plus 1 shared expert.",
    ] * 20

    tok_path = tmp_path / "tokenizer.json"
    tok = BilingualTokenizer.train(corpus, vocab_size=512, min_frequency=1, save_path=tok_path)
    tok2 = BilingualTokenizer.load(tok_path)
    assert tok2.vocab_size == tok.vocab_size

    for text in corpus[:4]:
        ids = tok2.encode(text)
        assert tok2.decode(ids, skip_special_tokens=True) == text

    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "你好！测试 <|im_end|> 字符"},
        {"role": "assistant", "content": "你好！我是助手。"},
        {"role": "user", "content": "Hello!"},
        {"role": "assistant", "content": "Hi there!"},
    ]
    ids, mask = tok2.encode_chat_messages(messages, add_generation_prompt=False)
    assert len(ids) == len(mask)

    im_end_positions = [i for i, tid in enumerate(ids) if tid == tok2.im_end_id]
    assert len(im_end_positions) == 5
    assert [mask[p] for p in im_end_positions] == [0, 0, 1, 0, 1]

    supervised_content_ids = [
        tid for tid, m in zip(ids, mask) if m == 1 and tid != tok2.im_end_id
    ]
    assert tok2.decode(supervised_content_ids, skip_special_tokens=True) == "你好！我是助手。Hi there!"


def test_deltanet_chunkwise_matches_recurrent_exact() -> None:
    """Verify exact mathematical equivalence between chunkwise WY and step-by-step recurrence."""
    torch.manual_seed(0)
    b, h, c, d_h = 2, 4, 16, 16
    q = F.normalize(torch.randn(b, h, c, d_h), p=2, dim=-1)
    k = F.normalize(torch.randn(b, h, c, d_h), p=2, dim=-1)
    v = torch.randn(b, h, c, d_h)
    log_alpha = F.logsigmoid(torch.randn(b, h, c) + 1.5)
    beta = torch.sigmoid(torch.randn(b, h, c))
    s0 = torch.randn(b, h, d_h, d_h) * 0.2

    o_chunk, s_chunk = deltanet_chunk(q, k, v, log_alpha, beta, s0.clone())
    o_rec, s_rec = deltanet_recurrent(q, k, v, log_alpha, beta, s0.clone())

    assert torch.allclose(o_chunk, o_rec, atol=1e-4, rtol=1e-4), (
        f"Max output diff: {(o_chunk - o_rec).abs().max().item()}"
    )
    assert torch.allclose(s_chunk, s_rec, atol=1e-4, rtol=1e-4), (
        f"Max state diff: {(s_chunk - s_rec).abs().max().item()}"
    )


@pytest.mark.parametrize("preset", ["tiny", "small-dense"])
def test_full_model_cache_equivalence(preset: str) -> None:
    """Verify uncached forward == prefill + single-token cached == prefill + multi-token chunk cached."""
    torch.manual_seed(123)
    overrides = {"vocab_size": 256, "max_seq_len": 64}
    if preset == "small-dense":
        overrides.update({"d_model": 64, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2, "d_ff": 128})
    cfg = ModelConfig.from_preset(preset, **overrides)
    model = PicoLM(cfg)
    model.eval()

    seq_len = 25
    ids = torch.randint(4, cfg.vocab_size, (2, seq_len))

    with torch.no_grad():
        logits_full, _, _ = model(ids, use_cache=False)

        prefill_len = 10
        logits_p, _, cache = model(ids[:, :prefill_len], use_cache=True)
        step_logits = [logits_p]
        for t in range(prefill_len, seq_len):
            lt, _, cache = model(ids[:, t : t + 1], past_cache=cache, use_cache=True)
            step_logits.append(lt)
        logits_step = torch.cat(step_logits, dim=1)

        assert torch.allclose(logits_full, logits_step, atol=1e-4, rtol=1e-4), (
            f"[{preset}] step cache max diff: {(logits_full - logits_step).abs().max().item()}"
        )

        logits_p2, _, cache2 = model(ids[:, :9], use_cache=True)
        logits_c2, _, _ = model(ids[:, 9:], past_cache=cache2, use_cache=True)
        logits_chunk = torch.cat([logits_p2, logits_c2], dim=1)

        assert torch.allclose(logits_full, logits_chunk, atol=1e-4, rtol=1e-4), (
            f"[{preset}] chunk cache max diff: {(logits_full - logits_chunk).abs().max().item()}"
        )


def test_all_ignored_targets_no_nan() -> None:
    """All -100 targets must produce finite loss without NaN (including with MTP enabled)."""
    cfg = ModelConfig.from_preset("tiny", vocab_size=256, max_seq_len=32)
    model = PicoLM(cfg)
    ids = torch.randint(4, 256, (2, 16))
    targets = torch.full((2, 16), -100, dtype=torch.long)

    logits, loss, _ = model(ids, targets=targets)
    assert logits.shape == (2, 16, 256)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()

    model.zero_grad(set_to_none=True)
    logits_none, loss_no_logits, _ = model(ids, targets=targets, return_logits=False)
    assert logits_none is None
    assert loss_no_logits is not None and torch.isfinite(loss_no_logits)
    loss_no_logits.backward()


def test_return_logits_false_matches_true_and_zero_token_moe() -> None:
    """Verify return_logits=False produces identical loss/grads, and MoE handles 0-token experts."""
    torch.manual_seed(99)
    cfg = ModelConfig.from_preset("tiny", vocab_size=256, max_seq_len=32)
    model = PicoLM(cfg)
    model.eval()
    ids = torch.randint(4, 256, (2, 12))
    targets = torch.randint(4, 256, (2, 12))

    # Force a 0-token expert by setting extreme negative bias on expert 0
    moe = model.layers[0].ffn
    with torch.no_grad():
        moe.expert_bias[0] = -100.0
    x_moe = torch.randn(2, 6, cfg.d_model)
    with torch.no_grad():
        out_batched, _ = moe(x_moe)
        out_tiny = torch.cat(
            [
                torch.cat([moe(x_moe[b : b + 1, t : t + 1])[0] for t in range(x_moe.size(1))], dim=1)
                for b in range(x_moe.size(0))
            ],
            dim=0,
        )
    assert torch.allclose(out_batched, out_tiny, atol=1e-4, rtol=1e-4)

    model.zero_grad(set_to_none=True)
    logits, loss_a, _ = model(ids, targets=targets, return_logits=True)
    assert logits is not None and logits.shape == (2, 12, 256)
    loss_a.backward()
    grad_a = model.lm_head.weight.grad.clone()

    model.zero_grad(set_to_none=True)
    logits_b, loss_b, _ = model(ids, targets=targets, return_logits=False)
    assert logits_b is None
    loss_b.backward()
    grad_b = model.lm_head.weight.grad.clone()

    assert torch.allclose(loss_a, loss_b, atol=1e-6, rtol=1e-6)
    assert torch.allclose(grad_a, grad_b, atol=1e-5, rtol=1e-5)
    assert "non-CUDA" in describe_active_kernels(torch.device("cpu"), torch.float32)


def test_end_to_end_pipeline_loss_drops(tmp_path: Path) -> None:
    """End-to-end: toy data -> tokenizer -> preprocess -> pretrain -> SFT -> bilingual generation."""
    torch.manual_seed(42)
    data_dir = tmp_path / "toy"
    pretrain_jsonl, sft_jsonl = build_toy_datasets(data_dir, n_pretrain=60, n_sft=40, seed=42)

    texts = []
    for p in (pretrain_jsonl, sft_jsonl):
        with open(p, encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                if "text" in obj:
                    texts.append(obj["text"])
                else:
                    texts.append("\n".join(m["content"] for m in obj["messages"]))
    tok = BilingualTokenizer.train(
        texts, vocab_size=512, min_frequency=2, save_path=tmp_path / "tokenizer.json"
    )

    bin_dir = tmp_path / "bin"
    preprocess_pretrain(pretrain_jsonl, tmp_path / "tokenizer.json", bin_dir, val_ratio=0.1)
    pt_ds = PretrainDataset(bin_dir / "train.bin", seq_len=64)

    cfg = ModelConfig.from_preset("tiny", vocab_size=tok.vocab_size, max_seq_len=64)
    model = PicoLM(cfg)
    opt = model.configure_optimizers(weight_decay=0.01, lr=3e-3, device_type="cpu")

    pt_losses = []
    x_batch = torch.stack([pt_ds[i % len(pt_ds)][0] for i in range(4)])
    y_batch = torch.stack([pt_ds[i % len(pt_ds)][1] for i in range(4)])
    for _ in range(15):
        opt.zero_grad()
        _, loss, _ = model(x_batch, targets=y_batch)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        pt_losses.append(model.last_loss_breakdown["main"])

    assert pt_losses[-1] < pt_losses[0], f"Pretrain loss did not drop: {pt_losses[0]} -> {pt_losses[-1]}"

    sft_ds = SFTDataset.from_jsonl(sft_jsonl, tok, max_seq_len=64)
    collate = make_sft_collate_fn(pad_id=tok.pad_id, max_seq_len=64)
    sx, sy = collate([sft_ds[i] for i in range(4)])

    sft_losses = []
    for _ in range(15):
        opt.zero_grad()
        _, loss, _ = model(sx, targets=sy)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sft_losses.append(model.last_loss_breakdown["main"])

    assert sft_losses[-1] < sft_losses[0], f"SFT loss did not drop: {sft_losses[0]} -> {sft_losses[-1]}"

    gen_cfg = GenerationConfig(
        max_new_tokens=16, temperature=0.8, stop_token_ids=(tok.eos_id, tok.im_end_id)
    )
    out_text = generate_text(model, tok, "人工智能", "cpu", gen_cfg)
    assert isinstance(out_text, str)

    reply_zh, _ = generate_reply(
        model, tok, [{"role": "user", "content": "你好"}], "cpu", gen_cfg
    )
    reply_en, _ = generate_reply(
        model, tok, [{"role": "user", "content": "Hello!"}], "cpu", gen_cfg
    )
    assert isinstance(reply_zh, str) and isinstance(reply_en, str)
