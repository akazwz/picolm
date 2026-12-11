"""Datasets for Pretraining (uint16 memmap) and SFT (ChatML with assistant-only loss mask)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from picolm.tokenizer import BilingualTokenizer


class PretrainDataset(Dataset):
    """Memory-mapped binary uint16 token dataset chunked into (seq_len,) input/target pairs."""

    def __init__(self, bin_path: str | Path, seq_len: int) -> None:
        self.bin_path = Path(bin_path)
        self.seq_len = seq_len
        if not self.bin_path.exists():
            raise FileNotFoundError(f"Pretrain binary file not found: {self.bin_path}")

        self.data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        self.n_tokens = len(self.data)
        self.n_samples = (self.n_tokens - 1) // self.seq_len
        if self.n_samples <= 0:
            raise ValueError(
                f"Binary file {self.bin_path} has only {self.n_tokens} tokens, "
                f"need at least {self.seq_len + 1} for seq_len={self.seq_len}"
            )

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        chunk = self.data[start : start + self.seq_len + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


class SFTDataset(Dataset):
    """Chat SFT dataset with exact Assistant-only Loss Masking (-100 elsewhere)."""

    def __init__(
        self,
        records: list[list[dict[str, str]]],
        tokenizer: BilingualTokenizer,
        max_seq_len: int,
    ) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        self.skipped = 0

        for messages in records:
            if not messages:
                self.skipped += 1
                continue
            ids, mask = tokenizer.encode_chat_messages(messages, add_generation_prompt=False)
            # Truncate to max_seq_len + 1 so x and y have length <= max_seq_len
            ids = ids[: max_seq_len + 1]
            mask = mask[: max_seq_len + 1]
            if len(ids) < 2:
                self.skipped += 1
                continue

            x = ids[:-1]
            y = ids[1:]
            y_mask = mask[1:]
            targets = [tok if m == 1 else -100 for tok, m in zip(y, y_mask)]

            # Filter out samples with zero supervised assistant tokens (prevents NaN loss)
            if not any(t != -100 for t in targets):
                self.skipped += 1
                continue

            self.samples.append((x, targets))

    @classmethod
    def from_jsonl(
        cls,
        jsonl_path: str | Path,
        tokenizer: BilingualTokenizer,
        max_seq_len: int,
    ) -> SFTDataset:
        records = load_sft_records(jsonl_path)
        return cls(records, tokenizer, max_seq_len)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def load_sft_records(jsonl_path: str | Path) -> list[list[dict[str, str]]]:
    """Load list of chat message lists from a JSONL file."""
    records: list[list[dict[str, str]]] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            msgs = obj.get("messages")
            if isinstance(msgs, list) and msgs:
                records.append(msgs)
    return records


def make_sft_collate_fn(pad_id: int = 0, max_seq_len: int | None = None):
    """Create a dynamic-padding collate_fn rounded up to a multiple of 8 for GPU efficiency."""

    def collate(
        batch: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw_max = max(x.size(0) for x, _ in batch)
        # Round up to multiple of 8 for Tensor Core friendliness
        padded_len = ((raw_max + 7) // 8) * 8
        if max_seq_len is not None:
            padded_len = min(padded_len, max_seq_len)

        bsz = len(batch)
        xs = torch.full((bsz, padded_len), pad_id, dtype=torch.long)
        ys = torch.full((bsz, padded_len), -100, dtype=torch.long)

        for i, (x, y) in enumerate(batch):
            length = min(x.size(0), padded_len)
            xs[i, :length] = x[:length]
            ys[i, :length] = y[:length]
        return xs, ys

    return collate
