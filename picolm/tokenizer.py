"""Byte-Level BPE bilingual (Chinese + English) tokenizer with ChatML formatting."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

PAD_TOKEN = "<|pad|>"
EOS_TOKEN = "<|endoftext|>"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"

SPECIAL_TOKENS = [PAD_TOKEN, EOS_TOKEN, IM_START, IM_END]


class BilingualTokenizer:
    """Wrapper around Rust-backed HuggingFace `tokenizers` Byte-Level BPE.

    Byte-Level BPE guarantees zero <unk> tokens for Chinese, English, emoji,
    and any future language. Special tokens have fixed deterministic IDs (0..3).
    """

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tok = tokenizer
        self.pad_id = self._tok.token_to_id(PAD_TOKEN)
        self.eos_id = self._tok.token_to_id(EOS_TOKEN)
        self.im_start_id = self._tok.token_to_id(IM_START)
        self.im_end_id = self._tok.token_to_id(IM_END)

        expected = (0, 1, 2, 3)
        actual = (self.pad_id, self.eos_id, self.im_start_id, self.im_end_id)
        if actual != expected:
            raise ValueError(
                f"Special token IDs mismatch: expected {expected}, got {actual}"
            )

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    @classmethod
    def train(
        cls,
        text_iterator: Iterable[str],
        vocab_size: int = 16384,
        min_frequency: int = 2,
        save_path: str | Path | None = None,
    ) -> BilingualTokenizer:
        """Train a Byte-Level BPE tokenizer from an iterator of UTF-8 strings."""
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=True,
        )
        tok.train_from_iterator(text_iterator, trainer=trainer)

        instance = cls(tok)
        if save_path is not None:
            instance.save(save_path)
        return instance

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(p))

    @classmethod
    def load(cls, path: str | Path) -> BilingualTokenizer:
        tok = Tokenizer.from_file(str(path))
        return cls(tok)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._tok.encode(text, add_special_tokens=add_special_tokens).ids

    def _encode_plain(self, text: str) -> list[int]:
        """Encode raw message content without turning literal '<|...|>' into control IDs."""
        if any(tok in text for tok in SPECIAL_TOKENS):
            parts = text.split("<|")
            ids = self._tok.encode(parts[0], add_special_tokens=False).ids
            for part in parts[1:]:
                ids.extend(self._tok.encode("<", add_special_tokens=False).ids)
                ids.extend(self._tok.encode("|" + part, add_special_tokens=False).ids)
            return ids
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def encode_chat_messages(
        self,
        messages: list[dict[str, str]],
        add_generation_prompt: bool = False,
    ) -> tuple[list[int], list[int]]:
        """Format messages with ChatML template piece-by-piece and return (ids, loss_mask).

        Format per message:
            <|im_start|>{role}\n{content}<|im_end|>\n

        Loss mask:
            - 1 ONLY for assistant content tokens AND its closing <|im_end|>
            - 0 for system/user turns, role headers, and trailing newlines
        """
        ids: list[int] = []
        loss_mask: list[int] = []
        nl_ids = self.encode("\n")

        for msg in messages:
            role = msg["role"].strip()
            content = msg["content"]
            is_assistant = role == "assistant"

            # Header: <|im_start|>{role}\n  (never supervised)
            header = [self.im_start_id] + self.encode(f"{role}\n")
            ids.extend(header)
            loss_mask.extend([0] * len(header))

            # Content (supervised only for assistant)
            content_ids = self._encode_plain(content)
            ids.extend(content_ids)
            loss_mask.extend([1 if is_assistant else 0] * len(content_ids))

            # Footer: <|im_end|> (supervised for assistant so it learns when to stop) + \n (0)
            ids.append(self.im_end_id)
            loss_mask.append(1 if is_assistant else 0)
            ids.extend(nl_ids)
            loss_mask.extend([0] * len(nl_ids))

        if add_generation_prompt:
            prompt_ids = [self.im_start_id] + self.encode("assistant\n")
            ids.extend(prompt_ids)
            loss_mask.extend([0] * len(prompt_ids))

        return ids, loss_mask
