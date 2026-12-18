"""Whitespace tokeniser: tokens are simply the chunks between spaces."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


class SpaceTokenizer:
    """Maps whitespace-split tokens to integer ids and back.

    Vocabulary layout: id 0 is ``<pad>``, id 1 is ``<unk>``, followed by the
    observed tokens ordered by frequency (ties broken alphabetically).
    """

    def __init__(self, vocab: Sequence[str]) -> None:
        self.vocab: List[str] = list(vocab)
        self.token_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(self.vocab)}
        if PAD_TOKEN not in self.token_to_id or UNK_TOKEN not in self.token_to_id:
            raise ValueError(f"vocab must contain {PAD_TOKEN!r} and {UNK_TOKEN!r}")
        if PAD_TOKEN not in self.vocab[:2] or UNK_TOKEN not in self.vocab[:2]:
            raise ValueError("special tokens must be the first entries of the vocab")
        self.pad_id: int = self.token_to_id[PAD_TOKEN]
        self.unk_id: int = self.token_to_id[UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.vocab)

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Split on any whitespace; no other tokenisation rules."""
        return text.split()

    @classmethod
    def from_counts(
        cls,
        counts: Counter,
        max_vocab_size: Optional[int] = 8192,
    ) -> "SpaceTokenizer":
        """Build a vocabulary from token counts.

        If ``max_vocab_size`` is given, the vocabulary (including the two
        special tokens) is capped, keeping the most frequent tokens; anything
        else maps to ``<unk>``.
        """
        if max_vocab_size is not None and max_vocab_size < 2:
            raise ValueError(f"max_vocab_size must be >= 2, got {max_vocab_size}")
        vocab: List[str] = [PAD_TOKEN, UNK_TOKEN]
        for token, _count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if token in (PAD_TOKEN, UNK_TOKEN):
                continue
            if max_vocab_size is not None and len(vocab) >= max_vocab_size:
                break
            vocab.append(token)
        return cls(vocab)

    @classmethod
    def build(
        cls,
        tokenized_games: Iterable[Sequence[str]],
        max_vocab_size: Optional[int] = 8192,
    ) -> "SpaceTokenizer":
        """Build a vocabulary from already-tokenised games."""
        counts: Counter = Counter()
        for tokens in tokenized_games:
            counts.update(tokens)
        return cls.from_counts(counts, max_vocab_size=max_vocab_size)

    def encode(self, tokens: Sequence[str]) -> List[int]:
        return [self.token_to_id.get(tok, self.unk_id) for tok in tokens]

    def decode(self, ids: Sequence[int], skip_pad: bool = True) -> List[str]:
        out: List[str] = []
        for token_id in ids:
            idx = int(token_id)
            if skip_pad and idx == self.pad_id:
                continue
            out.append(self.vocab[idx])
        return out

    def to_dict(self) -> Dict[str, List[str]]:
        return {"type": "space", "vocab": list(self.vocab)}

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "SpaceTokenizer":
        return cls(data["vocab"])  # type: ignore[arg-type]

    def save(self, path: Path) -> None:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)
            f.write("\n")

    @classmethod
    def load(cls, path: Path) -> "SpaceTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
