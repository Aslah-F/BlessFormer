"""Dataset utilities: one game per block, whitespace tokenisation, right-padding."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from .tokenizer import SpaceTokenizer


def read_lines(path: Path, max_games: Optional[int] = None) -> List[str]:
    """Read non-empty lines (one cleaned game per line)."""
    lines: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            lines.append(line)
            if max_games is not None and len(lines) >= max_games:
                break
    return lines


def split_lines(
    lines: Sequence[str], val_fraction: float = 0.02, seed: int = 42
) -> Tuple[List[str], List[str]]:
    """Deterministically split lines into train / validation lists."""
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction}")
    indices = list(range(len(lines)))
    random.Random(seed).shuffle(indices)
    if val_fraction == 0.0 or len(lines) < 2:
        n_val = 0
    else:
        n_val = max(1, int(round(len(lines) * val_fraction)))
        n_val = min(n_val, len(lines) - 1)
    val_set = set(indices[:n_val])
    train = [lines[i] for i in range(len(lines)) if i not in val_set]
    val = [lines[i] for i in range(len(lines)) if i in val_set]
    return train, val


def build_game_ids(
    tokenizer: SpaceTokenizer,
    lines: Sequence[str],
    max_seq_len: int,
) -> Tuple[List[List[int]], int, int]:
    """Encode lines into token-id games.

    Returns ``(games, truncated, skipped)``. A game longer than
    ``max_seq_len + 1`` tokens is truncated so that its input block still fits
    the model's context; games with fewer than 2 tokens are skipped.
    """
    limit = max_seq_len + 1
    games: List[List[int]] = []
    truncated = 0
    skipped = 0
    for line in lines:
        ids = tokenizer.encode(SpaceTokenizer.tokenize(line))
        if len(ids) > limit:
            ids = ids[:limit]
            truncated += 1
        if len(ids) < 2:
            skipped += 1
            continue
        games.append(ids)
    return games, truncated, skipped


class GameDataset(Dataset):
    """Each item is the token-id sequence of one complete chess game.

    ``collate_games`` turns a batch into shifted next-token pairs:
    inputs are ``ids[:-1]`` and targets are ``ids[1:]``.
    """

    def __init__(self, games: Sequence[Sequence[int]]) -> None:
        self.games: List[List[int]] = [list(ids) for ids in games]

    def __len__(self) -> int:
        return len(self.games)

    def __getitem__(self, index: int) -> List[int]:
        return self.games[index]


def collate_games(
    batch: Sequence[Sequence[int]],
    pad_id: int = 0,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad a batch of games to the longest game in the batch.

    Right-pads inputs with ``pad_id`` and targets with ``ignore_index`` so
    padding never contributes to the loss. Each row is one game/block.
    """
    if not batch:
        raise ValueError("cannot collate an empty batch")
    for ids in batch:
        if len(ids) < 2:
            raise ValueError("every game needs at least 2 tokens to form an input/target pair")
    max_len = max(len(ids) for ids in batch) - 1
    x = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    y = torch.full((len(batch), max_len), ignore_index, dtype=torch.long)
    for row, ids in enumerate(batch):
        length = len(ids) - 1
        x[row, :length] = torch.tensor(ids[:-1], dtype=torch.long)
        y[row, :length] = torch.tensor(ids[1:], dtype=torch.long)
    return x, y
