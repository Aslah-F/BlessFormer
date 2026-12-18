"""Dataset utilities: one game per block, whitespace tokenisation, right-padding.

Cleaned archives are plain-text files with one game per line. For the full
small dataset (millions of games across many files) the corpus is streamed
file-by-file instead of being loaded into memory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import torch

from .tokenizer import SpaceTokenizer

_MASK64 = (1 << 64) - 1


def discover_data_files(data_dir: Path) -> List[Path]:
    """Find cleaned game files in ``data_dir`` (``*.clean.pgn``, else ``*.pgn``)."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"data directory not found: {data_dir}")
    files = sorted(p for p in data_dir.glob("*.clean.pgn") if p.is_file())
    if not files:
        files = sorted(p for p in data_dir.glob("*.pgn") if p.is_file())
    if not files:
        raise FileNotFoundError(
            f"no .clean.pgn (or .pgn) files found in {data_dir}"
        )
    return files


def iter_corpus(
    files: Sequence[Path], max_games: Optional[int] = None
) -> Iterator[Tuple[int, int, str]]:
    """Stream ``(file_index, line_index, line)`` over all non-empty game lines.

    Files are read in the order given; ``line_index`` counts non-empty lines
    within each file and ``max_games`` caps the total yielded across files.
    """
    yielded = 0
    for file_idx, path in enumerate(files):
        line_no = 0
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                if max_games is not None and yielded >= max_games:
                    return
                yield file_idx, line_no, line
                line_no += 1
                yielded += 1


def _mix64(x: int) -> int:
    x &= _MASK64
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & _MASK64
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & _MASK64
    x ^= x >> 31
    return x


def is_val_game(
    file_idx: int, line_idx: int, val_fraction: float, seed: int = 42
) -> bool:
    """Deterministic pseudo-random train/validation assignment per game.

    Uses a hash of ``(file_idx, line_idx, seed)`` so streaming passes (vocab
    counting, every training epoch, evaluation) agree on the split without
    storing an index. Roughly ``val_fraction`` of games are validation games.
    """
    if val_fraction <= 0.0:
        return False
    if val_fraction >= 1.0:
        return True
    key = (
        (file_idx + 1) * 0x9E3779B97F4A7C15
        + (line_idx + 1)
        + (seed & _MASK64) * 0xD1B54A32D192ED03
    ) & _MASK64
    threshold = int(val_fraction * 1_000_000)
    return (_mix64(key) % 1_000_000) < threshold


def encode_line(
    tokenizer: SpaceTokenizer, line: str, max_seq_len: int
) -> Tuple[Optional[List[int]], bool]:
    """Encode one game line into token ids.

    Returns ``(ids, truncated)``; ``ids`` is ``None`` for a game with fewer
    than 2 tokens (cannot form an input/target pair). Games longer than
    ``max_seq_len + 1`` tokens are truncated so the input block fits context.
    """
    ids = tokenizer.encode(SpaceTokenizer.tokenize(line))
    truncated = False
    limit = max_seq_len + 1
    if len(ids) > limit:
        ids = ids[:limit]
        truncated = True
    if len(ids) < 2:
        return None, truncated
    return ids, truncated


def collate_games(
    batch: Sequence[Sequence[int]],
    pad_id: int = 0,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad a batch of games to the longest game in the batch.

    Right-pads inputs with ``pad_id`` and targets with ``ignore_index`` so
    padding never contributes to the loss. Each row is one game/block; inputs
    are ``ids[:-1]`` and targets are ``ids[1:]``.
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
