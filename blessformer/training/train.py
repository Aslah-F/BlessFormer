"""Train BlessFormer on the small dataset (one chess game per block).

The small dataset is the complete cleaned corpus in a data directory (by
default ``data/lichess_clean``): every ``*.clean.pgn`` file is streamed, one
cleaned game per line, and tokenised simply on whitespace. Each block is one
complete game. Games are assigned deterministically to train/validation by a
per-game hash so every streaming pass sees the same split without holding the
corpus in memory.

Run with:
    py -m blessformer.training.train
    py -m blessformer.training.train --data-dir data/lichess_clean --model-name small-v1
    py -m blessformer.training.train --max-games 200 --max-steps 5 --eval-every 0 --out-dir data/checkpoints/smoke
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import torch

from ..model import Transformer, TransformerConfig
from .dataset import (
    collate_games,
    discover_data_files,
    encode_line,
    is_val_game,
    iter_corpus,
)
from .tokenizer import SpaceTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "lichess_clean"
DEFAULT_MODEL_NAME = "small"

logger = logging.getLogger(__name__)


def _configure_logging(level: int = logging.INFO) -> None:
    """Send this module's logs to the current stdout when running the CLI."""
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    )
    logger.addHandler(handler)


def _jsonable_args(args: argparse.Namespace) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for key, value in vars(args).items():
        out[key] = str(value) if isinstance(value, Path) else value
    return out


def _lr_for_step(
    step: int, total_steps: int, warmup_steps: int, lr: float, min_lr_frac: float
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return lr * float(step + 1) / float(warmup_steps)
    if step >= total_steps:
        return lr * min_lr_frac
    denom = max(1, total_steps - warmup_steps - 1)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr * (min_lr_frac + (1.0 - min_lr_frac) * coeff)


def _corpus_signature(files: Sequence[Path], args: argparse.Namespace) -> Dict[str, object]:
    return {
        "files": [
            {
                "name": p.name,
                "size": p.stat().st_size,
                "mtime_ns": p.stat().st_mtime_ns,
            }
            for p in files
        ],
        "max_games": args.max_games,
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "max_vocab_size": args.max_vocab_size,
    }


def load_or_build_tokenizer(
    files: Sequence[Path], args: argparse.Namespace, out_dir: Path
) -> Tuple[SpaceTokenizer, Dict[str, int], bool]:
    """Return ``(tokenizer, game_counts, was_cached)``.

    The vocabulary is built from the training split of the whole corpus and
    cached in ``out_dir/vocab.json`` (with provenance in ``vocab_meta.json``)
    so restarts do not have to scan every archive again.
    """
    vocab_path = out_dir / "vocab.json"
    meta_path = out_dir / "vocab_meta.json"
    signature = _corpus_signature(files, args)

    if not args.rebuild_vocab and vocab_path.exists() and meta_path.exists():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("signature") == signature:
                tokenizer = SpaceTokenizer.load(vocab_path)
                games = meta["games"]
                counts = {
                    "total": int(games["total"]),
                    "train": int(games["train"]),
                    "val": int(games["val"]),
                }
                return tokenizer, counts, True
        except (OSError, ValueError, KeyError, TypeError):
            pass

    counts: Counter = Counter()
    games = {"total": 0, "train": 0, "val": 0}
    for file_idx, line_no, line in iter_corpus(files, args.max_games):
        games["total"] += 1
        if is_val_game(file_idx, line_no, args.val_fraction, args.seed):
            games["val"] += 1
            continue
        games["train"] += 1
        counts.update(SpaceTokenizer.tokenize(line))

    tokenizer = SpaceTokenizer.from_counts(counts, max_vocab_size=args.max_vocab_size)
    tokenizer.save(vocab_path)
    with open(meta_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"signature": signature, "games": games}, f, indent=2, sort_keys=True)
        f.write("\n")
    return tokenizer, games, False


def iter_train_lines(
    files: Sequence[Path], args: argparse.Namespace, epoch: int
) -> Iterator[str]:
    """Stream non-validation game lines in a shuffled order per epoch.

    Uses a shuffle buffer of ``--shuffle-buffer`` games so the whole corpus can
    be traversed without loading it into memory.
    """
    rng = random.Random(args.seed * 1_000_003 + epoch)
    buffer: List[str] = []
    buffer_size = max(1, args.shuffle_buffer)
    for file_idx, line_no, line in iter_corpus(files, args.max_games):
        if is_val_game(file_idx, line_no, args.val_fraction, args.seed):
            continue
        if len(buffer) < buffer_size:
            buffer.append(line)
            continue
        j = rng.randrange(len(buffer))
        out = buffer[j]
        buffer[j] = line
        yield out
    while buffer:
        j = rng.randrange(len(buffer))
        out = buffer[j]
        buffer[j] = buffer[-1]
        buffer.pop()
        yield out


def iter_val_lines(files: Sequence[Path], args: argparse.Namespace) -> Iterator[str]:
    for file_idx, line_no, line in iter_corpus(files, args.max_games):
        if is_val_game(file_idx, line_no, args.val_fraction, args.seed):
            yield line


def iter_encoded_batches(
    lines: Iterator[str],
    tokenizer: SpaceTokenizer,
    batch_size: int,
    max_seq_len: int,
    counters: Dict[str, int],
) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    """Tokenise game lines lazily and yield padded ``(inputs, targets)`` batches."""
    batch: List[List[int]] = []
    for line in lines:
        ids, truncated = encode_line(tokenizer, line, max_seq_len)
        if truncated:
            counters["truncated"] += 1
        if ids is None:
            counters["skipped"] += 1
            continue
        batch.append(ids)
        if len(batch) >= batch_size:
            yield collate_games(batch, pad_id=tokenizer.pad_id)
            batch = []
    if batch:
        yield collate_games(batch, pad_id=tokenizer.pad_id)


@torch.no_grad()
def evaluate(
    model: Transformer,
    batches: Iterator[Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Tuple[float, float]:
    """Return ``(token-weighted mean loss, perplexity)`` over the batches."""
    was_training = model.training
    model.eval()
    total_loss_sum = 0.0
    total_tokens = 0
    seen_batches = 0
    for x, y in batches:
        if max_batches is not None and seen_batches >= max_batches:
            break
        seen_batches += 1
        x = x.to(device)
        y = y.to(device)
        _logits, loss = model(x, y)
        n_tokens = int((y != -100).sum().item())
        total_loss_sum += float(loss.item()) * n_tokens
        total_tokens += n_tokens
    model.train(was_training)
    mean_loss = total_loss_sum / max(1, total_tokens)
    return mean_loss, math.exp(min(mean_loss, 50.0))


def save_checkpoint(
    path: Path,
    model: Transformer,
    optimizer: torch.optim.Optimizer,
    tokenizer: SpaceTokenizer,
    step: int,
    epoch: int,
    metrics: Dict[str, object],
    args: argparse.Namespace,
) -> None:
    payload = {
        "model_name": args.model_name,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": asdict(model.cfg),
        "vocab": list(tokenizer.vocab),
        "step": step,
        "epoch": epoch,
        "metrics": metrics,
        "training_args": _jsonable_args(args),
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train BlessFormer on the full small dataset (one game per block, whitespace tokens)."
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_DIR,
        help="directory of cleaned *.clean.pgn files (default: data/lichess_clean)",
    )
    parser.add_argument(
        "--model-name", type=str, default=DEFAULT_MODEL_NAME,
        help="name for this model/run; defaults --out-dir to data/checkpoints/<model-name>",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None,
        help="checkpoint output directory (default: data/checkpoints/<model-name>)",
    )
    parser.add_argument("--max-games", type=int, default=None, help="only use the first N games (testing)")
    parser.add_argument("--val-fraction", type=float, default=0.02, help="fraction of games held out for validation")
    parser.add_argument("--max-vocab-size", type=int, default=8192, help="vocab cap incl. <pad>/<unk>")
    parser.add_argument("--rebuild-vocab", action="store_true", help="ignore cached vocab.json and rebuild it")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")

    # Small model preset (TransformerConfig.small); pass a flag to override one field.
    parser.add_argument("--max-seq-len", type=int, default=512, help="small preset context length")
    parser.add_argument("--dropout", type=float, default=None, help="override small preset (default 0.1)")
    parser.add_argument("--d-model", type=int, default=None, help="override small preset (default 128)")
    parser.add_argument("--n-layers", type=int, default=None, help="override small preset (default 4)")
    parser.add_argument("--n-heads", type=int, default=None, help="override small preset (default 4)")
    parser.add_argument("--d-ff", type=int, default=None, help="override small preset (default 512)")

    parser.add_argument("--batch-size", type=int, default=32, help="games per optimizer step")
    parser.add_argument("--shuffle-buffer", type=int, default=50_000, help="games kept in the streaming shuffle buffer")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None, help="cap optimizer steps (testing/cost control)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr-frac", type=float, default=0.1)
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=200, help="0 disables periodic validation")
    parser.add_argument("--eval-batches", type=int, default=50, help="cap validation batches per eval (0 = all)")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    _configure_logging()

    if not args.model_name.strip() or any(ch in args.model_name for ch in "/\\"):
        logger.error("--model-name must be a non-empty name without path separators")
        return 1
    if args.out_dir is None:
        args.out_dir = PROJECT_ROOT / "data" / "checkpoints" / args.model_name
    if args.batch_size < 1 or args.epochs < 1 or args.shuffle_buffer < 1:
        logger.error("--batch-size, --epochs and --shuffle-buffer must be >= 1")
        return 1
    if args.max_steps is not None and args.max_steps < 1:
        logger.error("--max-steps must be >= 1")
        return 1
    if args.max_games is not None and args.max_games < 1:
        logger.error("--max-games must be >= 1")
        return 1
    if not 0.0 <= args.val_fraction < 1.0:
        logger.error("--val-fraction must be in [0, 1)")
        return 1

    try:
        files = discover_data_files(args.data_dir)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda" and not torch.cuda.is_available():
        logger.error("--device cuda requested but CUDA is not available")
        return 1
    else:
        device = torch.device(args.device)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # --- data: all cleaned files in data-dir, streamed; one game per block ---
    tokenizer, game_counts, vocab_cached = load_or_build_tokenizer(files, args, args.out_dir)
    if game_counts["train"] < 1:
        logger.error("no training games available")
        return 1

    # --- model: small preset with optional overrides ---
    cfg = TransformerConfig.small(vocab_size=len(tokenizer), max_seq_len=args.max_seq_len)
    overrides = {}
    for field_name, arg_name in (
        ("dropout", "dropout"),
        ("d_model", "d_model"),
        ("n_layers", "n_layers"),
        ("n_heads", "n_heads"),
        ("d_ff", "d_ff"),
    ):
        value = getattr(args, arg_name)
        if value is not None:
            overrides[field_name] = value
    if overrides:
        cfg = replace(cfg, **overrides)
    model = Transformer(cfg).to(device)

    steps_per_epoch = math.ceil(game_counts["train"] / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = int(total_steps * args.warmup_frac)

    logger.info("device: %s", device)
    logger.info("data dir: %s (%d file(s))", args.data_dir, len(files))
    logger.info("model name: %s", args.model_name)
    logger.info(
        "games: %s | train: %s | val: %s",
        f"{game_counts['total']:,}",
        f"{game_counts['train']:,}",
        f"{game_counts['val']:,}",
    )
    logger.info(
        "tokenizer: whitespace | vocab: %s (%s) (pad=%d, unk=%d)",
        f"{len(tokenizer):,}",
        "cached" if vocab_cached else "built",
        tokenizer.pad_id,
        tokenizer.unk_id,
    )
    logger.info(
        "model: d_model=%d layers=%d heads=%d d_ff=%d max_seq_len=%d dropout=%s | params=%s",
        cfg.d_model,
        cfg.n_layers,
        cfg.n_heads,
        cfg.d_ff,
        cfg.max_seq_len,
        cfg.dropout,
        f"{model.num_parameters():,}",
    )
    logger.info(
        "training: batch_size=%d steps/epoch=%d epochs=%d total_steps=%d",
        args.batch_size,
        steps_per_epoch,
        args.epochs,
        total_steps,
    )
    logger.info("out_dir: %s", args.out_dir)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )

    eval_max_batches = args.eval_batches if args.eval_batches and args.eval_batches > 0 else None
    has_val = game_counts["val"] > 0 and args.val_fraction > 0
    best_val_loss = float("inf")
    last_val_loss: Optional[float] = None
    last_val_ppl: Optional[float] = None
    last_train_loss: Optional[float] = None
    train_tokens_seen = 0
    total_truncated = 0
    total_skipped = 0
    global_step = 0
    epoch = 0
    t_start = time.time()
    window_start = t_start
    window_loss_sum = 0.0
    window_tokens = 0

    def current_metrics() -> Dict[str, object]:
        return {
            "step": global_step,
            "epoch": epoch,
            "train_loss": last_train_loss,
            "val_loss": last_val_loss,
            "val_perplexity": last_val_ppl,
            "best_val_loss": None if best_val_loss == float("inf") else best_val_loss,
            "tokens_seen": train_tokens_seen,
        }

    def run_validation() -> None:
        nonlocal best_val_loss, last_val_loss, last_val_ppl
        val_lines = iter_val_lines(files, args)
        val_batches = iter_encoded_batches(
            val_lines, tokenizer, args.batch_size, args.max_seq_len,
            {"truncated": 0, "skipped": 0},
        )
        last_val_loss, last_val_ppl = evaluate(model, val_batches, device, eval_max_batches)
        logger.info(
            "val step %d | val_loss %.4f | val_ppl %.1f",
            global_step,
            last_val_loss,
            last_val_ppl,
        )
        metrics = current_metrics()
        save_checkpoint(
            args.out_dir / "last.pt", model, optimizer, tokenizer,
            global_step, epoch, metrics, args,
        )
        if last_val_loss < best_val_loss:
            best_val_loss = last_val_loss
            metrics = current_metrics()
            save_checkpoint(
                args.out_dir / "best.pt", model, optimizer, tokenizer,
                global_step, epoch, metrics, args,
            )

    model.train()
    for epoch in range(1, args.epochs + 1):
        if global_step >= total_steps:
            break
        counters = {"truncated": 0, "skipped": 0}
        line_iter = iter_train_lines(files, args, epoch)
        batch_iter = iter_encoded_batches(
            line_iter, tokenizer, args.batch_size, args.max_seq_len, counters
        )
        for x, y in batch_iter:
            if global_step >= total_steps:
                break
            x = x.to(device)
            y = y.to(device)
            n_tokens = int((y != -100).sum().item())

            lr = _lr_for_step(
                global_step, total_steps, warmup_steps, args.lr, args.min_lr_frac
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            _logits, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            global_step += 1
            train_tokens_seen += n_tokens
            last_train_loss = float(loss.item())
            window_loss_sum += last_train_loss * n_tokens
            window_tokens += n_tokens

            should_log = (
                args.log_every > 0 and global_step % args.log_every == 0
            ) or global_step == 1 or global_step == total_steps
            if should_log:
                elapsed = max(1e-6, time.time() - window_start)
                avg_loss = window_loss_sum / max(1, window_tokens)
                tok_per_sec = window_tokens / elapsed
                logger.info(
                    "step %d/%d | epoch %d | lr %.2e | train_loss %.4f | ppl %.1f | tok/s %s",
                    global_step,
                    total_steps,
                    epoch,
                    lr,
                    avg_loss,
                    math.exp(min(avg_loss, 50.0)),
                    f"{tok_per_sec:,.0f}",
                )
                window_start = time.time()
                window_loss_sum = 0.0
                window_tokens = 0

            if has_val and args.eval_every > 0 and global_step % args.eval_every == 0:
                run_validation()

        total_truncated += counters["truncated"]
        total_skipped += counters["skipped"]
        if global_step >= total_steps:
            break

    # Final validation and checkpoints.
    if has_val:
        val_lines = iter_val_lines(files, args)
        val_batches = iter_encoded_batches(
            val_lines, tokenizer, args.batch_size, args.max_seq_len,
            {"truncated": 0, "skipped": 0},
        )
        last_val_loss, last_val_ppl = evaluate(model, val_batches, device, eval_max_batches)
        logger.info(
            "final val | val_loss %.4f | val_ppl %.1f", last_val_loss, last_val_ppl
        )
        if last_val_loss < best_val_loss:
            best_val_loss = last_val_loss
            metrics = current_metrics()
            save_checkpoint(
                args.out_dir / "best.pt", model, optimizer, tokenizer,
                global_step, epoch, metrics, args,
            )
    metrics = current_metrics()
    save_checkpoint(
        args.out_dir / "last.pt", model, optimizer, tokenizer,
        global_step, epoch, metrics, args,
    )

    elapsed_total = round(time.time() - t_start, 2)
    summary = {
        "model_name": args.model_name,
        "data_dir": str(args.data_dir),
        "files": [p.name for p in files],
        "vocab_cached": vocab_cached,
        "model_config": asdict(cfg),
        "training_args": _jsonable_args(args),
        "tokenizer": {"type": "space", "vocab_size": len(tokenizer)},
        "games": {
            "loaded": game_counts["total"],
            "train": game_counts["train"],
            "val": game_counts["val"],
            "truncated": total_truncated,
            "skipped": total_skipped,
        },
        "steps": global_step,
        "total_steps": total_steps,
        "tokens_seen": train_tokens_seen,
        "last_train_loss": last_train_loss,
        "val_loss": last_val_loss,
        "val_perplexity": last_val_ppl,
        "best_val_loss": None if best_val_loss == float("inf") else best_val_loss,
        "elapsed_seconds": elapsed_total,
    }
    with open(args.out_dir / "config.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")
    tokenizer.save(args.out_dir / "vocab.json")

    logger.info(
        "done: %d step(s) in %.1fs | model '%s' | checkpoints in %s",
        global_step,
        elapsed_total,
        args.model_name,
        args.out_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
