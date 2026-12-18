"""Train BlessFormer on the small dataset (one chess game per block).

Tokenisation is simply whitespace: each cleaned game line is split on spaces,
mapped through a vocabulary built from the training split (capped at 8192
including ``<pad>`` and ``<unk>``), and used as one sequence/block.

Run with:
    py -m training.train
    py -m training.train --max-steps 5 --eval-every 0 --out-dir data/checkpoints/smoke
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from blessformer.config import TransformerConfig
from blessformer.model import Transformer

from .dataset import (
    GameDataset,
    build_game_ids,
    collate_games,
    read_lines,
    split_lines,
)
from .tokenizer import SpaceTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = (
    PROJECT_ROOT / "data" / "lichess_clean" / "lichess_db_standard_rated_2013-01.clean.pgn"
)
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "checkpoints" / "small"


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


@torch.no_grad()
def evaluate(
    model: Transformer,
    loader: DataLoader,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Tuple[float, float]:
    """Return ``(token-weighted mean loss, perplexity)`` over the loader."""
    was_training = model.training
    model.eval()
    total_loss_sum = 0.0
    total_tokens = 0
    for batch_idx, (x, y) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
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
        description="Train BlessFormer on one-game-per-block data with whitespace tokens."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="cleaned one-game-per-line file")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="checkpoint output directory")
    parser.add_argument("--max-games", type=int, default=None, help="only read the first N games (testing)")
    parser.add_argument("--val-fraction", type=float, default=0.02, help="fraction of games held out for validation")
    parser.add_argument("--max-vocab-size", type=int, default=8192, help="vocab cap incl. <pad>/<unk>")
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

    if not args.data.exists():
        print(f"ERROR: data file not found: {args.data}", file=sys.stderr)
        return 1
    if args.batch_size < 1 or args.epochs < 1:
        print("ERROR: --batch-size and --epochs must be >= 1", file=sys.stderr)
        return 1
    if args.max_steps is not None and args.max_steps < 1:
        print("ERROR: --max-steps must be >= 1", file=sys.stderr)
        return 1

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda" and not torch.cuda.is_available():
        print("ERROR: --device cuda requested but CUDA is not available", file=sys.stderr)
        return 1
    else:
        device = torch.device(args.device)

    # --- data: one line = one game, whitespace tokenisation, per-game blocks ---
    lines = read_lines(args.data, max_games=args.max_games)
    if len(lines) < 2 and args.val_fraction > 0:
        # split_lines handles this, but training needs at least one train game.
        pass
    train_lines, val_lines = split_lines(lines, val_fraction=args.val_fraction, seed=args.seed)
    if not train_lines:
        print("ERROR: no training games available", file=sys.stderr)
        return 1

    tokenizer = SpaceTokenizer.build(
        (SpaceTokenizer.tokenize(line) for line in train_lines),
        max_vocab_size=args.max_vocab_size,
    )
    train_ids, train_truncated, train_skipped = build_game_ids(
        tokenizer, train_lines, args.max_seq_len
    )
    val_ids, val_truncated, val_skipped = build_game_ids(
        tokenizer, val_lines, args.max_seq_len
    )
    if not train_ids:
        print("ERROR: no usable training games after tokenisation", file=sys.stderr)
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

    train_loader = DataLoader(
        GameDataset(train_ids),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_games(batch, pad_id=tokenizer.pad_id),
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader: Optional[DataLoader] = None
    if val_ids:
        val_loader = DataLoader(
            GameDataset(val_ids),
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=lambda batch: collate_games(batch, pad_id=tokenizer.pad_id),
        )

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = int(total_steps * args.warmup_frac)

    print(f"device: {device}")
    print(f"data: {args.data}")
    print(f"games loaded: {len(lines):,} | train: {len(train_ids):,} | val: {len(val_ids):,}")
    if train_truncated or val_truncated or train_skipped or val_skipped:
        print(
            f"games truncated: {train_truncated + val_truncated:,} | "
            f"games skipped (<2 tokens): {train_skipped + val_skipped:,}"
        )
    print(f"tokenizer: whitespace | vocab: {len(tokenizer):,} (pad={tokenizer.pad_id}, unk={tokenizer.unk_id})")
    print(
        f"model: d_model={cfg.d_model} layers={cfg.n_layers} heads={cfg.n_heads} "
        f"d_ff={cfg.d_ff} max_seq_len={cfg.max_seq_len} dropout={cfg.dropout} | "
        f"params={model.num_parameters():,}"
    )
    print(
        f"training: batch_size={args.batch_size} steps/epoch={steps_per_epoch} "
        f"epochs={args.epochs} total_steps={total_steps}"
    )
    print(f"out_dir: {args.out_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )

    eval_max_batches = args.eval_batches if args.eval_batches and args.eval_batches > 0 else None
    best_val_loss = float("inf")
    last_val_loss: Optional[float] = None
    last_val_ppl: Optional[float] = None
    last_train_loss: Optional[float] = None
    train_tokens_seen = 0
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

    model.train()
    for epoch in range(1, args.epochs + 1):
        for x, y in train_loader:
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
                print(
                    f"step {global_step}/{total_steps} | epoch {epoch} | lr {lr:.2e} | "
                    f"train_loss {avg_loss:.4f} | ppl {math.exp(min(avg_loss, 50.0)):.1f} | "
                    f"tok/s {tok_per_sec:,.0f}",
                    flush=True,
                )
                window_start = time.time()
                window_loss_sum = 0.0
                window_tokens = 0

            if (
                val_loader is not None
                and args.eval_every > 0
                and global_step % args.eval_every == 0
            ):
                last_val_loss, last_val_ppl = evaluate(
                    model, val_loader, device, eval_max_batches
                )
                print(
                    f"  val step {global_step} | val_loss {last_val_loss:.4f} | "
                    f"val_ppl {last_val_ppl:.1f}",
                    flush=True,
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

        if global_step >= total_steps:
            break

    # Final validation and checkpoints.
    if val_loader is not None:
        last_val_loss, last_val_ppl = evaluate(model, val_loader, device, eval_max_batches)
        print(
            f"final val | val_loss {last_val_loss:.4f} | val_ppl {last_val_ppl:.1f}",
            flush=True,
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
        "model_config": asdict(cfg),
        "training_args": _jsonable_args(args),
        "tokenizer": {"type": "space", "vocab_size": len(tokenizer)},
        "games": {
            "loaded": len(lines),
            "train": len(train_ids),
            "val": len(val_ids),
            "truncated": train_truncated + val_truncated,
            "skipped": train_skipped + val_skipped,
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

    print(
        f"done: {global_step} step(s) in {elapsed_total:.1f}s | checkpoints in {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
