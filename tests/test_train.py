"""Tests for the space tokenizer, one-game-per-block dataset, and training CLI.

Run with:  py tests/test_train.py
"""

import contextlib
import io
import json
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from blessformer import Transformer, TransformerConfig  # noqa: E402
from blessformer.training import train as train_mod  # noqa: E402
from blessformer.training.dataset import (  # noqa: E402
    build_game_ids,
    collate_games,
    read_lines,
    split_lines,
)
from blessformer.training.tokenizer import SpaceTokenizer  # noqa: E402


def test_tokenizer() -> None:
    tok = SpaceTokenizer.build([["a", "b", "a"], ["c", "b"]], max_vocab_size=4)
    assert tok.vocab == ["<pad>", "<unk>", "a", "b"], tok.vocab
    assert tok.pad_id == 0 and tok.unk_id == 1
    assert tok.encode(["a", "zzz", "b"]) == [2, 1, 3]
    assert tok.decode([0, 2, 1, 3]) == ["a", "<unk>", "b"]

    # Whitespace-only tokenisation (tabs/newlines/multiple spaces all split).
    assert SpaceTokenizer.tokenize("1. e4\te5  2. Nf3\n") == ["1.", "e4", "e5", "2.", "Nf3"]

    # No cap keeps every observed token; save/load round-trips.
    full = SpaceTokenizer.build([["x", "y"], ["x"]], max_vocab_size=None)
    assert full.vocab == ["<pad>", "<unk>", "x", "y"], full.vocab
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp) / "vocab.json"
        full.save(p)
        loaded = SpaceTokenizer.load(p)
        assert loaded.vocab == full.vocab


def test_dataset_helpers() -> None:
    tok = SpaceTokenizer.build([["1.", "e4", "e5"]], max_vocab_size=None)
    lines = ["1. e4 e5", "1.", "1. e4 e5"]

    # max_seq_len=1 -> limit=2 tokens: longer games are truncated; <2 tokens skipped.
    games, truncated, skipped = build_game_ids(tok, lines, max_seq_len=1)
    assert truncated == 2 and skipped == 1, (truncated, skipped)
    assert games == [[2, 3], [2, 3]], games

    # One block per game: inputs are ids[:-1], targets ids[1:], pad ignored in loss.
    x, y = collate_games([[1, 2, 3], [4, 5]], pad_id=0)
    assert x.tolist() == [[1, 2], [4, 0]], x.tolist()
    assert y.tolist() == [[2, 3], [5, -100]], y.tolist()

    # Deterministic split.
    train_a, val_a = split_lines([str(i) for i in range(50)], val_fraction=0.2, seed=7)
    train_b, val_b = split_lines([str(i) for i in range(50)], val_fraction=0.2, seed=7)
    assert (train_a, val_a) == (train_b, val_b)
    assert len(val_a) == 10 and len(train_a) == 40
    assert set(train_a).isdisjoint(val_a) and set(train_a) | set(val_a) == {str(i) for i in range(50)}
    train_all, val_none = split_lines(["a", "b", "c"], val_fraction=0.0)
    assert len(train_all) == 3 and val_none == []


def test_training_cli_tiny() -> None:
    base_games = [
        "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 1-0",
        "1. d4 d5 2. c4 e6 3. Nc3 Nf6 0-1",
        "1. e4 c5 2. Nf3 d6 3. d4 cxd4 1-0",
        "1. d4 Nf6 2. c4 g6 3. Nc3 Bg7 1/2-1/2",
    ]
    games = [base_games[i % len(base_games)] for i in range(24)]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        data_path = tmp_path / "games.clean.pgn"
        data_path.write_text("\n".join(games) + "\n", encoding="utf-8")
        out_dir = tmp_path / "out"

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = train_mod.main([
                "--data", str(data_path),
                "--out-dir", str(out_dir),
                "--val-fraction", "0.25",
                "--max-vocab-size", "200",
                "--max-seq-len", "24",
                "--d-model", "16",
                "--n-layers", "1",
                "--n-heads", "2",
                "--d-ff", "32",
                "--dropout", "0.0",
                "--batch-size", "4",
                "--epochs", "1",
                "--max-steps", "3",
                "--lr", "0.001",
                "--log-every", "1",
                "--eval-every", "2",
                "--eval-batches", "2",
                "--seed", "1",
                "--device", "cpu",
            ])
        assert rc == 0, buf.getvalue()
        assert (out_dir / "last.pt").exists()
        assert (out_dir / "best.pt").exists()
        assert (out_dir / "vocab.json").exists()
        assert (out_dir / "config.json").exists()

        summary = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
        assert summary["steps"] == 3
        assert summary["games"]["train"] == 18 and summary["games"]["val"] == 6
        assert summary["model_config"]["vocab_size"] == len(
            json.loads((out_dir / "vocab.json").read_text(encoding="utf-8"))["vocab"]
        )
        assert summary["val_loss"] is not None and summary["val_perplexity"] is not None
        assert summary["best_val_loss"] is not None

        ckpt = torch.load(out_dir / "last.pt", map_location="cpu")
        assert ckpt["step"] == 3 and ckpt["epoch"] == 1
        assert ckpt["vocab"][:2] == ["<pad>", "<unk>"]
        model = Transformer(TransformerConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor([[2, 3, 4]]))
        assert logits.shape == (1, 3, len(ckpt["vocab"])), logits.shape

        # read_lines respects max_games.
        assert len(read_lines(data_path)) == 24
        assert len(read_lines(data_path, max_games=5)) == 5


def main() -> None:
    test_tokenizer()
    test_dataset_helpers()
    test_training_cli_tiny()
    print("All train tests passed.")


if __name__ == "__main__":
    main()
