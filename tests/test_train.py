"""Tests for the space tokenizer, streaming dataset helpers, and training CLI.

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
    collate_games,
    discover_data_files,
    encode_line,
    is_val_game,
    iter_corpus,
)
from blessformer.training.tokenizer import SpaceTokenizer  # noqa: E402


def test_tokenizer() -> None:
    tok = SpaceTokenizer.build([["a", "b", "a"], ["c", "b"]], max_vocab_size=4)
    assert tok.vocab == ["<pad>", "<unk>", "a", "b"], tok.vocab
    assert tok.pad_id == 0 and tok.unk_id == 1
    assert tok.encode(["a", "zzz", "b"]) == [2, 1, 3]
    assert tok.decode([0, 2, 1, 3]) == ["a", "<unk>", "b"]

    # Whitespace-only tokenisation (tabs/newlines/multiple spaces all split);
    # move numbers and results stay ordinary whitespace tokens.
    assert SpaceTokenizer.tokenize("1. e4\te5  2. Nf3 1-0\n") == [
        "1.", "e4", "e5", "2.", "Nf3", "1-0",
    ]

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
    line = "1. e4 e5"

    # max_seq_len=1 -> limit=2 tokens: longer games are truncated; <2 tokens skipped.
    ids, truncated = encode_line(tok, line, max_seq_len=1)
    assert truncated is True
    assert ids == tok.encode(SpaceTokenizer.tokenize(line))[:2], ids
    none_ids, trunc2 = encode_line(tok, "1.", max_seq_len=1)
    assert none_ids is None and trunc2 is False

    # One block per game: inputs are ids[:-1], targets ids[1:], pad ignored in loss.
    x, y = collate_games([[1, 2, 3], [4, 5]], pad_id=0)
    assert x.tolist() == [[1, 2], [4, 0]], x.tolist()
    assert y.tolist() == [[2, 3], [5, -100]], y.tolist()

    # Deterministic hash-based validation split (~val_fraction of games).
    assert not any(is_val_game(0, i, 0.0, seed=1) for i in range(100))
    flags = [is_val_game(i // 17, i % 17, 0.1, seed=1) for i in range(20_000)]
    assert flags == [is_val_game(i // 17, i % 17, 0.1, seed=1) for i in range(20_000)]
    assert 1700 <= sum(flags) <= 2300, sum(flags)
    assert any(is_val_game(0, i, 0.1, seed=1) != is_val_game(0, i, 0.1, seed=2) for i in range(200))

    # Directory discovery and streaming corpus.
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        d = tmp_path / "clean"
        d.mkdir()
        (d / "b.clean.pgn").write_text("1. e4 e5 1-0\n\n1. d4 d5 0-1\n", encoding="utf-8")
        (d / "a.clean.pgn").write_text("1. c4 e5 1/2-1/2\n", encoding="utf-8")
        (d / "manifest.json").write_text("{}", encoding="utf-8")
        files = discover_data_files(d)
        assert [p.name for p in files] == ["a.clean.pgn", "b.clean.pgn"]
        rows = list(iter_corpus(files))
        assert rows == [
            (0, 0, "1. c4 e5 1/2-1/2"),
            (1, 0, "1. e4 e5 1-0"),
            (1, 1, "1. d4 d5 0-1"),
        ], rows
        assert list(iter_corpus(files, max_games=2)) == rows[:2]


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
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "games.clean.pgn").write_text(
            "\n".join(games) + "\n", encoding="utf-8"
        )
        out_dir = tmp_path / "out"

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = train_mod.main([
                "--data-dir", str(data_dir),
                "--model-name", "tiny-test",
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
        assert (out_dir / "vocab_meta.json").exists()
        assert (out_dir / "config.json").exists()

        summary = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
        assert summary["model_name"] == "tiny-test"
        assert summary["steps"] == 3
        assert summary["games"]["loaded"] == 24
        assert summary["games"]["train"] + summary["games"]["val"] == 24
        assert summary["games"]["val"] > 0 and summary["games"]["train"] > 0
        assert summary["files"] == ["games.clean.pgn"]
        assert summary["vocab_cached"] is False
        assert summary["data_dir"] == str(data_dir)

        vocab = json.loads((out_dir / "vocab.json").read_text(encoding="utf-8"))["vocab"]
        assert summary["model_config"]["vocab_size"] == len(vocab)
        assert vocab[:2] == ["<pad>", "<unk>"]
        assert summary["val_loss"] is not None and summary["val_perplexity"] is not None
        assert summary["best_val_loss"] is not None

        ckpt = torch.load(out_dir / "last.pt", map_location="cpu")
        assert ckpt["step"] == 3 and ckpt["epoch"] == 1
        assert ckpt["model_name"] == "tiny-test"
        assert ckpt["vocab"][:2] == ["<pad>", "<unk>"]
        model = Transformer(TransformerConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor([[2, 3, 4]]))
        assert logits.shape == (1, 3, len(ckpt["vocab"])), logits.shape

        # Second run with the same data/output reuses the cached vocabulary.
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            rc2 = train_mod.main([
                "--data-dir", str(data_dir),
                "--model-name", "tiny-test",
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
                "--max-steps", "1",
                "--eval-every", "0",
                "--seed", "1",
                "--device", "cpu",
            ])
        assert rc2 == 0, buf2.getvalue()
        assert "cached" in buf2.getvalue(), buf2.getvalue()
        summary2 = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
        assert summary2["vocab_cached"] is True

        # Missing data directory is logged as an error and returns 1.
        bad = io.StringIO()
        with contextlib.redirect_stdout(bad):
            assert train_mod.main(["--data-dir", str(tmp_path / "nope"), "--out-dir", str(out_dir)]) == 1
        assert "data directory not found" in bad.getvalue(), bad.getvalue()


def main() -> None:
    test_tokenizer()
    test_dataset_helpers()
    test_training_cli_tiny()
    print("All train tests passed.")


if __name__ == "__main__":
    main()
