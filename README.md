# BlessFormer

A decoder-only transformer for chess text, plus Lichess data tooling.

## Setup (virtual environment)

The project venv lives in `.venv/` (git-ignored). Recreate it with:

```
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.0.1"
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Use `.venv\Scripts\python.exe` instead of `py` for all commands below to run inside
the project venv (Python 3.9; `numpy<2` is pinned for the torch 2.0.1 CPU build).

## Layout

```
blessformer/
  __init__.py   # re-exports Transformer and TransformerConfig
  model/        # model package
    config.py   # TransformerConfig (+ small() preset): vocab_size defaults to 8192
    model.py    # GPT-style decoder-only transformer (causal self-attention, pre-norm blocks)
  training/     # training package
    tokenizer.py  # SpaceTokenizer: whitespace-only tokenisation, <pad>/<unk>
    dataset.py    # one-game-per-block dataset, truncation, padding/collation
    train.py      # CLI training loop for the small dataset (`py -m blessformer.training.train`)
scripts/
  download_lichess.ps1   # download Lichess PGN archives oldest-first up to a size target
  clean_pgns.py          # strip headers/comments/glyphs -> cleaned PGNs + manifest.json
tests/
  smoke_test.py          # shape / loss / causality / generation checks
  test_clean_pgns.py     # cleaner unit + end-to-end tests
  test_train.py          # tokenizer, dataset and tiny training CLI tests
  fixtures/              # real 2017-04 and 2026-11 Lichess games for future-format tests
docs/
  lichess_pgn_notes.md   # Lichess PGN format quirks & future-archive notes
data/
  lichess/               # downloaded PGN archives (created by the script)
  lichess_clean/         # cleaned PGNs + manifest.json (created by clean_pgns.py)
```

## The architecture

`Transformer` is a standard GPT-style language model:

- token + learned positional embeddings
- N pre-norm blocks: causal multi-head self-attention, then a GELU MLP, both with residual connections
- final LayerNorm and a linear head over the vocabulary (tied to the token embedding by default)

`generate()` uses a KV cache: after a one-time prefill over the prompt, each new
token only attends over cached keys/values instead of reprocessing the whole
sequence. Prompt + generated tokens must fit within `max_seq_len`.

Everything is driven by `TransformerConfig`. The defaults are a small model
(`d_model=512`, 8 layers, 8 heads, 1024 context) with **`vocab_size=8192`**, the
expected size of the final tokenizer. Because the vocabulary size is just a
config value, the same code works for a quick 64-token test model and for the
8192-token target.

Run the checks:

```
py tests/smoke_test.py
```

## Lichess data

The Lichess database is published monthly from 2013-01 onward. The download
script fetches the public file list, sorts it **earliest first** and downloads
monthly `.pgn.zst` archives (standard rated games) until the local total reaches
the target (default 1024 MiB). Each archive is verified against Lichess's
official SHA-256 checksum list, and partial downloads are resumed where
possible:

```
powershell -ExecutionPolicy Bypass -File scripts\download_lichess.ps1
# or with options:
powershell -ExecutionPolicy Bypass -File scripts\download_lichess.ps1 -TargetMiB 512 -OutDir .\data\lichess
```

It is safe to re-run: existing months are skipped. Progress is logged to
`data/lichess/download.log`. Files are zstd-compressed PGN; decompress with
`zstd -d` (or Python's `zstandard` package) before parsing.

## Cleaning PGNs

```
py scripts\clean_pgns.py                 # all archives in data/lichess -> data/lichess_clean
py scripts\clean_pgns.py --only lichess_db_standard_rated_2013-01 --limit-games 100 --out-dir .\sample
```

The cleaner drops headers, all comments (`{...}` eval/clock/text and `;` comments),
variations, numeric NAGs (`$1`...) and evaluation glyphs (`!`, `?`, `?!` ...), while
keeping moves, move numbers, `+`, `#`, promotions and the result token. Output is one
cleaned game per line as plain `.pgn` (use `--compress` for `.pgn.zst`). Every processed
archive is recorded in `data/lichess_clean/manifest.json` under its unique file id
(filename without `.pgn.zst`) with source/output hashes, counts and removal stats.
Re-runs skip already-cleaned archives; partial runs (`--limit-games`) are marked
`"partial": true` and get re-done on a full run. See `docs/lichess_pgn_notes.md` for
Lichess PGN quirks (clock comments, wrapped movetext, newer headers, etc.).

Tests: `py tests\test_clean_pgns.py`.

## Training on the small dataset

`blessformer.training.train` (run as `py -m blessformer.training.train`) trains on the
**complete cleaned corpus** in a data directory (17 files, 7,287,427 games, 2.84 GiB in
`data/lichess_clean`) streamed file-by-file, with **whitespace-only tokenisation**:

- `--data-dir` selects the input directory (default `data/lichess_clean`); all
  `*.clean.pgn` files in it are iterated (sorted by name). The corpus is not loaded into
  memory: games are streamed one line at a time, with a `--shuffle-buffer` (default
  50,000 games) for shuffling each epoch.
- `--model-name` names the model/run (default `small`); checkpoints default to
  `data/checkpoints/<model-name>/` (override with `--out-dir`) and the name is stored in
  the checkpoints and `config.json`. Saved files: `last.pt`, `best.pt`, `vocab.json`,
  `vocab_meta.json`, `config.json`.
- Each block is **one complete chess game**. Inputs are `tokens[:-1]`, targets are
  `tokens[1:]`; a batch is right-padded with `<pad>` on inputs and `-100` (ignored by
  loss) on targets. Games longer than `max_seq_len + 1` tokens are truncated.
- Vocabulary is built once from the training split of the whole corpus: `<pad>`=0,
  `<unk>`=1, then observed whitespace tokens by frequency, capped at 8192
  (`--max-vocab-size`). It is cached in the output directory (`vocab.json` +
  `vocab_meta.json`) and reused when data/args match; `--rebuild-vocab` forces a rescan.
- Train/validation split is a deterministic per-game hash (`--val-fraction`, default
  0.02). Validation uses the same streaming iterator, capped by `--eval-batches`
  (default 50; 0 = all validation games).
- Default model is `TransformerConfig.small`: 4 layers, `d_model=128`, 4 heads,
  `d_ff=512`, `max_seq_len=512` (~1.84M params); individual fields can be overridden
  from the CLI.

```
py -m blessformer.training.train --data-dir data/lichess_clean --model-name small-v1
# quick smoke run:
py -m blessformer.training.train --data-dir data/lichess_clean --model-name smoke --max-games 200 --max-steps 5 --batch-size 8 --log-every 1 --eval-every 0 --out-dir data\checkpoints\smoke
```

Training uses AdamW, cosine LR with warmup, grad clipping, periodic validation and
saves checkpoints under the named model directory (git-ignored via `data/`).

Tests: `py tests\test_train.py`.
