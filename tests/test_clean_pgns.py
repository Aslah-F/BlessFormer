"""Tests for scripts/clean_pgns.py.

Run with:  py tests/test_clean_pgns.py
"""

import contextlib
import io
import json
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import zstandard  # noqa: E402

import clean_pgns  # noqa: E402


SAMPLE_PGN = """\
[Event "Rated Classical game"]
[Site "https://lichess.org/abcd1234"]
[White "Alice"]
[Black "Bob"]
[Result "1-0"]
[WhiteTitle "BOT"]
[TimeControl "300+0"]
[Termination "Normal"]

1. e4 { [%eval 0.17] [%clk 0:03:00] } 1... e6 $1 2. Bc4?! (2. d4 d5 (2... exd5)) 2... d5??
3. exd5 ; this is a semicolon comment
3... exd5 4. Qh5+ Nc6 5. Qxf7# 1-0

[Event "Rated Blitz game"]
[Site "https://lichess.org/efgh5678"]
[White "Carol"]
[Black "Dave"]
[Result "1/2-1/2"]

1. d4 d5 2. c4 { [%eval #-4] Draw offer text } 2... e6 1/2-1/2
"""


def _zst(data: bytes) -> bytes:
    return zstandard.ZstdCompressor().compress(data)


def _unzst(data: bytes) -> str:
    with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)) as reader:
        return reader.read().decode("utf-8")


def test_clean_movetext() -> None:
    raw = (
        "1. e4 { [%eval 0.2] [%clk 0:03:00] } 1... e6 $1 2. Bc4?! (2. d4 d5) "
        "2... d5?? 3. exd5 ; ignore this\n 3... exd5 4. Qh5+ Nc6 5. Qxf7# 1-0"
    )
    cleaned, counts = clean_pgns.clean_movetext(raw)
    assert cleaned == (
        "1. e4 1... e6 2. Bc4 2... d5 3. exd5 3... exd5 4. Qh5+ Nc6 5. Qxf7# 1-0"
    ), cleaned
    assert counts == {
        "comments_removed": 2,
        "variations_removed": 1,
        "nags_removed": 1,
        "glyphs_removed": 2,
    }, counts

    # Nested variations are removed completely.
    nested, counts = clean_pgns.clean_movetext("1. e4 (1. d4 d5 (1... Nf6)) 1... e5 1-0")
    assert nested == "1. e4 1... e5 1-0", nested
    assert counts["variations_removed"] == 2

    # Check / mate marks and promotions survive; stray evaluation marks vanish.
    keep, _ = clean_pgns.clean_movetext("1. e8=Q+! 1... Kd7?? 2. Qe7# 1-0")
    assert keep == "1. e8=Q+ 1... Kd7 2. Qe7# 1-0", keep


def test_iter_games() -> None:
    lines = SAMPLE_PGN.splitlines()
    games = list(clean_pgns.iter_games(lines))
    assert len(games) == 2, games
    assert games[0].startswith("1. e4 { [%eval 0.17]")
    assert games[0].endswith("5. Qxf7# 1-0")
    assert "\n3. exd5 ; this is a semicolon comment\n" in games[0]
    assert games[1] == (
        "1. d4 d5 2. c4 { [%eval #-4] Draw offer text } 2... e6 1/2-1/2"
    ), games[1]


def test_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        in_dir = tmp_path / "in"
        out_dir = tmp_path / "out"
        in_dir.mkdir()
        file_id = "lichess_db_standard_rated_2099-01"
        (in_dir / f"{file_id}.pgn.zst").write_bytes(_zst(SAMPLE_PGN.encode("utf-8")))
        manifest_path = out_dir / "manifest.json"

        def run(*extra: str) -> None:
            argv = [
                "--in-dir", str(in_dir),
                "--out-dir", str(out_dir),
                "--manifest", str(manifest_path),
                *extra,
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                assert clean_pgns.main(argv) == 0

        # First full run.
        run()
        out_file = out_dir / f"{file_id}.clean.pgn"
        assert out_file.exists()
        lines = out_file.read_text(encoding="utf-8").splitlines()
        assert lines == [
            "1. e4 1... e6 2. Bc4 2... d5 3. exd5 3... exd5 4. Qh5+ Nc6 5. Qxf7# 1-0",
            "1. d4 d5 2. c4 2... e6 1/2-1/2",
        ], lines

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert list(manifest.keys()) == [file_id], manifest
        entry = manifest[file_id]
        assert entry["games"] == 2
        assert entry["comments_removed"] == 3
        assert entry["glyphs_removed"] == 2
        assert entry["nags_removed"] == 1
        assert entry["variations_removed"] == 2
        assert entry["games_without_result"] == 0
        assert entry["partial"] is False
        assert entry["compressed_output"] is False
        assert "BOT" not in out_file.read_text(encoding="utf-8")

        # Re-run: skipped, manifest untouched.
        before = manifest_path.read_text(encoding="utf-8")
        mtime = out_file.stat().st_mtime_ns
        run()
        assert manifest_path.read_text(encoding="utf-8") == before
        assert out_file.stat().st_mtime_ns == mtime

        # Partial test run in a separate directory is marked partial.
        sample_out = tmp_path / "sample_out"
        with contextlib.redirect_stdout(io.StringIO()):
            assert clean_pgns.main([
                "--in-dir", str(in_dir),
                "--out-dir", str(sample_out),
                "--limit-games", "1",
            ]) == 0
        sample_manifest = json.loads((sample_out / "manifest.json").read_text(encoding="utf-8"))
        assert sample_manifest[file_id]["partial"] is True
        assert sample_manifest[file_id]["games"] == 1
        assert len((sample_out / f"{file_id}.clean.pgn").read_text(encoding="utf-8").splitlines()) == 1

        # Compressed output.
        zip_out = tmp_path / "zip_out"
        run_zip = [
            "--in-dir", str(in_dir),
            "--out-dir", str(zip_out),
            "--compress",
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            assert clean_pgns.main(run_zip) == 0
        zip_file = zip_out / f"{file_id}.clean.pgn.zst"
        assert zip_file.read_bytes().startswith(b"\x28\xb5\x2f\xfd")
        assert _unzst(zip_file.read_bytes()).splitlines() == lines
        zip_manifest = json.loads((zip_out / "manifest.json").read_text(encoding="utf-8"))
        assert zip_manifest[file_id]["compressed_output"] is True


def test_future_fixture() -> None:
    fixtures = ROOT / "tests" / "fixtures"
    raw = (fixtures / "lichess_future_sample.pgn").read_bytes()
    expected_clean = (fixtures / "lichess_future_sample.clean.pgn").read_text(encoding="utf-8")
    # Sanity-check the fixture really represents newer Lichess PGNs.
    assert b"[%clk " in raw and b"[%eval " in raw
    assert b'[Date "' in raw and b"https://lichess.org/game/" in raw
    assert b"??" in raw or b"?!" in raw

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        in_dir = tmp_path / "in"
        out_dir = tmp_path / "out"
        in_dir.mkdir()
        file_id = "lichess_db_standard_rated_future_sample"
        (in_dir / f"{file_id}.pgn.zst").write_bytes(_zst(raw))

        with contextlib.redirect_stdout(io.StringIO()):
            assert clean_pgns.main([
                "--in-dir", str(in_dir),
                "--out-dir", str(out_dir),
            ]) == 0

        cleaned = (out_dir / f"{file_id}.clean.pgn").read_text(encoding="utf-8")
        assert cleaned == expected_clean, cleaned
        lines = cleaned.splitlines()
        assert len(lines) == 2
        assert not any(ch in cleaned for ch in "{}!?[]"), cleaned
        assert "+" in cleaned  # checks survive (the synthetic test covers '#')

        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        entry = manifest[file_id]
        assert entry["games"] == 2
        assert entry["comments_removed"] == 104
        assert entry["glyphs_removed"] == 13
        assert entry["games_without_result"] == 0


def main() -> None:
    test_clean_movetext()
    test_iter_games()
    test_end_to_end()
    test_future_fixture()
    print("All clean_pgns tests passed.")


if __name__ == "__main__":
    main()
