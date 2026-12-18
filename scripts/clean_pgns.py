#!/usr/bin/env python3
"""Clean Lichess PGN archives.

For every ``*.pgn.zst`` archive in the input directory this script:

* drops all PGN headers (tag pairs),
* drops all comments (``{...}`` eval/clock/text comments and ``;`` comments),
* drops variations (``(...)``, including nested ones),
* drops numeric NAGs (``$1`` ...) and evaluation glyphs (``!``, ``?``, ``?!`` ...),
* keeps the moves, move numbers, check/checkmate marks (``+``, ``#``), promotions
  and the result token (``1-0``, ``0-1``, ``1/2-1/2``, ``*``),
* writes one cleaned game per line (UTF-8) to ``<out-dir>/<file-id>.clean.pgn``
  (or ``.clean.pgn.zst`` with ``--compress``),
* records one manifest entry per source archive in ``manifest.json``, keyed by
  the source file's unique ID (the filename without ``.pgn.zst``).

Re-running the script skips archives whose manifest entry matches the source
and whose output file is present and intact. ``--only``, ``--limit-games`` and
``--out-dir`` are available for test runs; outputs from ``--limit-games`` are
marked ``"partial": true`` in the manifest and are not skipped on a full run.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import zstandard

PROJECT_ROOT = Path(__file__).resolve().parents[1]

logger = logging.getLogger(__name__)


def _configure_logging(level: int = logging.INFO) -> None:
    """Send this script's logs to the current stdout when run as a CLI."""
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    )
    logger.addHandler(handler)

_COMMENT_RE = re.compile(r"\{[^}]*\}", re.DOTALL)
_SEMICOLON_RE = re.compile(r";[^\n]*")
_VARIATION_RE = re.compile(r"\([^()]*\)", re.DOTALL)
_NAG_RE = re.compile(r"\$[0-9]+")
# Annotation glyphs: ! / ? marks plus common Unicode PGN annotation symbols.
# Deliberately excludes + and # (check / checkmate), which must be preserved.
_GLYPH_RE = re.compile(r"[!?□⩲⩱±∓∞⨀]+")
_WS_RE = re.compile(r"\s+")
_RESULT_RE = re.compile(r"(?:^|\s)(?:1-0|0-1|1/2-1/2|\*)$")

_STAT_KEYS = (
    "comments_removed",
    "variations_removed",
    "nags_removed",
    "glyphs_removed",
)


def clean_movetext(movetext: str) -> Tuple[str, Dict[str, int]]:
    """Clean one game's movetext and return ``(cleaned_text, counts)``."""
    counts = {key: 0 for key in _STAT_KEYS}

    text, n = _COMMENT_RE.subn(" ", movetext)
    counts["comments_removed"] += n
    text, n = _SEMICOLON_RE.subn(" ", text)
    counts["comments_removed"] += n

    # Variations may be nested; strip innermost ones until none remain.
    while True:
        text, n = _VARIATION_RE.subn(" ", text)
        if not n:
            break
        counts["variations_removed"] += n

    text, n = _NAG_RE.subn(" ", text)
    counts["nags_removed"] += n
    text, n = _GLYPH_RE.subn("", text)
    counts["glyphs_removed"] += n

    text = _WS_RE.sub(" ", text).strip()
    return text, counts


def iter_games(lines: Iterable[str]) -> Iterator[str]:
    """Yield each game's raw movetext (headers and separating blank lines skipped).

    Handles movetext wrapped over several lines as well as single-line movetext.
    """
    movetext: List[str] = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if movetext:
            if not line.strip():
                yield "\n".join(movetext)
                movetext = []
            else:
                movetext.append(line)
        else:
            if not line.strip() or line.lstrip().startswith("["):
                continue
            movetext.append(line)
    if movetext:
        yield "\n".join(movetext)


def _counting_lines(lines: Iterable[str], counter: Dict[str, int]) -> Iterator[str]:
    for line in lines:
        if line.startswith("[Event "):
            counter["event_headers"] += 1
        yield line


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def file_id_for(path: Path) -> str:
    name = path.name
    if name.endswith(".pgn.zst"):
        return name[: -len(".pgn.zst")]
    return path.stem


def output_path_for(out_dir: Path, file_id: str, compress: bool) -> Path:
    suffix = ".clean.pgn.zst" if compress else ".clean.pgn"
    return out_dir / (file_id + suffix)


def clean_archive(
    src: Path,
    dst: Path,
    compress: bool = False,
    limit_games: Optional[int] = None,
) -> Dict[str, object]:
    """Clean ``src`` into ``dst`` atomically and return statistics."""
    t0 = time.time()
    tmp = dst.with_name(dst.name + ".tmp")
    dctx = zstandard.ZstdDecompressor()

    games_seen = 0
    games_written = 0
    games_without_result = 0
    empty_games_skipped = 0
    totals = {key: 0 for key in _STAT_KEYS}
    events = {"event_headers": 0}

    with open(src, "rb") as fin, open(tmp, "wb") as raw_out:
        zout = None
        if compress:
            zout = zstandard.ZstdCompressor(level=3).stream_writer(raw_out, closefd=False)
            sink = zout
        else:
            sink = raw_out
        try:
            with dctx.stream_reader(fin) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8", newline="")
                for movetext in iter_games(_counting_lines(text_stream, events)):
                    if limit_games is not None and games_seen >= limit_games:
                        break
                    games_seen += 1
                    cleaned, counts = clean_movetext(movetext)
                    if not cleaned:
                        empty_games_skipped += 1
                        continue
                    if not _RESULT_RE.search(cleaned):
                        games_without_result += 1
                    for key in _STAT_KEYS:
                        totals[key] += counts[key]
                    sink.write((cleaned + "\n").encode("utf-8"))
                    games_written += 1
        finally:
            if zout is not None:
                zout.close()
    os.replace(tmp, dst)

    stats: Dict[str, object] = {
        "games": games_written,
        "comments_removed": totals["comments_removed"],
        "variations_removed": totals["variations_removed"],
        "nags_removed": totals["nags_removed"],
        "glyphs_removed": totals["glyphs_removed"],
        "games_without_result": games_without_result,
        "empty_games_skipped": empty_games_skipped,
        # Meaningful only for complete runs: with a game limit the parser may
        # have read one extra game's headers before stopping.
        "header_only_games": (
            None if limit_games is not None else max(0, events["event_headers"] - games_seen)
        ),
        "output_bytes": dst.stat().st_size,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    return stats


def _load_manifest(path: Path) -> Dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"manifest {path} is not a JSON object")
    return data


def _save_manifest(path: Path, manifest: Dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def _existing_entry_is_valid(
    entry: Optional[dict], src_sha: str, src: Path, dst: Path
) -> bool:
    if not entry or entry.get("partial"):
        return False
    if not dst.exists():
        return False
    if entry.get("source_sha256") != src_sha or entry.get("source_bytes") != src.stat().st_size:
        return False
    if entry.get("output_bytes") != dst.stat().st_size:
        return False
    return entry.get("output_sha256") == sha256_file(dst)


def _select_archives(in_dir: Path, only: Optional[List[str]]) -> List[Path]:
    archives = sorted(
        p for p in in_dir.glob("*.pgn.zst") if p.is_file() and ".clean." not in p.name
    )
    if not only:
        return archives
    wanted = set(only)
    selected = [
        p for p in archives if p.name in wanted or file_id_for(p) in wanted
    ]
    missing = wanted - {p.name for p in selected} - {file_id_for(p) for p in selected}
    if missing:
        raise SystemExit(f"Unknown file id(s): {', '.join(sorted(missing))}")
    return selected


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--in-dir", type=Path, default=PROJECT_ROOT / "data" / "lichess",
        help="directory containing source *.pgn.zst archives",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=PROJECT_ROOT / "data" / "lichess_clean",
        help="directory for cleaned files",
    )
    parser.add_argument(
        "--manifest", type=Path, default=None,
        help="JSON manifest path (default: <out-dir>/manifest.json)",
    )
    parser.add_argument(
        "--only", nargs="+", default=None, metavar="FILE_ID",
        help="process only these source file ids (or filenames)",
    )
    parser.add_argument(
        "--limit-games", type=int, default=None,
        help="only clean the first N games per archive (for testing)",
    )
    parser.add_argument(
        "--compress", action="store_true",
        help="write cleaned output as .pgn.zst instead of plain .pgn",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="re-clean even if a valid manifest entry already exists",
    )
    args = parser.parse_args(argv)
    _configure_logging()

    if args.limit_games is not None and args.limit_games < 1:
        parser.error("--limit-games must be positive")

    in_dir: Path = args.in_dir
    out_dir: Path = args.out_dir
    manifest_path: Path = args.manifest or (out_dir / "manifest.json")
    out_dir.mkdir(parents=True, exist_ok=True)

    archives = _select_archives(in_dir, args.only)
    if not archives:
        logger.error("No source archives found in %s", in_dir)
        return 1

    manifest = _load_manifest(manifest_path)
    skipped = 0
    processed = 0

    for src in archives:
        file_id = file_id_for(src)
        dst = output_path_for(out_dir, file_id, args.compress)
        src_sha = sha256_file(src)

        if not args.force and _existing_entry_is_valid(manifest.get(file_id), src_sha, src, dst):
            logger.info("skip: %s (already cleaned)", file_id)
            skipped += 1
            continue

        logger.info("clean: %s -> %s", file_id, dst.name)
        stats = clean_archive(src, dst, compress=args.compress, limit_games=args.limit_games)

        entry: Dict[str, object] = {
            "source": _display_path(src),
            "source_sha256": src_sha,
            "source_bytes": src.stat().st_size,
            "output": _display_path(dst),
            "output_sha256": sha256_file(dst),
            "compressed_output": bool(args.compress),
            "cleaned_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        entry.update(stats)
        if args.limit_games is not None:
            entry["partial"] = True
            entry["limit_games"] = args.limit_games
        else:
            entry["partial"] = False

        manifest[file_id] = entry
        _save_manifest(manifest_path, manifest)
        processed += 1

        summary = (
            "games={games:,} comments={comments_removed:,} glyphs={glyphs_removed:,} "
            "variations={variations_removed:,} nags={nags_removed:,} "
            "out_mib={out:.1f} time={elapsed_seconds:.1f}s"
        ).format(
            games=stats["games"],
            comments_removed=stats["comments_removed"],
            glyphs_removed=stats["glyphs_removed"],
            variations_removed=stats["variations_removed"],
            nags_removed=stats["nags_removed"],
            out=stats["output_bytes"] / (1024 * 1024),
            elapsed_seconds=stats["elapsed_seconds"],
        )
        logger.info("%s", summary)

    logger.info(
        "Done: %d archive(s) cleaned, %d skipped. Manifest: %s",
        processed,
        skipped,
        manifest_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
