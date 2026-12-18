# Lichess database notes (for current and future archives)

Checked 2026-12-18 against <https://database.lichess.org/> and the exporter code at
<https://github.com/lichess-org/database> (`src/main/scala/Games.scala`,
`src/main/scala/lila/game/PgnDump.scala`, `src/main/scala/lila/analyse/Annotator.scala`).

## Export basics

- Monthly archives per variant (standard, chess960, antichess, atomic, ...), zstd-compressed
  `.pgn.zst`, CC0 licensed. Standard archives contain rated standard games only.
- `https://database.lichess.org/<variant>/list.txt` lists files newest-first;
  `sha256sums.txt` has official checksums. Uncompressed size is roughly 7.1x the archive.
- Zstd archives are partially decompressable: a partial file yields the games at its start.
- A current standard archive is much bigger than the 2013-2014 files in this repo (100+ MiB
  compressed per month).

## PGN content and how it changes over time

- **Tags**: current exports emit `Event`, `Site`, `Date`, `Round`, `White`, `Black`,
  `Result`, `UTCDate`, `UTCTime`, `WhiteElo`, `BlackElo`, optional `WhiteRatingDiff` /
  `BlackRatingDiff`, optional `WhiteTitle` / `BlackTitle` (including `"BOT"`), `ECO`,
  `Opening`, `TimeControl` (`"-"` when there is no clock), `Termination`.
  - Files up to December 2020 are missing `Round`, `Date`, and sometimes black move
    numbers after comments (official known issue; our 2013-01 sample has no `Date`/`Round`).
  - `Site` URLs differ by era: older files use `https://lichess.org/<id>`, newer ones
    `https://lichess.org/game/<id>`. The 8-character game id is the last URL component.
  - `Termination` values include `Normal`, `Time forfeit`, `Rules infraction`, `Unknown`,
    `Insufficient material`, `Unterminated`, `Abandoned`; `Result` can be `*` for
    unfinished games. Unrated/aborted games can lack one or both rating-diff tags.
  - `WhiteElo`/`BlackElo` are Glicko2 ratings and can be `"?"`.
- **Analysis comments and glyphs**: the site says about 6% of standard games include
  Stockfish eval comments `{ [%eval 2.35] }` or `{ [%eval #-4] }` (White's point of view).
  Analysed games also carry judgment glyphs on moves (`!`, `?`, `?!`, `??`, ...).
  Early archives (our current 2013-2014 set) have a much lower share (518 of 121,332
  games in 2013-01) and only eval comments.
- **Clock comments**: since **April 2017** standard games carry `{ [%clk 0:03:00] }`
  comments on moves (HH:MM:SS). Older archives have none.
- **Draw offers**: `{ White offers draw }` / `{ Black offers draw }` comments can appear.
- **Comment merging**: the exporter joins adjacent analysis comments, so one `{ ... }`
  block can contain several `[%eval ...] [%clk ...]` entries.
- **Wrapping**: PGN movetext can be wrapped over several lines (80-column PGN style);
  old files in this repo happen to put a whole game on one line.
- **Other PGN features** the current exporter does not emit but a cleaner can meet in
  third-party or future PGNs: `;` line comments, nested variations `(...)`, numeric NAGs
  `$1`..., `%` escape lines.

## Cleaner behaviour (`scripts/clean_pgns.py`)

- Removes all tag pairs/headers, comments (`{...}` and `;...`), variations (including
  nested), numeric NAGs (`$n`), and move evaluation glyphs (`!`, `?`, and common Unicode
  annotation symbols).
- Keeps SAN moves, move numbers, check `+`, checkmate `#`, promotions (`=Q`), castling,
  and the result token (`1-0`, `0-1`, `1/2-1/2`, `*`).
- Writes one cleaned game per line and records per-archive stats in a manifest JSON keyed
  by source file id (`<name without .pgn.zst>`), including source/output hashes, game
  counts and number of removed items.
