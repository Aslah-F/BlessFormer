# Future-format fixtures

`lichess_future_sample.pgn` holds two real games extracted from newer official Lichess
standard archives on 2026-12-18 (first bytes of each archive fetched with an HTTP range
request and partially zstd-decompressed):

| Game | Archive | Source | Why it is here |
|---|---|---|---|
| `lHKEYATm` | 2017-04 | <https://database.lichess.org/standard/lichess_db_standard_rated_2017-04.pgn.zst> | First month with `[%clk ...]` clock comments; also has `[%eval ...]` comments and `?!`/`??` glyphs; old header set (no `Date`/`Round`) and old `Site` URL form (`https://lichess.org/<id>`). |
| `cfFlkzuA` | 2026-11 | <https://database.lichess.org/standard/lichess_db_standard_rated_2026-11.pgn.zst> | Current format: `Date`/`Round` tags, new `Site` URL form (`https://lichess.org/game/<id>`), `[%eval ...]` + `[%clk ...]` comments, and `?!`/`??` glyphs. |

`lichess_future_sample.clean.pgn` is the expected cleaner output for these two games
(one cleaned game per line).
