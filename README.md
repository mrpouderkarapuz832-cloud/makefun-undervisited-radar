# Undervisited Radar: Rank the Next Roblox Breakout

Entry for the [make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500): given one snapshot of Roblox games, rank the under-25,000-visit
games most likely to pass 100,000 visits within the next 30 days.

## Run it

```sh
python3 main.py
```

The program reads `$MAKEFUN_INPUT_DIR/<id>.in` (default `/input`) and
writes `$MAKEFUN_OUTPUT_DIR/<id>.out` (default `/output`) as
`{"ranked": [...]}` — at most 10 eligible game ids, likeliest first, or
an empty list when no game looks like a breakout. Pure Python 3
standard library, no network, no randomness; two runs write identical
bytes. A case takes ~0.3 s, far inside the 2 s cap.

## Model

Gaussian-weighted kNN over prototype games, on 33 features per game
(level, growth, shape and quality signals from the 14 daily visit
counts, the favorites ratio and the session length — see `feats()` in
`main.py`):

- Features are standardized with the training-set mean / population std.
- Prototypes: all 68 breakout games from the 12 public practice
  snapshots, kept as-is, plus 400 k-means cluster centres (k=400,
  seed=2) summarizing the 3540 non-breakout games; a centre's weight is
  its cluster size, a breakout's weight is 1.
- A game's score is the weighted share of breakouts among its 30
  nearest prototypes, weights `exp(-0.05 * squared distance) * weight`.
- Picks: games with score >= 0.2, by score desc then id asc, at most 10.
  No game at or above 0.2 gives an empty list — the correct answer for
  a week where nothing breaks out.

All prototypes, means and standard deviations are embedded as literals
in `main.py` (4-decimal rounding); the entry reads no external data
file.

## Validation (official checker, 13 public examples)

| case | score | bar | result |
|------|------:|----:|--------|
| ex1  | 1.000 | 1.0 | pass — picks `["g114"]` as expected |
| p01  | 0.000 | 0.4 | fail (known hard case; no pick clears 0.2) |
| p02  | 0.613 | 0.4 | pass |
| p03  | 0.469 | 0.4 | pass |
| p04  | 0.553 | 0.4 | pass |
| p05  | 0.637 | 0.4 | pass |
| p06  | 0.684 | 0.4 | pass |
| p07  | 0.646 | 0.4 | pass |
| p08  | 0.727 | 0.4 | pass |
| p09  | 0.624 | 0.4 | pass |
| p10  | 1.000 | 0.4 | pass — empty list, nothing broke out |
| p11  | 1.000 | 0.4 | pass — empty list, nothing broke out |
| p12  | 1.000 | 0.4 | pass — empty list, nothing broke out |

12/13 passed; mean score 0.69 over all 13 (0.66 over the 12 practice
snapshots). Leave-one-case-out validation of the same design before
fitting on all 12 snapshots: mean 0.62, 11/12 passed bar 0.4. Slowest
single case 0.31 s (cap 2 s); repeated runs are byte-identical.

## Files

- `main.py` — the whole entry (features, kNN, I/O, embedded prototypes).
- `LICENSE` — MIT.
- `.makefun/owner.json` — claim file naming the entry's payout wallet.
