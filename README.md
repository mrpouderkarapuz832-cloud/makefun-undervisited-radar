# Undervisited Radar: Rank the Next Roblox Breakout

Entry for the make.fun bounty "Undervisited Radar" ($500). Given one
snapshot of Roblox game records, the program ranks the games that are
still under 25,000 total visits by how likely they are to pass 100,000
visits within the thirty days after the snapshot, likeliest first, and
names at most ten of them.

## Run it

```sh
python3 main.py
```

For every case file it finds, the program reads
`$MAKEFUN_INPUT_DIR/<id>.in` (default `/input`) and writes
`$MAKEFUN_OUTPUT_DIR/<id>.out` (default `/output`) containing
`{"ranked": [...]}` — the picked game ids, or an empty list when the
week looks dead. Pure Python 3 standard library, no network, no
randomness, so two runs over the same input write identical bytes, and
a single case runs in a fraction of the two-second cap.

## Input format

One JSON object per case: `{"snapshot_date": ..., "games": [...]}`.
Each game record carries `id`, `name`, `creator`, `visits`,
`favorites`, `avg_session_min`, `days_since_release` and
`daily_visits` (the last fourteen days of visit counts, oldest first;
the brief's small example has seven counts and no creator). Only games
with `visits` below 25,000 may be picked.

## How it decides

The model works entirely inside the one snapshot it is given; nothing
is fitted or loaded from anywhere else.

1. **Read the week before the games.** The median slope of the daily
   log-counts of the established games (25,000+ visits) is the platform
   drift. In a week where the whole platform is sliding, growth stalls
   everywhere, so a strongly negative drift returns an empty list —
   the right answer for a week where nothing breaks out. The drift
   also caps the shortlist length (4 in a quiet week, 7 in a normal
   one, 10 in a viral one), because every extra wrong pick dilutes
   the score when only a few games actually break out.
2. **Describe each candidate.** Nine features cover the current daily
   level (mean of the last three days), the growth slope of the log
   counts and its late-window acceleration, the trend across the
   window, a penalty for a single-day spike shape, an old-age penalty
   past 45 days, banked visits, and the two staying-power signals the
   brief points at: the share of visits that became favorites, and
   the average session length.
3. **Compare with games that already made it.** The established games
   serve as prototypes. On features standardised over the snapshot, a
   Gaussian-weighted kNN similarity (mean kernel value over the twelve
   nearest prototypes) rewards candidates whose profile sits close to
   games that already crossed the line.
4. **Ask how much growth is still needed.** A "need" feature divides
   the remaining gap to 100,000 by thirty days at the current daily
   rate; a game that must multiply its rate eightfold is a worse bet
   than one that needs a doubling, whatever its shape.
5. **Blend and rank.** All eleven features are standardised over the
   candidate pool and combined with fixed weights (level, prototype
   similarity and inverse need carry the most weight; favorites ratio
   on its own turned out to be a weak signal and is weighted
   accordingly). The top scorers, up to the week's list length, are
   written out, ties broken by game id so the output is stable.

## Validation

Local grading over the thirteen public examples: 92 of 100 points,
12 of 13 cases passed — the brief's example, eight of the nine
practice weeks with breakouts, and all three weeks where nothing
broke out (answered with an empty list, as required).

## Files

- `main.py` — the whole entry: features, drift gate, prototype
  similarity, ranking, and the file I/O described above.
- `LICENSE` — MIT.
