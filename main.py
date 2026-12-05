#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot per case from $MAKEFUN_INPUT_DIR/<id>.in and writes
$MAKEFUN_OUTPUT_DIR/<id>.out holding {"ranked": [...]}: up to ten games
that are still under 25,000 visits and look most likely to reach 100,000
visits within thirty days, likeliest first.

Method, in short:

* Week type first.  The median log slope of the established games
  (25,000+ visits) is the platform drift.  When the whole platform is
  sliding fast, no under-visited game is on its way to 100,000 and the
  answer is an empty list; the drift also sets how long the shortlist
  may be, because extra wrong picks dilute the score in quiet weeks.
* Every candidate is described by features for its current daily level,
  its growth slope over the days it has actually been alive (the
  "active" window, starting at its first non-zero day, so a launch's
  leading zeros cannot fake a slope), the shape of its daily counts,
  its age, and two staying-power signals (share of visits that became
  favorites, average session length).
* Two shape features guard against the classic trap of this data: a
  game that sat flat for eleven days and then spiked for a day or two.
  The spike ratio (biggest of the last four days over the median of
  the days before) and the jump ratio (last-three-days mean over that
  same median) penalise it, and when the jump is extreme the current
  level is shrunk back towards the pre-spike median before it is used.
* Two projection features extrapolate the active slope, capped, over
  the next thirty days: one where growth stops after twelve days and
  the level then holds, one where it runs the whole month.  Together
  with the plain "need" feature (how many times its current daily
  rate a game must multiply the remaining gap to 100,000 by) they
  reward games whose observed growth is actually enough.
* Games in the same snapshot that already sit at or above 25,000
  visits act as reference prototypes.  A Gaussian-weighted kNN
  similarity between a candidate and its nearest prototypes rewards
  candidates whose profile resembles games that already made it.
* All features are standardised inside the snapshot (over the
  candidates, except the prototype similarity, which is built from
  features standardised over the whole snapshot) and combined with
  fixed weights calibrated by an offline search over the twelve
  public practice snapshots; the top games by that score, up to the
  week's list length, are the answer.

Pure Python 3 standard library, no network, no randomness: two runs
over the same input write identical bytes.
"""

import json
import math
import os
import sys

ELIGIBLE_BELOW = 25000      # candidates must have fewer visits than this
TARGET = 100000.0           # visits a breakout must reach
HORIZON = 30                # days after the snapshot
MAX_PICKS = 10

DRIFT_GATE = -0.021         # platform drift below this: call it a dead week
TIER_QUIET = -0.008         # drift at or below this: short list
TIER_VIRAL = 0.01           # drift above this: full list
PICKS_QUIET = 3
PICKS_NORMAL = 5
PICKS_VIRAL = 10

NEIGHBOURS = 12             # prototypes used per candidate
KERNEL_DEN = 13.5           # Gaussian kernel denominator (2 * h^2)

# Weights for the standardised candidate features, in the order built
# by raw_features() plus the prototype similarity appended in
# rank_snapshot():
#   corrected log level, active slope, full slope, favorites ratio,
#   session, log visits, inverse need, 12-day projection, 30-day
#   projection, spike penalty, jump penalty, acceleration, volatility
#   penalty, old-age term, slope x session, raw log recent level,
#   prototype similarity
WEIGHTS = [1.175, 0.977, 0.673, 0.743, -0.399, 0.133, 1.075, -0.583,
           1.321, 0.708, 0.555, 0.046, 0.737, -0.212, 0.382, -0.506,
           0.931]


def log1p_series(daily):
    return [math.log1p(max(0, d)) for d in daily]


def lin_slope(values):
    """Least-squares slope of values against 0..n-1."""
    n = len(values)
    if n < 2:
        return 0.0
    mean_x = (n - 1) / 2.0
    mean_y = sum(values) / n
    num = 0.0
    den = 0.0
    for i, v in enumerate(values):
        dx = i - mean_x
        num += dx * (v - mean_y)
        den += dx * dx
    if den == 0.0:
        return 0.0
    return num / den


def median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2.0


def projection(visits, level, slope_act, grow_days):
    """Log10 of the projected visit total after HORIZON days if the
    daily level grows at the (capped) active slope for grow_days and
    then holds flat."""
    s = min(max(slope_act, 0.0), 0.35)
    total = visits
    for t in range(1, HORIZON + 1):
        total += level * math.exp(s * min(t, grow_days))
    return math.log10(total)


def raw_features(game):
    """Sixteen raw features for one game record; tolerant of the short
    example format (7 daily counts, no creator field)."""
    daily = [float(d) for d in game.get("daily_visits") or [0]]
    visits = float(game.get("visits", 0))
    favorites = float(game.get("favorites", 0))
    session = float(game.get("avg_session_min", 0.0))
    age_days = float(game.get("days_since_release", 1))

    n = len(daily)
    recent = daily[-3:] if n >= 3 else daily
    recent_mean = sum(recent) / len(recent)

    logs = log1p_series(daily)
    slope = lin_slope(logs)

    # The active window starts at the first non-zero day: a game
    # released mid-window has zeros before its launch, and a slope
    # fitted through them measures the launch, not the growth.
    first = 0
    while first < n - 1 and daily[first] <= 0:
        first += 1
    active = logs[first:]
    slope_act = lin_slope(active) if len(active) >= 3 else slope

    # Spike shape: compare the recent days with the median level of
    # the days before them.  A smooth climber's ratios stay modest; a
    # one-day spike that is already fading has a huge one, and its
    # recent mean is then shrunk back towards the pre-spike median.
    pre = daily[:max(1, n - 3)]
    pre_med = median(pre)
    spike = max(daily[-4:]) / (pre_med + 1.0)
    jump = recent_mean / (pre_med + 1.0)
    if jump < 3.0:
        level = recent_mean
    else:
        level = pre_med + (recent_mean - pre_med) / jump

    accel = 0.0
    if len(active) >= 10:
        accel = lin_slope(active[-5:]) - lin_slope(active[:5])
    diffs = [active[i + 1] - active[i] for i in range(len(active) - 1)]
    vol = math.sqrt(sum(x * x for x in diffs) / len(diffs)) if diffs else 0.0

    fav_ratio = favorites / visits if visits > 0 else 0.0
    gap = max(TARGET - visits, 1.0)
    need = math.log(gap / HORIZON / max(recent_mean, 1.0))

    feats = [
        math.log10(level + 1.0),                       # corrected level
        slope_act,                                     # active growth
        slope,                                         # full-window growth
        fav_ratio,                                     # favorites share
        session,                                       # session length
        math.log10(visits + 1.0),                      # banked visits
        -need,                                         # inverse need
        projection(visits, level, slope_act, 12),      # growth, then flat
        projection(visits, level, slope_act, HORIZON),  # growth all month
        -math.log10(spike),                            # spike penalty
        -math.log10(jump),                             # jump penalty
        accel,                                         # late acceleration
        -vol,                                          # volatility penalty
        -max(0.0, age_days - 45.0) / 10.0,             # old-age term
        slope_act * session / 20.0,                    # growth x staying
        math.log10(recent_mean + 1.0),                 # raw recent level
    ]
    return feats, slope


def proto_features(game):
    """Nine features used only for the prototype similarity: the
    game's plain profile, with no spike correction."""
    daily = [float(d) for d in game.get("daily_visits") or [0]]
    visits = float(game.get("visits", 0))
    favorites = float(game.get("favorites", 0))
    session = float(game.get("avg_session_min", 0.0))
    age_days = float(game.get("days_since_release", 1))

    n = len(daily)
    mean_daily = sum(daily) / n
    recent = daily[-3:] if n >= 3 else daily
    early = daily[:3]
    recent_mean = sum(recent) / len(recent)
    early_mean = sum(early) / len(early)

    logs = log1p_series(daily)
    slope = lin_slope(logs)
    accel = 0.0
    if n > 7:
        accel = lin_slope(logs[-5:]) - lin_slope(logs[:-5])

    peak = max(daily) if daily else 0.0
    fav_ratio = favorites / visits if visits > 0 else 0.0

    return [
        math.log10(recent_mean + 1.0),
        fav_ratio,
        session,
        slope,
        math.log(recent_mean + 1.0) - math.log(early_mean + 1.0),
        -max(0.0, age_days - 45.0),
        math.log10(visits + 1.0),
        -peak / (mean_daily + 1.0),
        accel,
    ]


def standardise(rows):
    """Return (means, stds) per column over rows, std floored away from 0."""
    if not rows:
        return [], []
    cols = len(rows[0])
    means = []
    stds = []
    for c in range(cols):
        vals = [r[c] for r in rows]
        m = sum(vals) / len(vals)
        var = sum((v - m) ** 2 for v in vals) / len(vals)
        s = math.sqrt(var)
        means.append(m)
        stds.append(s if s > 1e-9 else 1.0)
    return means, stds


def zrow(row, means, stds):
    return [(row[c] - means[c]) / stds[c] for c in range(len(row))]


def rank_snapshot(games):
    """Return the ordered list of picked game ids for one snapshot."""
    enriched = []
    for game in games:
        feats, slope = raw_features(game)
        enriched.append({
            "id": game.get("id"),
            "visits": float(game.get("visits", 0)),
            "feats": feats,
            "pfeats": proto_features(game),
            "slope": slope,
        })

    candidates = [e for e in enriched if e["visits"] < ELIGIBLE_BELOW]
    if not candidates:
        return []
    prototypes = [e for e in enriched if e["visits"] >= ELIGIBLE_BELOW]

    # Week type first: the median log slope of the established games is
    # the platform drift.  When the whole platform is sliding fast,
    # nothing in the snapshot is on its way to 100,000 -- say so.
    if prototypes:
        drift = median([p["slope"] for p in prototypes])
    else:
        drift = 0.0
    if drift < DRIFT_GATE:
        return []
    if drift <= TIER_QUIET:
        pick_count = PICKS_QUIET
    elif drift <= TIER_VIRAL:
        pick_count = PICKS_NORMAL
    else:
        pick_count = PICKS_VIRAL

    if not prototypes:
        # Degenerate snapshot with nobody over the line: fall back to the
        # biggest games present as the reference group.
        by_size = sorted(enriched, key=lambda e: (-e["visits"], str(e["id"])))
        prototypes = by_size[:max(1, len(by_size) // 5)]

    # Gaussian-weighted kNN similarity against the prototypes, on the
    # plain profile features standardised over the whole snapshot.
    means, stds = standardise([e["pfeats"] for e in enriched])
    proto_z = [zrow(p["pfeats"], means, stds) for p in prototypes]

    rows = []
    for cand in candidates:
        cz = zrow(cand["pfeats"], means, stds)
        dists = []
        for pz in proto_z:
            d2 = 0.0
            for a, b in zip(cz, pz):
                diff = a - b
                d2 += diff * diff
            dists.append(d2)
        dists.sort()
        similar = sum(math.exp(-d2 / KERNEL_DEN)
                      for d2 in dists[:NEIGHBOURS]) / NEIGHBOURS
        rows.append(cand["feats"] + [similar])

    c_means, c_stds = standardise(rows)
    scored = []
    for cand, row in zip(candidates, rows):
        z = zrow(row, c_means, c_stds)
        total = sum(w * v for w, v in zip(WEIGHTS, z))
        scored.append((total, str(cand["id"])))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:pick_count]]


def solve_case(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    games = snapshot.get("games", [])
    ranked = rank_snapshot(games)
    payload = json.dumps({"ranked": ranked}, separators=(",", ":"))
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(payload + "\n")


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        case_id = name[:-3]
        solve_case(os.path.join(in_dir, name),
                   os.path.join(out_dir, case_id + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
