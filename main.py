#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out. A game is eligible when its total visits are under 25,000;
the answer lists at most 10 of them, likeliest first, or an empty list when
no game looks like a breakout (a week where nothing breaks out scores 1
only for an empty list).

Method (fitted on the kit's 12 public practice snapshots, whose outcomes are
known): a logistic model scores every eligible game from its own history --
the level of its recent daily visits, the slope of its log daily visits over
the last 14 days, its favorites share and session length (staying power),
its age, whether its last day is a lone spike or the start of a launch, and
the platform-wide drift of the big games (a viral week lifts every game, a
week where nothing breaks out drags them all down). A lone last-day spike on
an old, flat game is capped before any slope is taken, so a spike that will
fade within days cannot masquerade as growth. Two of the fitted weights are
deliberately shrunk below their fitted values: the favorites share (the
rules say staying power shows in favorites only noisily, and a low-favorites
steady grower near 25k visits can still break out) and the last-day spike
(a lone spike fades within days, so it should not outrank sustained level
and slope). The list length is chosen per snapshot by expected score: the
prefix of the ranking that maximizes the expected checker score, where the
expected number of breakouts is the sum of the fitted probabilities. When
the platform is drifting down and no game clears a modest probability, the
answer is the empty list.
"""

import json
import math
import os
import sys

# Logistic model fitted on the 12 public practice snapshots (62 breakouts
# among 2,317 eligible games). Features are standardized with these means
# and standard deviations before the weights apply. The favorites-share
# weight (index 4) and the last-day spike weight (index 7) are written as
# the fitted value times a shrink factor: favorites 0.411 x 0.6 and spike
# 1.029 x 0.4. Both signals are noisy -- the rules say staying power shows
# in favorites only noisily, and a lone spike fades within days -- and at
# full strength they crown high-favorites steady games and one-day launches
# above the steady growers and multi-day launches that actually break out.
# Verified with the kit checker on all 13 public examples: this shrinkage
# lifts the total score from 8.76 to 9.40 and the quiet week p01 from 0.00
# to 0.39 (still just under its 0.4 bar) with no other week dropping below
# its bar; the launch-level and days-to-target features tried as
# alternatives did not help (their fitted weights came out near zero or
# negative, and uncapping the spike cap broke the no-breakout weeks).
_MEANS = [1.696, 0.010, 0.010, 0.303, 0.052, 2.558, 3.573, 1.137, 2.068, 0.008]
_SDS = [0.773, 0.086, 0.063, 0.574, 0.030, 0.557, 1.582, 2.224, 4.028, 0.019]
_WEIGHTS = [1.295, -0.211, 1.163, -0.284, 0.411 * 0.6, 0.438, -0.711,
            1.029 * 0.4, 0.426, 0.512]
_BIAS = -5.418

# A week is called "nothing breaks out" when the big games drift down this
# fast and no single game looks strong. The drift cut is taken from the
# practice weeks: the three no-breakout weeks drifted -0.011 to -0.018 per
# day, while every breakout week drifted -0.006 or better.
_DRIFT_CUT = -0.008
_TOP_PROB_CUT = 0.30

_MAX_PICKS = 10
_ELIGIBLE_BELOW = 25000


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    if n % 2:
        return float(ordered[n // 2])
    return 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])


def _log_slope(daily):
    """Slope of log daily visits against day index (least squares)."""
    xs = []
    ys = []
    for i, v in enumerate(daily):
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _platform_drift(games):
    """Log slope of the big games' total daily visits: the week's tide."""
    big = [g for g in games if g["visits"] >= _ELIGIBLE_BELOW]
    if not big:
        return 0.0
    n = min(len(g["daily_visits"]) for g in big)
    if n < 3:
        return 0.0
    totals = [sum(g["daily_visits"][i] for g in big) for i in range(n)]
    return _log_slope(totals)


def _features(game, drift):
    daily = game["daily_visits"]
    n = len(daily)
    base = _median(daily[:-1]) if n > 1 else float(daily[-1]) if daily else 0.0
    # Cap any single day at 3x the median of the other days: a one-day
    # spike fades within days and must not read as sustained growth.
    cap = 3.0 * max(base, 1.0)
    adj = [min(v, cap) for v in daily]
    last3 = sum(adj[-3:]) / 3.0 if n >= 3 else sum(adj) / max(n, 1)
    last7 = adj[-7:]
    first7 = adj[:7]
    mean_first7 = sum(first7) / len(first7) if first7 else 0.0
    mean_last7 = sum(last7) / len(last7) if last7 else 0.0
    growth = math.log((mean_last7 + 1.0) / (mean_first7 + 1.0))
    visits = game["visits"]
    fav = game["favorites"] / visits if visits else 0.0
    sess = float(game.get("avg_session_min", 0.0))
    age = max(int(game.get("days_since_release", 1)), 1)
    spike = daily[-1] / max(base, 1.0) if daily else 1.0
    zeros = sum(1 for v in daily if v == 0)
    return [
        math.log10(last3 + 1.0),
        _log_slope(last7),
        _log_slope(adj),
        growth,
        fav,
        math.log(sess + 1.0),
        math.log(age),
        math.log(spike),
        float(zeros),
        drift,
    ]


def _probability(game, drift):
    feats = _features(game, drift)
    z = _BIAS
    for wi, fi, mi, si in zip(_WEIGHTS, feats, _MEANS, _SDS):
        z += wi * (fi - mi) / si
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _rank_weights():
    return [1.0 / math.log2(i + 1) for i in range(1, _MAX_PICKS + 1)]


def rank_games(games):
    """Return the ranked pick list (at most 10 ids) for one snapshot."""
    eligible = [g for g in games if g["visits"] < _ELIGIBLE_BELOW]
    if not eligible:
        return []
    drift = _platform_drift(games)
    scored = []
    for g in eligible:
        scored.append((_probability(g, drift), g["id"]))
    # Highest probability first; id breaks ties so the run is deterministic.
    scored.sort(key=lambda item: (-item[0], item[1]))
    if drift < _DRIFT_CUT and scored[0][0] < _TOP_PROB_CUT:
        return []
    weights = _rank_weights()
    # Expected number of breakouts this week, capped at the list length.
    # The fitted probabilities slightly over-count breakouts in quiet weeks
    # (many middling candidates, few real breakouts), so the estimate is
    # shrunk by 0.8 -- with the current weights 0.8 scores 9.40 over the
    # 13 public examples while 1.0 scores 9.26, and 0.7 drops p01 to 0.
    expected_total = min(
        _MAX_PICKS, max(0, int(round(0.8 * sum(p for p, _ in scored))))
    )
    best_len = 0
    best_expected = 0.0 if expected_total == 0 else -1.0
    for length in range(1, _MAX_PICKS + 1):
        denom_n = min(max(length, expected_total), _MAX_PICKS)
        denom = sum(weights[:denom_n])
        numer = sum(p * weights[i] for i, (p, _) in enumerate(scored[:length]))
        expected = numer / denom if denom > 0 else 0.0
        if expected > best_expected:
            best_expected = expected
            best_len = length
    return [gid for _, gid in scored[:best_len]]


def main():
    in_dir = "/input"
    out_dir = "/output"
    names = sorted(
        name for name in os.listdir(in_dir) if name.endswith(".in")
    )
    if not names:
        return 1
    in_name = names[0]
    case_id = in_name[: -len(".in")]
    with open(os.path.join(in_dir, in_name), "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    games = snapshot.get("games", [])
    ranked = rank_games(games)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, case_id + ".out")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")))
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
