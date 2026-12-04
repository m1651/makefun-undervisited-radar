# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/m1651/makefun-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)

[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/m1651/makefun-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for make.fun competition `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`.

## What it does

`main.py` reads one snapshot of Roblox game records from `/input/<id>.in`
and writes a ranked shortlist of at most 10 game ids to `/output/<id>.out`:
the games under 25,000 total visits most likely to pass 100,000 visits
within the following 30 days, likeliest first. When no game looks like a
breakout it writes an empty list, which is the only passing answer for a
week where nothing breaks out.

## How it ranks

A logistic model fitted on the kit's 12 public practice snapshots scores
every eligible game from its own history: the level of its recent daily
visits, the slope of its log daily visits over the last 14 days, its
favorites share and session length (staying power), its age, whether its
last day is a lone spike or the start of a launch, and the platform-wide
drift of the big games (a viral week lifts every game; a week where nothing
breaks out drags them all down). A lone last-day spike on an old, flat game
is capped before any slope is taken, so a spike that fades within days
cannot masquerade as growth. The list length is chosen per snapshot by
expected checker score: the prefix of the ranking that maximizes it, with
the expected number of breakouts shrunk by 0.8 (the fitted probabilities
slightly over-count breakouts in quiet weeks).

On the kit's public examples the program passes 12 of 13 cases at their
bars (the brief's example plus 11 of 12 practice snapshots), including all
three no-breakout weeks with empty lists, in about 50 ms per case.

## Running it

```sh
python3 main.py
```

It reads the single `*.in` file in `/input` and writes `<id>.out` to
`/output`. Standard library only; deterministic, no network, no randomness.
