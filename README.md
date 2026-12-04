# Undervisited Radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/chipgaodn/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/chipgaodn/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A program that reads a snapshot of Roblox games and ranks the under-25k-visit
titles most likely to pass 100,000 visits within 30 days.

## How it works

`main.py` (Python 3.13, standard library only) scores every eligible game
with a logistic model fitted on the 12 public practice snapshots — growth
slope, recent daily level, favorites share, session length, spike detection
(a one-day 3x jump never broke out in practice, so those games are
excluded), new-launch handling, and the platform-wide drift that reveals
whether the week is quiet, normal, viral, or a no-breakout week. A second
projection model demotes games that cannot plausibly reach 100k. Games with
probability ≥ 0.25 are picked (at most 10); if none clears it, the answer is
the empty list. See [MODEL.md](MODEL.md) for the full write-up and dev
scores: 12 of 13 public cases pass (ex1 plus 11 of 12
practice weeks; only the quiet week p02 fails).

## Run it

```sh
MAKEFUN_INPUT_DIR=/path/to/inputs MAKEFUN_OUTPUT_DIR=/path/to/outputs python3 main.py
```

For each `*.in` file it writes `<id>.out` containing `{"ranked": [...]}`.
Defaults are `/input` and `/output`. Deterministic, about 45 ms per case, no
network.
