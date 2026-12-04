# Undervisited Radar — model notes

## The task

Each snapshot lists a few hundred Roblox games with 14 days of daily visits.
A game is a *breakout* when it has under 25,000 total visits at the snapshot
and reaches 100,000 within the following 30 days. The program must output at
most 10 eligible ids, likeliest first. The score is NDCG-like: a correct pick
at rank *i* earns 1/log2(*i*+1), divided by the same sum over
max(picks, min(breakouts, 10)) ranks — so wrong picks cost twice, by pushing
correct picks down and by growing the denominator. An empty list scores 1
when nothing broke out and 0 otherwise, so the empty list is a real answer
for quiet weeks.

## What the practice data shows

Fitted on the 12 public practice snapshots (2,325 eligible games, 68
breakouts: 3 quiet weeks, 3 normal, 3 viral, 3 with no breakout):

- **Growth rate is the main signal.** Breakouts have a steep log-linear
  trend in daily visits (slope roughly 0.1–0.35 per day); flat games almost
  never break out (about 1%).
- **One-day spikes are a trap.** A game whose daily visits jump 3x or more
  off a nonzero baseline in a single day *never* broke out in the practice
  set (0 of 68 breakouts, 242 such games). The spike fades within days.
  These games are excluded outright. (A high max/median ratio alone is not
  a spike: steady growers also reach 2–4x over a week.)
- **Staying power helps.** Breakouts have a higher favorites/visits share
  (about 0.07 vs 0.04) and middling session lengths (16–22 minutes is
  best; very long sessions are worse, so session length is capped at 20).
- **New launches are mostly noise.** A game with 1–2 days of history broke
  out 0% of the time in quiet weeks, about 12% in normal weeks, and about
  43% in viral weeks. They are down-weighted outside viral weeks.
- **The week kind shows in the platform drift.** Mean daily visits in the
  second half of the window over the first half, pooled over all games:
  about 0.98–1.06 in no-breakout weeks, 1.09–1.21 in quiet weeks, 1.09–1.37
  in normal weeks, 1.30–1.70 in viral weeks. The drift feeds the model and
  the launch down-weighting.
- **Some breakouts are unpredictable.** A few games are flat at the
  snapshot and only start rising inside the 30 days; nothing in the
  snapshot shows that. They are accepted as misses.

## How the program decides

1. **Score.** A logistic model gives each eligible game a breakout
   probability from: the (history-shrunk) log-linear growth slope, the
   recent daily level, total visits, favorites share, session length, days
   since release, the biggest single-day jump, day-to-day roughness,
   whether the last 3 days rise, number of nonzero days, the platform
   drift, the visits still needed to reach 100k, a new-launch flag and its
   interactions with drift and level, and the early/late growth ratio.
2. **Project.** A second model (OLS on log future 30-day visits) projects
   each game's total. Games projected under 55,000 are demoted below all
   others — they cannot plausibly reach 100k.
3. **Pick.** Every game with adjusted probability at least 0.25 is picked,
   at most 10, likeliest first. If none clears 0.25, the list is empty.
   As a final step, the game most likely to actually cross 100k under the
   lognormal projection (probability at least 0.40) leads the list when the
   logistic model would otherwise leave it out.
4. **Week shape follows automatically.** Viral weeks have many games over
   the threshold (up to 10 picks); quiet weeks have 1–3; no-breakout weeks
   have none, so the answer is the empty list.

## Dev scores (house checker, bar 0.4; ex1 bar 1.0)

| case | breakouts | picks | score | result |
|------|-----------|-------|-------|--------|
| ex1  | 1 | 1 | 1.0000 | pass |
| p01  | 2 | 2 | 0.6131 | pass |
| p02  | 2 | 1 | 0.0000 | **fail** |
| p03  | 3 | 2 | 0.7654 | pass |
| p04  | 5 | 3 | 0.5087 | pass |
| p05  | 4 | 4 | 0.6367 | pass |
| p06  | 7 | 2 | 0.4483 | pass |
| p07  | 15 | 9 | 0.5022 | pass |
| p08  | 14 | 10 | 0.9337 | pass |
| p09  | 16 | 10 | 0.7606 | pass |
| p10  | 0 | 0 | 1.0000 | pass (empty) |
| p11  | 0 | 0 | 1.0000 | pass (empty) |
| p12  | 0 | 0 | 1.0000 | pass (empty) |

12 of 13 pass. The one failure, p02, is a quiet week whose two breakouts
(g59995, a steady grower, and g245, a 4-day launch) both sit just below the
pick threshold, while the top-ranked game g80392 is a near-miss that reached
81,909 visits — just short of 100k — and looks stronger than the true
breakout on every feature except growth slope. No threshold separates them
without also picking in the no-breakout weeks.

Runtime is about 45 ms per case (limit 2 s); two runs write identical bytes.
