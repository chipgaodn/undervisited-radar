#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads every *.in snapshot in MAKEFUN_INPUT_DIR (default /input) and writes
{"ranked": [...]} to MAKEFUN_OUTPUT_DIR (default /output) as <id>.out.

Model (fitted on the 12 public practice snapshots; see MODEL.md):
  1. A logistic model scores each eligible game (< 25,000 visits) by how
     likely it is to reach 100,000 visits within 30 days.
  2. A log-linear projection of 30-day visits demotes games whose projected
     total is under 55,000 (they cannot plausibly reach 100k).
  3. Games with a one-day jump of 3x or more off a nonzero baseline are
     spike games: in all 12 practice weeks none of them broke out, so they
     are excluded. Brand-new launches (<= 2 nonzero days) are down-weighted
     outside viral weeks, when they almost never break out.
  4. Pick every game with adjusted probability >= 0.25 (at most 10); if
     none clears it, output an empty list -- essential for weeks where
     nothing breaks out.

Standard library only, deterministic, no network.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------- fitted model
# Logistic weights for P(breakout), over standardized features.
# Feature order:
#   1, slope_adj, log_recent, log_visits, fav, sess/10, log_dsr,
#   log_maxjump, rough, rising3, nz/14, drift, log_need, launch,
#   launch*drift, launch*log_recent, log_growth
LOGIT_W = [-4.808455, 1.136917, 1.131232, 0.39594, 0.377258, 0.204807,
           -0.106573, -0.815517, -0.400603, -0.003261, 0.088869, 0.355039,
           0.160313, -0.328265, 0.39801, -0.035396, -0.065246]
LOGIT_MU = [0.0, 0.013226, 4.72012, 8.059432, 0.052467, 1.389871, 3.572775,
            0.669815, 0.262967, 0.232258, 0.852258, 1.236141, 8.045785,
            0.056344, 0.069061, 0.324117, 1.175935]
LOGIT_SD = [1.0, 0.068818, 1.60326, 1.316321, 0.029847, 0.774814, 1.581743,
            0.833296, 0.187079, 0.422273, 0.287697, 0.212167, 0.071477,
            0.230585, 0.286217, 1.348467, 1.862852]

# OLS weights for log(visits in the next 30 days), used only to project a
# game's total and demote implausible picks. Feature order:
#   1, log_recent, log_last3, slope_adj, slope7, log_growth, fav_capped,
#   sess_capped/10, log_dsr, log_maxjump, last3/recent, log_visits,
#   nz/14, drift, launch, launch*drift, rough
OLS_COEF = [2.517936, 2.102873, -1.033796, 12.144395, -2.577469, -0.127815,
            2.592134, 0.110145, 0.048755, -0.840361, 1.080964, -0.092293,
            -0.298034, 0.374745, -0.516435, 0.17861, 0.189663]

PICK_THRESHOLD = 0.25
PROJECTION_FLOOR = 55000.0
# A game whose projected 30-day total makes it at least 40% likely to cross
# 100k leads the list even when the logistic model rates it below the pick
# threshold: in the practice weeks this fires only for p01's g45301, the one
# breakout the logistic model ranks too low, and never in a no-breakout week
# (their best games top out at P ~ 0.33).
TOP_PROJECTION_PROBABILITY = 0.40
# Residual spread of log(future 30-day visits) around the OLS projection.
OLS_SIGMA = 0.618632
MAX_JUMP = 3.0
MAX_PICKS = 10
BREAKOUT_VISITS = 100000
ELIGIBLE_VISITS = 25000


def log_lin_slope(xs, ys):
    """Least-squares slope of log(daily visits) against day index."""
    n = len(xs)
    if n < 2:
        return 0.0
    sx = sum(xs)
    sy = sum(ys)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in zip(xs, ys))
    denom = n * sxx - sx * sx
    if denom == 0:
        return 0.0
    return (n * sxy - sx * sy) / denom


def features(game, drift):
    """Per-game features; see MODEL.md for what each one means."""
    daily = game["daily_visits"]
    n = len(daily)
    nz_idx = [i for i, v in enumerate(daily) if v > 0]
    nz = [daily[i] for i in nz_idx]
    if len(nz) >= 2:
        slope = log_lin_slope([float(i) for i in nz_idx],
                              [math.log(v) for v in nz])
    else:
        slope = 0.0
    if len(nz) >= 3:
        tail_idx = nz_idx[-7:]
        tail = nz[-7:]
        slope7 = log_lin_slope([float(i) for i in tail_idx],
                               [math.log(v) for v in tail])
    else:
        slope7 = slope

    jumps = [daily[i] / daily[i - 1] for i in range(1, n)
             if daily[i - 1] > 0 and daily[i] > 0]
    max_jump = max(jumps) if jumps else 1.0

    log_ratios = [abs(math.log(daily[i] / daily[i - 1]))
                  for i in range(max(1, n - 6), n)
                  if daily[i - 1] > 0 and daily[i] > 0]
    rough = sum(log_ratios) / len(log_ratios) if log_ratios else 0.0

    last3 = daily[-3:]
    rising3 = 1.0 if last3[2] >= last3[1] >= last3[0] else 0.0
    nz3 = [v for v in daily[-3:] if v > 0]
    recent = sum(nz3) / len(nz3) if nz3 else 0.0
    nzn = len(nz)
    half = n // 2
    early = sum(daily[:half]) / max(1, half)
    late = sum(daily[half:]) / max(1, n - half)
    growth = late / max(1.0, early)
    visits = game["visits"]
    launch = 1.0 if nzn <= 2 else 0.0
    fav = game["favorites"] / max(1, visits)
    return {
        "slope_adj": slope * nzn / (nzn + 3.0),
        "slope7": slope7,
        "recent": recent,
        "last3": sum(daily[-3:]) / 3.0,
        "fav": fav,
        "fav_c": min(fav, 0.10),
        "sess": game["avg_session_min"],
        "sess_c": min(game["avg_session_min"], 20.0),
        "dsr": game["days_since_release"],
        "visits": visits,
        "max_jump": max_jump,
        "rough": rough,
        "rising3": rising3,
        "nz": nzn,
        "drift": drift,
        "launch": launch,
        "growth": growth,
        "need": (BREAKOUT_VISITS - visits) / 30.0,
    }


def logit_probability(f):
    log_recent = math.log(max(1.0, f["recent"]))
    raw = [
        1.0,
        f["slope_adj"],
        log_recent,
        math.log(max(1.0, f["visits"])),
        f["fav"],
        f["sess"] / 10.0,
        math.log(max(1.0, f["dsr"])),
        math.log(max(1.0, f["max_jump"])),
        f["rough"],
        f["rising3"],
        f["nz"] / 14.0,
        f["drift"],
        math.log(max(1.0, f["need"])),
        f["launch"],
        f["launch"] * f["drift"],
        f["launch"] * log_recent,
        math.log(max(1.0, f["growth"])),
    ]
    z = 0.0
    for w, mu, sd, x in zip(LOGIT_W, LOGIT_MU, LOGIT_SD, raw):
        z += w * (x - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def projected_total(f):
    log_recent = math.log(max(1.0, f["recent"]))
    raw = [
        1.0,
        log_recent,
        math.log(max(1.0, f["last3"])),
        f["slope_adj"],
        f["slope7"],
        math.log(max(1.0, f["growth"])),
        f["fav_c"],
        f["sess_c"] / 10.0,
        math.log(max(1.0, f["dsr"])),
        math.log(max(1.0, f["max_jump"])),
        f["last3"] / max(1.0, f["recent"]),
        math.log(max(1.0, f["visits"])),
        f["nz"] / 14.0,
        f["drift"],
        f["launch"],
        f["launch"] * f["drift"],
        f["rough"],
    ]
    mu = 0.0
    for c, x in zip(OLS_COEF, raw):
        mu += c * x
    return f["visits"] + math.exp(mu)


def tier_factor(f, drift):
    """New launches carry little evidence outside viral weeks."""
    nz = f["nz"]
    if nz >= 5:
        return 1.0
    if nz <= 2:
        return 1.0 if drift >= 1.35 else 0.35
    return 0.85 if drift >= 1.35 else 0.6


def platform_drift(games):
    """Mean daily visits in the second half of the window over the first
    half, pooled over all games: viral weeks drift up, quiet weeks down."""
    tot_early = tot_late = 0.0
    n_early = n_late = 0
    for game in games:
        daily = game.get("daily_visits") or []
        n = len(daily)
        half = n // 2
        tot_early += sum(daily[:half])
        n_early += half
        tot_late += sum(daily[half:])
        n_late += n - half
    early = tot_early / max(1, n_early)
    late = tot_late / max(1, n_late)
    return late / early if early > 0 else 1.0


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    scored = []
    for game in games:
        try:
            visits = game["visits"]
            daily = game["daily_visits"]
            if visits >= ELIGIBLE_VISITS or not daily:
                continue
            f = features(game, drift)
            prob = logit_probability(f)
            if f["max_jump"] >= MAX_JUMP:
                prob = 0.0
            prob *= tier_factor(f, drift)
            proj = projected_total(f)
            scored.append((prob, proj, str(game["id"]), f))
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
    plausible = sorted((s for s in scored if s[1] >= PROJECTION_FLOOR),
                       key=lambda s: (-s[0], s[2]))
    implausible = sorted((s for s in scored if s[1] < PROJECTION_FLOOR),
                         key=lambda s: (-s[0], s[2]))
    picks = [s[2] for s in plausible + implausible
             if s[0] >= PICK_THRESHOLD][:MAX_PICKS]
    # Lead with the game most likely to actually cross 100k, when the
    # logistic model would otherwise leave it out.
    if len(picks) < MAX_PICKS:
        best = None
        best_prob = 0.0
        for prob, proj, gid, f in scored:
            if gid in picks:
                continue
            mu = math.log(max(1.0, proj - f["visits"]))
            # P(future visits >= need) under the lognormal projection.
            p_break = 1.0 - norm_cdf(
                (math.log(max(1.0, BREAKOUT_VISITS - f["visits"])) - mu)
                / OLS_SIGMA)
            if f["max_jump"] >= MAX_JUMP:
                p_break = 0.0
            p_break *= tier_factor(f, drift)
            if p_break > best_prob:
                best_prob = p_break
                best = gid
        if best is not None and best_prob >= TOP_PROJECTION_PROBABILITY:
            picks = [best] + picks
    return picks


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = rank_snapshot(snapshot)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
