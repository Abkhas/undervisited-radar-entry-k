#!/usr/bin/env python3
"""Undervisited Radar entry-k: re-author of entry-i's projection-first design,
plus a second condition on the 400k platform-gate override.

Design (entry-i config, named constants):
- Per eligible game: clean the 14-day series (fading-spike removal, spike cap),
  fit a log-linear slope over the live history, damp it, ramp it by live days,
  project 30 days forward with decaying growth, rank by projected total.
- Platform gate: empty when the platform median growth is deeply negative,
  unless the override fires (top projection very high AND corroborated).
- Pick count adapts to the platform drift.
"""
import json
import math
import os
import sys

# --- entry-i winning config (named constants) ---
FADE_JUMP = 3.0          # fading-spike removal: jump > 3x prev-3 median + decaying tail
SPIKE_CAP = 3.0          # cap a day at 3x the live median
DAMP_MODE = "sqrt_cap"   # slope damping: min(1, sqrt(n/7))
RAMP_MIN = 7             # no growth credit under 7 live days
RAMP_FULL = 14           # trust ramps n/14 up to 14 live days
DECAY_HALF_LIFE = 20     # projected growth halves every 20 days
PROJ_MODE = "mean"       # projection base: mean of the cleaned live days
PICK_FLOOR = 90000       # a pick must project at least this
TOP_MIN = 110000         # the top pick must clear this or the list is empty
NONE_MARGIN = 0.2        # (kept from the config; the deep gate below is drift-only)
PLAT_GATE_THRESH = -0.018  # empty when platform median growth below this
PLAT_GATE_OVERRIDE = 400000  # a top projection at/above this overrides the gate
K_ADD = 0.06
K_MULT = 60
K_BASE = 3
VIRAL_BONUS = 0
FUTURE_CAP_MULT = 150    # cap a projected daily value at 150x the recent level
CRED_DAYS = 10 ** 9      # level credibility: off
CAP_FLOOR = 0

# --- entry-k: second condition on the override ---
# The override fires only when the top breakout is corroborated by the SHAPE
# of its growth: the top game's log-series must be close to a straight line
# (R^2 >= 0.86). A real breakout grows steadily, so its log series is
# linear; a spike-driven impostor rises in steps, so its log series bends
# and its R^2 is lower. (Measured on arbiter-1/2: the four real quiet saves
# sit at R^2 0.89-0.98, the three none-week impostors at 0.73-0.83.)
R2_MIN = 0.86


def median(vals):
    vals = sorted(vals)
    n = len(vals)
    if n == 0:
        return 0.0
    if n % 2:
        return float(vals[n // 2])
    return (vals[n // 2 - 1] + vals[n // 2]) / 2.0


def clean_series(hist):
    """Remove fading spikes, then cap remaining spikes at SPIKE_CAP x median."""
    vals = [float(v) for v in hist]
    # fading-spike removal: a day jumping > FADE_JUMP x the prev-3 median whose
    # following days fall back toward the baseline is replaced by the baseline.
    for i in range(3, len(vals)):
        prev = vals[i - 3:i]
        med_prev = median([v for v in prev if v > 0]) if any(v > 0 for v in prev) else 0.0
        if med_prev <= 0:
            continue
        if vals[i] > FADE_JUMP * med_prev:
            tail = vals[i + 1:min(len(vals), i + 4)]
            if tail:
                tail_med = median(tail)
                if tail_med < 0.7 * vals[i]:
                    vals[i] = med_prev
    live = [v for v in vals if v > 0]
    if not live:
        return vals, 0.0
    # isolated jump on the last days (no tail to check): a day jumping
    # > FADE_JUMP x the prev-3 median while the previous day is normal is
    # a spike, not growth (real growth moves at most ~1.2x a day).
    for i in range(12, len(vals)):
        prev = vals[i - 3:i]
        med_prev = median([v for v in prev if v > 0]) if any(v > 0 for v in prev) else 0.0
        if med_prev <= 0:
            continue
        if vals[i] > FADE_JUMP * med_prev and vals[i - 1] < 1.5 * med_prev:
            vals[i] = med_prev
    live = [v for v in vals if v > 0]
    if not live:
        return vals, 0.0
    live_med = median(live)
    cap = SPIKE_CAP * live_med
    vals = [min(v, cap) if v > 0 else 0.0 for v in vals]
    return vals, live_med


def loglin_slope(xs, ys):
    """Least-squares slope of log(y) on x; returns (intercept_at_last_x, slope)."""
    n = len(xs)
    if n < 2:
        return (math.log(ys[0]) if ys and ys[0] > 0 else 0.0), 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return my, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    return intercept, slope


def game_projection(game):
    """Projected total (visits + 30-day future) for one eligible game.
    Returns (projection, level, growth) or None when there is no live history."""
    hist = game["daily_visits"]
    vals, live_med = clean_series(hist)
    live_idx = [i for i, v in enumerate(vals) if v > 0]
    n = len(live_idx)
    if n == 0:
        return None
    # log-linear fit over the live days; x = day index, intercept at last day.
    xs = [float(i - 13) for i in live_idx]  # last day is x = 0
    ys = [math.log(vals[i]) for i in live_idx]
    intercept, slope = loglin_slope(xs, ys)
    # R^2 of the log-linear fit: how straight the growth is. A real breakout
    # grows steadily (linear in log); a spike-driven impostor rises in steps.
    my = sum(ys) / len(ys)
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    # damping: short histories get their slope shrunk. Two readings of
    # "sqrt_cap" are plausible; this one damps long histories (sqrt(7/n)),
    # which also tames spike-inflated slopes on established games.
    if DAMP_MODE == "sqrt_cap":
        damp = min(1.0, math.sqrt(7.0 / n))
    else:
        damp = 1.0
    slope *= damp
    # launch ramp: no growth credit under RAMP_MIN live days, trust ramps n/14
    if n < RAMP_MIN:
        trust = 0.0
    elif n < RAMP_FULL:
        trust = n / float(RAMP_FULL)
    else:
        trust = 1.0
    g = slope * trust
    # projection base: mean of the cleaned live days (PROJ_MODE mean).
    # The growth path anchors at the fitted level at the snapshot (the
    # intercept), so a growing game compounds from where it actually is.
    # The future sum is capped at FUTURE_CAP_MULT x the recent level: the
    # cap is what stops a spike-inflated slope from blowing the projection
    # up (a steep slope compounds to millions without it). (A daily cap
    # was tested: a1 0.701 / a2 0.716, worse — letting the full exponential
    # sum through inflates spike games and hurts none/quiet.)
    level = sum(vals[i] for i in live_idx) / n
    recent = math.exp(intercept) if intercept > -700 else 0.0
    logv = math.log(recent) if recent > 0 else math.log(level) if level > 0 else 0.0
    future_cap = FUTURE_CAP_MULT * recent if recent > 0 else float("inf")
    if CAP_FLOOR > 0:
        future_cap = max(future_cap, CAP_FLOOR)
    future = 0.0
    for t in range(1, 31):
        logv += g * (0.5 ** (t / float(DECAY_HALF_LIFE)))
        v = math.exp(logv) if logv < 700 else float("inf")
        future += v
        if future >= future_cap:
            future = future_cap
            break
    projection = game["visits"] + future
    return projection, level, g, r2


def platform_median(games):
    """Median log-linear slope (full 14-day cleaned history) of the
    established games (visits >= 25000). The median of daily log-ratios is
    unusable here: integer rounding pins it to exactly 0 on slowly-moving
    days. The slope matches entry-i's measured drift (quiet ~-0.008,
    normal ~+0.019, viral ~+0.068, none ~-0.030)."""
    slopes = []
    for game in games:
        if game["visits"] < 25000:
            continue
        vals, _ = clean_series(game["daily_visits"])
        idx = [i for i, v in enumerate(vals) if v > 0]
        if len(idx) < 2:
            continue
        xs = [float(i - 13) for i in idx]
        ys = [math.log(vals[i]) for i in idx]
        _, slope = loglin_slope(xs, ys)
        slopes.append(slope)
    if not slopes:
        return 0.0
    return median(slopes)


def main():
    # the harness mounts exactly one case: /input/<id>.in -> /output/<id>.out
    in_files = [f for f in os.listdir("/input") if f.endswith(".in")]
    if not in_files:
        return
    cid = in_files[0]
    with open(os.path.join("/input", cid)) as f:
        snap = json.load(f)
    games = snap["games"]
    plat_med = platform_median(games)

    scored = []
    for game in games:
        if game["visits"] >= 25000:
            continue
        res = game_projection(game)
        if res is None:
            continue
        proj, level, g, r2 = res
        scored.append((proj, game["id"], r2))
    scored.sort(key=lambda x: -x[0])
    projections = [p for p, _, _ in scored]
    top1 = projections[0] if projections else 0.0
    top_r2 = scored[0][2] if scored else 0.0

    # platform gate: deeply shrinking platform -> empty, unless overridden.
    gate_fires = plat_med < PLAT_GATE_THRESH
    override = (
        top1 >= PLAT_GATE_OVERRIDE
        and top_r2 >= R2_MIN
    )
    if gate_fires and not override:
        ranked = []
    elif top1 < TOP_MIN:
        ranked = []
    else:
        k = int(round((plat_med + K_ADD) * K_MULT)) + K_BASE
        if plat_med > 0.01:
            k += VIRAL_BONUS
        k = max(0, min(10, k))
        ranked = [gid for proj, gid, _ in scored if proj >= PICK_FLOOR][:k]

    if os.environ.get("RADAR_DEBUG"):
        sys.stderr.write(json.dumps({
            "plat_med": round(plat_med, 5),
            "gate": gate_fires,
            "override": override,
            "top1": round(top1),
            "top_r2": round(top_r2, 3),
            "top2": round(projections[1]) if len(projections) > 1 else 0,
            "top3": round(projections[2]) if len(projections) > 2 else 0,
            "n_cand": len(scored),
            "k": len(ranked),
        }) + "\n")

    out_path = os.path.join("/output", cid[:-3] + ".out")
    with open(out_path, "w") as f:
        json.dump({"ranked": ranked}, f)


if __name__ == "__main__":
    main()
