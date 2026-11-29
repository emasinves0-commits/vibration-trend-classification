#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input):
  {"timestamps": [...], "values": [...]}
Writes one JSON line per case to MAKEFUN_OUTPUT_DIR (default /output):
  {"label": <one of the five labels>, "onset_time": <number or null>}

Pure Python 3.13 standard library, deterministic, no network, no I/O
outside the two directories. Method: separate inactive floor readings
from active readings, drop isolated glitches, then fit competing
piecewise models (flat / linear / step / slope-change / spike) with
prefix-sum scans and pick by BIC; finally apply the brief's
insufficient-data rules (A/B/C) and the confirmation requirements.
"""

import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")


# ---------------------------------------------------------------- utilities

def median(xs):
    """Median of a non-empty list of numbers (deterministic)."""
    s = sorted(xs)
    n = len(s)
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mad(xs, med=None):
    """Median absolute deviation (robust scale)."""
    if not xs:
        return 0.0
    if med is None:
        med = median(xs)
    return median([abs(x - med) for x in xs])


def prefix_sums(ts, ys):
    """Prefix sums of 1, t, y, t*t, t*y, y*y for O(1) segment fits."""
    n = len(ts)
    s1 = [0.0] * (n + 1)
    st = [0.0] * (n + 1)
    sy = [0.0] * (n + 1)
    stt = [0.0] * (n + 1)
    sty = [0.0] * (n + 1)
    syy = [0.0] * (n + 1)
    for i in range(n):
        t = ts[i]
        y = ys[i]
        s1[i + 1] = s1[i] + 1.0
        st[i + 1] = st[i] + t
        sy[i + 1] = sy[i] + y
        stt[i + 1] = stt[i] + t * t
        sty[i + 1] = sty[i] + t * y
        syy[i + 1] = syy[i] + y * y
    return (s1, st, sy, stt, sty, syy)


def seg_const_sse(ps, a, b):
    """SSE of the best constant fit on segment [a, b)."""
    s1, _st, sy, _stt, _sty, syy = ps
    n = s1[b] - s1[a]
    if n <= 0:
        return 0.0
    syv = sy[b] - sy[a]
    syyv = syy[b] - syy[a]
    sse = syyv - syv * syv / n
    return sse if sse > 0.0 else 0.0


def seg_line_sse(ps, a, b):
    """SSE of the best line fit on segment [a, b)."""
    s1, st, sy, stt, sty, syy = ps
    n = s1[b] - s1[a]
    if n <= 1:
        return 0.0
    stv = st[b] - st[a]
    syv = sy[b] - sy[a]
    sttv = stt[b] - stt[a]
    styv = sty[b] - sty[a]
    syyv = syy[b] - syy[a]
    # SSE = Syy - (n*Sty - St*Sy)^2 / (n*Stt - St^2) ... via normal equations
    den = n * sttv - stv * stv
    if den <= 1e-12:
        return seg_const_sse(ps, a, b)
    # slope = (n*Sty - St*Sy) / den ; SSE = Syy - Sy^2/n - slope*(Sty - St*Sy/n)
    num = n * styv - stv * syv
    slope = num / den
    sse = syyv - syv * syv / n - slope * (styv - stv * syv / n)
    return sse if sse > 0.0 else 0.0


def seg_line_params(ps, a, b):
    """(intercept, slope) of the best line fit on segment [a, b)."""
    s1, st, sy, stt, sty, _syy = ps
    n = s1[b] - s1[a]
    if n <= 0:
        return (0.0, 0.0)
    stv = st[b] - st[a]
    syv = sy[b] - sy[a]
    sttv = stt[b] - stt[a]
    styv = sty[b] - sty[a]
    den = n * sttv - stv * stv
    if den <= 1e-12 or n <= 1:
        return (syv / n, 0.0)
    slope = (n * styv - stv * syv) / den
    intercept = (syv - slope * stv) / n
    return (intercept, slope)


# ------------------------------------------------------------ floor / active

def detect_floor(t, v):
    """Return a threshold; readings below it are inactive floor readings.

    The floor is a numerous cluster at the very bottom of the range
    separated from the next values by a multiplicative gap. A large gap
    (>= 2x) is strong evidence of a distinct low population. A moderate
    gap (1.4x-2x) is accepted only when the low readings are
    interleaved with active readings (a step pre-level is contiguous
    from t=0 and has no active readings before it) and the floor level
    is well below the series median. Returns None when no such cluster
    exists (everything is active).
    """
    vs = sorted(v)
    n = len(vs)
    if n < 6:
        return None
    # Search the largest multiplicative gap among the lowest 40% of
    # sorted values (in index terms), requiring a tight low cluster.
    best_gap = 0.0
    best_i = -1
    lim = max(3, int(0.4 * n))
    for i in range(2, lim):
        lo = vs[i - 1]
        hi = vs[i]
        if lo <= 0:
            continue
        gap = hi / lo
        if gap > best_gap:
            best_gap = gap
            best_i = i
    if best_i < 0 or best_gap < 1.4:
        # The low population may be the MAJORITY (a series that is
        # almost entirely floor readings with only a few active ones
        # at the end): the gap is then not in the lowest 40%.
        return _majority_floor(t, v)
    low = vs[:best_i]
    # The low cluster must be reasonably tight (a real floor repeats
    # one level, though its own noise may spread it).
    if low[-1] / max(low[0], 1e-12) > 3.0:
        return _majority_floor(t, v)
    if len(low) < 3:
        return _majority_floor(t, v)
    # Threshold: geometric middle of the gap.
    thr = math.sqrt(vs[best_i - 1] * vs[best_i])
    if thr >= median(v):
        return _majority_floor(t, v)
    # Interleaving test: a step pre-level is contiguous from t=0 and
    # has no active readings before it, so it has no low readings after
    # the first active reading; a genuine floor (interleaved readings
    # or a block in the middle) does.
    if not _is_interleaved(t, v, thr):
        return _majority_floor(t, v)
    if best_gap >= 2.0:
        return thr
    # Moderate gap: additionally require the floor to be well below
    # the series median.
    if thr >= 0.65 * median(v):
        return _majority_floor(t, v)
    return thr


def _is_interleaved(t, v, thr):
    """True when low readings occur well after the first active one."""
    first_high = None
    for tj, yj in zip(t, v):
        if yj > thr:
            first_high = tj
            break
    if first_high is None:
        return False
    lows_after = [tj for tj, yj in zip(t, v) if yj <= thr and tj > first_high]
    if len(lows_after) < 3:
        return False
    return max(lows_after) - min(lows_after) >= 2.0


def _majority_floor(t, v):
    """Floor when the low population is the majority of readings.

    E.g. a series that is almost entirely floor readings with only a
    handful of active readings at the end: the gap is not in the lowest
    40%, so the main pass misses it. Accept the largest gap in the full
    sorted array as a floor only when (a) the gap is >= 2x, (b) the low
    cluster is tight, (c) the readings above the gap are too few / too
    short to support a change (< 15 readings or < 14 days span), and
    (d) the low level is a small fraction (< 0.3x) of the high level --
    otherwise the gap is a step, not a floor.
    """
    vs = sorted(v)
    n = len(vs)
    if n < 6:
        return None
    best_gap, best_i = 0.0, -1
    for i in range(2, n):
        lo, hi = vs[i - 1], vs[i]
        if lo <= 0:
            continue
        gap = hi / lo
        if gap > best_gap:
            best_gap, best_i = gap, i
    if best_i < 0 or best_gap < 2.0:
        return None
    low = vs[:best_i]
    if low[-1] / max(low[0], 1e-12) > 3.0:
        return None
    if len(low) < 3:
        return None
    # A large high population spanning >= 14 days can support a change:
    # that gap is a step, not a floor.
    ht = sorted(t[j] for j in range(n) if v[j] >= vs[best_i])
    if len(ht) >= 15 and ht[-1] - ht[0] >= 14.0:
        return None
    # The high population must extend to the end of the series (a
    # mid-series elevation is a spike, not the active population).
    if not ht or ht[-1] < t[-1] - 5.0:
        return None
    # The low level must be a small fraction of the high level: a
    # sensor floor is typically an order of magnitude below the active
    # level, while a step/spike jump is only a few times.
    if low[-1] / max(vs[best_i], 1e-12) >= 0.15:
        return None
    return math.sqrt(vs[best_i - 1] * vs[best_i])


def remove_glitches(ts, ys):
    """Drop isolated single readings far from their neighbours.

    A reading is a glitch only when it deviates strongly from the
    5-point rolling median while BOTH neighbours stay normal (so a
    short real excursion such as a restart transient is kept).
    Returns (kept_times, kept_values, kept_flags) with flags marking
    which original indices were kept.

    The 5-point median/MAD use tuple sorts (no list slicing or helper
    calls) because this runs once per reading and the cap is 1.2 s for
    up to 30000 readings.
    """
    n = len(ys)
    if n < 5:
        return ts, ys, [True] * n
    keep = [True] * n
    for i in range(n):
        if 2 <= i <= n - 3:
            a, b, c, d, e = ys[i - 2], ys[i - 1], ys[i], ys[i + 1], ys[i + 2]
            m = sorted((a, b, c, d, e))[2]
            sc = sorted((abs(a - m), abs(b - m), abs(c - m), abs(d - m), abs(e - m)))[2]
        else:
            lo = max(0, i - 2)
            hi = min(n, i + 3)
            win = ys[lo:hi]
            m = median(win)
            sc = mad(win, m)
        thr = max(6.0 * sc, 0.35 * abs(m) if m != 0 else 6.0 * sc, 1e-12)
        dev = abs(ys[i] - m)
        if dev <= thr:
            continue
        # Isolation: both neighbours (when they exist) must be normal.
        ok = True
        for j in (i - 1, i + 1):
            if 0 <= j < n:
                if abs(ys[j] - m) > thr:
                    ok = False
                    break
        if ok:
            keep[i] = False
    kt = [ts[i] for i in range(n) if keep[i]]
    ky = [ys[i] for i in range(n) if keep[i]]
    return kt, ky, keep


# -------------------------------------------------------------- segmentation

def best_step(ps, n, min_seg=3):
    """Best single level-changepoint: (sse, split_index, level0, level1)."""
    best = (float("inf"), -1, 0.0, 0.0)
    total = seg_const_sse(ps, 0, n)
    if n < 2 * min_seg:
        return (total, -1, 0.0, 0.0)
    for k in range(min_seg, n - min_seg + 1):
        sse = seg_const_sse(ps, 0, k) + seg_const_sse(ps, k, n)
        if sse < best[0]:
            l0 = (ps[2][k] - ps[2][0]) / k
            l1 = (ps[2][n] - ps[2][k]) / (n - k)
            best = (sse, k, l0, l1)
    return best


def best_slope_change(ps, n, min_seg=4):
    """Best slope-changepoint (two lines): (sse, split_index)."""
    best = (float("inf"), -1)
    if n < 2 * min_seg:
        return best
    for k in range(min_seg, n - min_seg + 1):
        sse = seg_line_sse(ps, 0, k) + seg_line_sse(ps, k, n)
        if sse < best[0]:
            best = (sse, k)
    return best


def bic(sse, n, k_params):
    """Bayesian information criterion (lower is better)."""
    if n <= 0:
        return float("inf")
    sse = max(sse, 1e-12)
    return n * math.log(sse / n) + k_params * math.log(n)


# -------------------------------------------------------------- classification

def classify(t, v):
    """Return (label, onset_time) for one series."""
    n = len(t)
    if n == 0:
        return ("insufficient_data", None)
    # --- active readings: drop the inactive floor cluster ----------
    floor_thr = detect_floor(t, v)
    if floor_thr is not None:
        act_t = [t[i] for i in range(n) if v[i] >= floor_thr]
        act_v = [v[i] for i in range(n) if v[i] >= floor_thr]
    else:
        act_t, act_v = list(t), list(v)
    na = len(act_t)
    # --- rules A / B (take precedence regardless of shape) ----------
    if na < 15:
        return ("insufficient_data", None)
    span = act_t[-1] - act_t[0]
    if span < 14.0:
        return ("insufficient_data", None)
    # --- glitch removal (values only; timestamps stay active) ------
    ct, cy, _keep = remove_glitches(act_t, act_v)
    if len(ct) < 8:
        ct, cy = act_t, act_v
    m = len(ct)
    ps = prefix_sums(ct, cy)
    base = median(cy[: max(3, m // 5)])
    if base <= 0:
        base = median(cy)
    # Robust noise scale from first differences of the cleaned series.
    diffs = [abs(cy[i + 1] - cy[i]) for i in range(m - 1)]
    noise = mad(diffs) / 0.6745 if diffs else 0.0
    if noise <= 0:
        noise = 0.05 * abs(base) if base else 1.0

    sse_flat = seg_const_sse(ps, 0, m)
    sse_lin = seg_line_sse(ps, 0, m)
    sse_step, k_step, l0, l1 = best_step(ps, m)
    sse_slope, k_slope = best_slope_change(ps, m)

    bic_flat = bic(sse_flat, m, 1)
    bic_lin = bic(sse_lin, m, 2)
    bic_step = bic(sse_step, m, 3)
    bic_slope = bic(sse_slope, m, 5)
    # Robust (median) step levels: the means are inflated by transients
    # sitting in the pre segment.
    if 0 < k_step < m:
        pre_med = median(cy[:k_step])
        post_med = median(cy[k_step:])
    else:
        pre_med = post_med = base

    # --- spike candidate: elevated run in binned medians ------------
    spike = _find_spike(ct, cy, base, noise)
    # spike = (onset, end, peak_ratio) or None

    # --- choose the change model ------------------------------------
    # A change must beat flat by a clear BIC margin and be big enough.
    best_change_bic = min(bic_step, bic_slope)
    change_evidence = bic_flat - best_change_bic
    # Candidate onset / shape from the winning model.
    label = None
    onset = None
    if spike is not None:
        # A spike must also beat flat clearly; otherwise it is a
        # transient / noise excursion.
        s_on, s_end, peak_ratio = spike
        if peak_ratio >= 1.4 and change_evidence > 10.0:
            label = "spike_recovery"
            onset = s_on
    if label is None and bic_lin <= min(bic_step, bic_slope) and bic_lin < bic_flat - 10.0:
        # Gradual whole-series rise: the single line fits as well as
        # any changepoint model, so the split location is meaningless
        # (it lands wherever the noise is smallest, e.g. near the end)
        # and must not be used as the onset.
        _ic, slope_all = seg_line_params(ps, 0, m)
        total_rise = slope_all * (ct[-1] - ct[0])
        if slope_all > 0 and total_rise > 0.5 * abs(base):
            label = "sustained_rise"
            onset = _first_departure(ct, cy, noise)
    if label is None and change_evidence > 10.0:
        if bic_slope <= bic_step:
            # Slope-change model wins: is the post segment rising?
            _ic, slope_post = seg_line_params(ps, k_slope, m)
            _ic0, slope_pre = seg_line_params(ps, 0, k_slope)
            post_span = ct[-1] - ct[k_slope]
            rise_total = slope_post * post_span if post_span > 0 else 0.0
            if slope_post > 0 and rise_total > 0.25 * abs(base):
                label = "sustained_rise"
                onset = ct[k_slope]
            elif abs(post_med - pre_med) > 0.15 * abs(base) and bic_step < bic_flat - 10.0:
                label = "step_stable"
                onset = ct[k_step]
            else:
                # Slope change but no real rise/step: fall through.
                pass
        else:
            # Step model wins.
            if abs(post_med - pre_med) > 0.15 * abs(base):
                label = "step_stable"
                onset = ct[k_step]
            else:
                # Step too small to matter; maybe it is a rise whose
                # slope model was edged out: check the post slope.
                _ic, slope_post = seg_line_params(ps, k_step, m)
                post_span = ct[-1] - ct[k_step]
                rise_total = slope_post * post_span if post_span > 0 else 0.0
                if slope_post > 0 and rise_total > 0.35 * abs(base):
                    label = "sustained_rise"
                    onset = ct[k_step]
    if label is None:
        # No convincing change: check a slow linear drift is not a rise.
        if bic_lin < bic_flat - 10.0:
            _ic, slope_all = seg_line_params(ps, 0, m)
            total_rise = slope_all * (ct[-1] - ct[0])
            if slope_all > 0 and total_rise > 0.5 * abs(base):
                # A strong whole-series linear rise.
                label = "sustained_rise"
                onset = _first_departure(ct, cy, noise)
        if label is None:
            return ("no_change", None)

    # --- refine onset -------------------------------------------------
    onset = _refine_onset(ct, cy, label, onset, base, noise)

    # --- confirmation requirements (brief) ---------------------------
    # >= 6 active readings strictly before onset spanning >= 10 days;
    # >= 7 active readings at/after onset spanning >= 14 days.
    # Rules A/B (series-level insufficiency) were already checked
    # above, so a change that fails its OWN confirmation is
    # unconfirmed: rule C says to classify any earlier confirmed
    # change (none here) -> no_change, not insufficient_data.
    pre = [x for x in act_t if x < onset]
    post = [x for x in act_t if x >= onset]
    if len(pre) < 6 or (len(pre) >= 2 and pre[-1] - pre[0] < 10.0):
        return ("no_change", None)
    if len(post) < 7 or (len(post) >= 2 and post[-1] - post[0] < 14.0):
        # A late departure whose pre-onset level is floor-like (an
        # order of magnitude below the post level) means the series has
        # too few/short ACTIVE readings: rule B, insufficient_data.
        # Otherwise it is an unconfirmed tail departure: rule C.
        pre_vals = [cy[i] for i in range(m) if ct[i] < onset]
        post_vals = [cy[i] for i in range(m) if ct[i] >= onset]
        if pre_vals and post_vals:
            pre_med = median(pre_vals)
            post_med = median(post_vals)
            if post_med >= 10.0 * max(pre_med, 1e-12):
                return ("insufficient_data", None)
        return ("no_change", None)
    # A spike must show elevation AND recovery in the post-onset group.
    if label == "spike_recovery":
        post_vals = [cy[i] for i in range(m) if ct[i] >= onset]
        if not post_vals:
            return ("insufficient_data", None)
        late = [cy[i] for i in range(m) if ct[i] >= ct[-1] - 0.25 * (ct[-1] - ct[0])]
        if late and median(late) > 1.35 * base:
            # Never really recovered: it is a step, not a spike.
            label = "step_stable"
    # Rule C: a tail-only departure of 2-5 elevated readings is not a
    # confirmed change (the confirmation check above already rejects
    # it, but keep the explicit tail test for clarity).
    if onset is not None:
        onset = min(max(onset, t[0]), t[-1])
    return (label, onset)


def _find_spike(ct, cy, base, noise):
    """Detect a sustained mid-series elevation that later recovers.

    Works on the cleaned series directly: a maximal run of consecutive
    readings clearly above the baseline, lasting >= 2.5 days with
    >= 5 readings, followed by a return to near the baseline
    (recovery). A brief excursion (restart transient) is too short /
    too few readings to qualify; a rise or a step never recovers.
    Returns (onset, end, peak_ratio) or None.
    """
    m = len(ct)
    if m < 12:
        return None
    span = ct[-1] - ct[0]
    if span <= 0:
        return None
    band = max(0.35 * abs(base), 3.0 * noise)
    thr = base + band
    runs = []
    start = None
    for i in range(m):
        if cy[i] > thr:
            if start is None:
                start = i
        else:
            if start is not None:
                runs.append((start, i - 1))
                start = None
    if start is not None:
        runs.append((start, m - 1))
    for a, b in runs:
        cnt = b - a + 1
        dur = ct[b] - ct[a]
        # A spike is sustained: at least 3 readings over at least 2
        # days. A restart transient is shorter (~1 day) even when it
        # has several readings.
        if cnt < 3 or dur < 2.0:
            continue
        # Must not be a tail elevation: need readings after the run.
        if m - 1 - b < 5 or ct[-1] - ct[b] < 7.0:
            continue
        # Recovery: the level after the run returns near the baseline.
        # (Cap the slices: only the readings nearest the run matter,
        # and sorting the whole tail on a 30k-reading series is slow.)
        if median(cy[b + 1:b + 201]) > base + band:
            continue
        # Pre-run level (when present) must also be near the baseline.
        if a >= 3 and median(cy[max(0, a - 200):a]) > base + band:
            continue
        peak = max(cy[a:b + 1])
        onset = ct[a] if a == 0 else 0.5 * (ct[a - 1] + ct[a])
        return (onset, ct[b], peak / base if base else 1.0)
    return None


def _first_departure(ct, cy, noise):
    """First time the series departs from its initial level.

    Used for gradual (whole-series) rises, where no changepoint exists:
    the first time the 5-reading rolling median exceeds the initial
    level (median of the first few readings) by 1 noise scale and stays
    there for the next few windows.
    """
    m = len(ct)
    if m == 0:
        return None
    init = median(cy[:max(3, min(5, m))])
    thr = init + 1.0 * noise
    if noise <= 0:
        thr = init + 0.02 * abs(init) if init else init
    rm = []
    for j in range(m):
        if 2 <= j <= m - 3:
            rm.append(sorted((cy[j - 2], cy[j - 1], cy[j], cy[j + 1], cy[j + 2]))[2])
        else:
            lo = max(0, j - 2)
            hi = min(m, j + 3)
            rm.append(median(cy[lo:hi]))
    for j in range(m):
        if rm[j] >= thr and all(rm[k] >= thr for k in range(j, min(m, j + 3))):
            return ct[j]
    return ct[0]


def _first_cross(ct, cy, level):
    """First time the cleaned series reaches `level` (or the last time)."""
    for ti, yi in zip(ct, cy):
        if yi >= level:
            return ti
    return ct[-1]


def _refine_onset(ct, cy, label, onset, base, noise):
    """Refine the changepoint onto the first clearly-departed reading.

    Spikes keep the onset computed by the spike detector (midpoint
    before the first elevated reading). Steps use the midpoint between
    the last pre-change reading and the first changed one (the first
    run of 3 consecutive readings past the halfway level). Rises use a
    walk-back: the piecewise models place the split where the fit
    changes most, which for a gradual rise is well AFTER the true
    onset, so walk back from the coarse onset along a 5-reading
    rolling median to the earliest time from which the smoothed series
    stays above baseline + 1 noise scale all the way to the coarse
    onset.
    """
    m = len(ct)
    if onset is None or m == 0:
        return onset
    if label == "spike_recovery":
        return onset
    # Baseline level: median of readings well before the onset.
    pre_vals = [cy[i] for i in range(m) if ct[i] < onset - 1.0]
    if len(pre_vals) >= 5:
        b0 = median(pre_vals)
    else:
        b0 = base
    post_vals = [cy[i] for i in range(m) if ct[i] >= onset]
    if not post_vals:
        return onset
    if label == "sustained_rise":
        thr = b0 + 1.0 * noise
        if noise <= 0:
            thr = b0 + 0.02 * abs(b0) if b0 else b0
        # 5-reading rolling median (tuple sort: fast for 30k readings).
        rm = []
        for j in range(m):
            if 2 <= j <= m - 3:
                rm.append(sorted((cy[j - 2], cy[j - 1], cy[j], cy[j + 1], cy[j + 2]))[2])
            else:
                lo = max(0, j - 2)
                hi = min(m, j + 3)
                rm.append(median(cy[lo:hi]))
        j0 = m - 1
        for j in range(m):
            if ct[j] >= onset:
                j0 = j
                break
        if rm[j0] < thr:
            return onset
        j = j0
        while j - 1 >= 0 and rm[j - 1] >= thr:
            j -= 1
        return ct[j]
    # Step: first run of 3 consecutive readings past the halfway level,
    # searched only near the coarse onset (an early transient must not
    # hijack it -- the run must straddle the model split).
    tgt = median(post_vals[: max(3, len(post_vals) // 4)]) if len(post_vals) >= 3 else post_vals[0]
    if tgt <= b0:
        return onset
    mid = b0 + 0.5 * (tgt - b0)
    j0 = m - 1
    for j in range(m):
        if ct[j] >= onset:
            j0 = j
            break
    idx = None
    for i in range(max(0, j0 - 5), min(m - 2, j0 + 5) + 1):
        if cy[i] >= mid and cy[i + 1] >= mid and cy[i + 2] >= mid:
            idx = i
            break
    if idx is None:
        return onset
    if idx > 0:
        return 0.5 * (ct[idx - 1] + ct[idx])
    return ct[idx]


# ------------------------------------------------------------------ main

def solve_case(data):
    ts = data["timestamps"]
    vs = data["values"]
    if len(ts) != len(vs):
        return ("insufficient_data", None)
    pairs = sorted(zip(ts, vs))
    t = [p[0] for p in pairs]
    v = [p[1] for p in pairs]
    label, onset = classify(t, v)
    if label in CHANGES:
        if onset is None or not math.isfinite(onset):
            onset = t[0]
        onset = min(max(float(onset), t[0]), t[-1])
        onset = round(onset, 4)
    else:
        onset = None
    return (label, onset)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        with open(os.path.join(in_dir, fn), "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        label, onset = solve_case(data)
        stem = fn[:-3]
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
