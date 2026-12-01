"""Vibration trend classification and onset estimation (stdlib only).

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input),
writes {"label": ..., "onset_time": ...} to the matching .out in
MAKEFUN_OUTPUT_DIR (default /output). All analysis in log space.
"""
import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def med(a):
    a = sorted(a)
    n = len(a)
    if n == 0:
        return float("nan")
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])


def quantile(a, q):
    a = sorted(a)
    if not a:
        return float("nan")
    i = min(len(a) - 1, max(0, int(q * len(a))))
    return a[i]


def uhm(a):
    """Upper-half median: median of values above the median."""
    if not a:
        return float("nan")
    m = med(a)
    up = [x for x in a if x > m]
    return med(up) if up else m


def level(a):
    """Window level (inputs are log values): upper-half median when
    values split into two clusters (>=2x gap, both sides populated),
    else the plain median. The split case is two interleaved operating
    levels; the plain case keeps a brief restart transient from
    inflating the baseline."""
    if not a:
        return float("nan")
    s = sorted(a)
    n = len(s)
    best, bd = -1, 0.0
    for j in range(n - 1):
        d = s[j + 1] - s[j]
        if d > bd:
            bd, best = d, j
    if bd >= math.log(2) and 2 <= best + 1 <= n - 3 \
            and (n - best - 1) / n >= 0.4:
        return uhm(a)
    return med(a)


def floor_split(vals):
    """Return set of indices treated as inactive floor readings.
    Splits at the largest >=5x gap between consecutive sorted values
    whose lower side is below the median; iterated up to 3 times."""
    keep = list(range(len(vals)))
    for _ in range(3):
        sv = sorted(vals[i] for i in keep)
        if len(sv) < 4:
            break
        m = med(sv)
        best, best_r = -1, 1.0
        for j in range(len(sv) - 1):
            if sv[j] <= 0 or sv[j] >= m:
                continue
            r = sv[j + 1] / sv[j]
            if r > best_r:
                best_r, best = r, j
        if best < 0 or best_r < 5.0:
            break
        cut = sv[best + 1]
        keep = [i for i in keep if vals[i] >= cut]
    return set(range(len(vals))) - set(keep)


def deglitch(t, lv):
    """Drop isolated spikes: a reading >5x away from both neighbours
    while the neighbours agree within 1.6x. Returns kept indices."""
    n = len(lv)
    drop = set()
    for i in range(n):
        if i == 0:
            a, b = 1, 2
        elif i == n - 1:
            a, b = n - 2, n - 3
        else:
            a, b = i - 1, i + 1
        if abs(lv[i] - lv[a]) > math.log(5) and abs(lv[i] - lv[b]) > math.log(5) \
                and abs(lv[a] - lv[b]) < math.log(1.6):
            drop.add(i)
    return [i for i in range(n) if i not in drop]


def classify(t, v):
    n = len(t)
    floor = floor_split(v)
    act = [i for i in range(n) if i not in floor]
    if len(act) < 15:
        return "insufficient_data", None
    ta = [t[i] for i in act]
    if ta[-1] - ta[0] < 14:
        return "insufficient_data", None
    # clean active readings (glitch removal keeps A/B timestamps intact)
    lv = [math.log(v[i]) for i in act]
    keep = deglitch(ta, lv)
    ct = [ta[i] for i in keep]
    cv = [lv[i] for i in keep]
    span = ct[-1] - ct[0]
    # windows for levels (single pass bucketing)
    width = min(30.0, max(7.0, span / 12.0))
    nb = int((span) / width) + 1
    buckets = [[] for _ in range(nb)]
    for tt, x in zip(ct, cv):
        buckets[min(nb - 1, int((tt - ct[0]) / width))].append(x)
    wins = []
    for j, seg in enumerate(buckets):
        if len(seg) >= 3:
            wins.append((ct[0] + (j + 0.5) * width, level(seg)))
    if len(wins) < 2:
        return "no_change", None
    # baseline: pooled upper-half median over first 20% of span
    tcut = ct[0] + 0.20 * span
    pool = [x for tt, x in zip(ct, cv) if tt <= tcut]
    if len(pool) < 8:
        pool = cv[:max(8, len(cv) // 8)]
    b0 = level(pool)
    # noise: scatter of readings near their window's upper level
    blevel = [None] * nb
    for j, seg in enumerate(buckets):
        if len(seg) >= 3:
            blevel[j] = level(seg)
    last = None
    for j in range(nb):
        if blevel[j] is None:
            blevel[j] = last
        else:
            last = blevel[j]
    last = None
    for j in range(nb - 1, -1, -1):
        if blevel[j] is None:
            blevel[j] = last
        else:
            last = blevel[j]
    res = []
    for tt, x in zip(ct, cv):
        j = min(nb - 1, int((tt - ct[0]) / width))
        c = blevel[j]
        if c is not None and x > c - 0.7:
            res.append(x - c)
    mr = med(res) if res else 0.0
    sig = 1.4826 * med([abs(r - mr) for r in res]) if res else 0.1
    sig = max(0.02, min(0.35, sig))
    thresh = max(0.12, 3.0 * sig)
    # first departing window
    jstar = None
    for j, (c, L) in enumerate(wins):
        if L - b0 > thresh:
            jstar = j
            break
    if jstar is None:
        return tail_check(ct, cv, b0, thresh)
    # second pass: baseline = median of the pre-change window levels
    # (robust to slow drift before the true onset)
    if jstar >= 3:
        b0 = med([L for _, L in wins[:jstar]])
        for j, (c, L) in enumerate(wins):
            if L - b0 > thresh:
                jstar = j
                break
        else:
            return tail_check(ct, cv, b0, thresh)
    # onset: sliding-5 upper-half median scan, with persistence
    su = []
    for i in range(len(cv) - 4):
        su.append(uhm(cv[i:i + 5]))
    onset = None
    scan_from = wins[jstar - 1][0] if jstar > 0 else ct[0]
    for i in range(len(su) - 5):
        if ct[i] < scan_from:
            continue
        if su[i] - b0 > thresh and med(su[i + 1:i + 6]) - b0 > thresh:
            onset = ct[i]
            break
    if onset is None:
        onset = wins[jstar][0]
    # confirmation minima (generous vs the 7-reading / 14-day design rule)
    pre = [tt for tt in ct if tt < onset]
    post = [tt for tt in ct if tt >= onset]
    if len(pre) < 6 or (pre and pre[-1] - pre[0] < 10) \
            or len(post) < 6 or (post and post[-1] - post[0] < 12):
        return tail_check(ct, cv, b0, thresh, onset)
    # shape from post-onset window levels; drop the first (transition)
    # window, then compare the first settled windows with the last ones
    post_w = [(c, L) for (c, L) in wins if c >= onset - width / 2.0]
    settled = post_w[1:]
    if len(settled) >= 3:
        first = med([L for _, L in settled[:2]])
        last = med([L for _, L in settled[-2:]])
        if last - first > 0.25:
            return "sustained_rise", onset
    post_vals = [x for tt, x in zip(ct, cv) if tt >= onset]
    peak = quantile(post_vals, 0.9)
    end_level = post_w[-1][1] if post_w else b0
    peak_win = max([L for _, L in post_w]) if post_w else b0
    if peak_win - b0 <= thresh:
        # no post-onset window is actually elevated: a transient blip
        return "no_change", None
    if peak - b0 > thresh and (end_level - b0) < 0.5 * (peak - b0):
        # spike gate: elevated episode must be multi-day, multi-reading
        ep = [tt for tt, x in zip(ct, cv)
              if onset <= tt and x > b0 + 0.5 * thresh]
        if ep and len(ep) >= 5 and ep[-1] - ep[0] >= 4:
            return "spike_recovery", onset
        return "no_change", None
    return "step_stable", onset


def tail_check(ct, cv, b0, thresh, onset=None):
    """Rule C: a clear upward departure only at the very end with 2-5
    elevated readings and tail span < 7 days -> insufficient_data.
    A decaying transient tail or a lone glitch is no_change."""
    # find the last index where the sliding-5 uhm is elevated
    su = [uhm(cv[i:i + 5]) for i in range(len(cv) - 4)]
    last_up = -1
    for i, s in enumerate(su):
        if s - b0 > thresh:
            last_up = i
    if last_up < 0:
        return "no_change", None
    first = last_up
    while first > 0 and su[first - 1] - b0 > thresh:
        first -= 1
    tail = [i for i in range(first, len(cv)) if cv[i] > b0 + 0.5 * thresh]
    if len(tail) < 2 or len(tail) > 5:
        return "no_change", None
    t_first = ct[tail[0]]
    t_prev = ct[tail[0] - 1] if tail[0] > 0 else ct[tail[0]]
    tail_span = ct[-1] - 0.5 * (t_prev + t_first)
    if tail_span >= 7:
        return "no_change", None
    # decaying transient: last readings well below the first elevated ones
    if len(tail) >= 3 and med([cv[i] for i in tail[-2:]]) < \
            med([cv[i] for i in tail[:2]]) - 0.3:
        return "no_change", None
    return "insufficient_data", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label,
               "onset_time": (round(float(onset), 4) if onset is not None
                              else None)}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
