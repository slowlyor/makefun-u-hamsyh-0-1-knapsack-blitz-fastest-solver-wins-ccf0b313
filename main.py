#!/usr/bin/env python3
"""0/1 Knapsack Blitz — exact solver, fastest method per case.

Reads the batch from the single file in /input, writes one optimal total
value per case to /output/<id>.out. Standard library only, deterministic.

Per case the solver picks the cheapest exact method among:
  * all items fit            -> sum of values
  * DP over capacities       -> when n * W is small
  * DP over values           -> when n * total value is small
  * meet in the middle       -> when n <= 30
  * Pareto frontier          -> fallback (never needed per the bounds)
"""

import os
import sys
from bisect import bisect_right


def solve_capacity(items, W):
    """DP over capacities. dp[c] = best value with capacity exactly c.

    Per item the update is done with list comprehensions (C-speed loops)
    instead of a Python-level inner loop.
    """
    dp = [0] * (W + 1)
    for w, v in items:
        if w > W:
            continue
        cand = [x + v for x in dp[:-w]]
        tail = dp[w:]
        dp[w:] = [a if a >= b else b for a, b in zip(tail, cand)]
    return dp[W]


def solve_value(items, total_value, W):
    """DP over values. dp[v] = min weight achieving value v (INF if none)."""
    INF = W + 1
    dp = [INF] * (total_value + 1)
    dp[0] = 0
    for w, v in items:
        if v == 0:
            continue
        cand = [x + w for x in dp[:-v]]
        tail = dp[v:]
        dp[v:] = [a if a <= b else b for a, b in zip(tail, cand)]
    best = 0
    for val, wt in enumerate(dp):
        if wt <= W and val > best:
            best = val
    return best


def _subsets(items):
    """All (weight, value) subset sums of a small item list, pruned so
    weights strictly increase and values strictly increase."""
    pairs = [(0, 0)]
    for w, v in items:
        pairs += [(pw + w, pv + v) for pw, pv in pairs]
    pairs.sort()
    pruned = []
    best_v = -1
    for pw, pv in pairs:
        if pv > best_v:
            pruned.append((pw, pv))
            best_v = pv
    return pruned


def solve_mitm(items, W):
    """Meet in the middle for n <= 30."""
    half = len(items) // 2
    left = _subsets(items[:half])
    right = _subsets(items[half:])
    r_weights = [p[0] for p in right]
    r_values = [p[1] for p in right]
    best = 0
    for lw, lv in left:
        if lw > W:
            break
        i = bisect_right(r_weights, W - lw) - 1
        if i >= 0:
            tot = lv + r_values[i]
            if tot > best:
                best = tot
    return best


def solve_pareto(items, W):
    """Dominance-pruned (weight, value) frontier, built item by item.
    Fallback for cases meeting none of the other bounds."""
    frontier = [(0, 0)]
    for w, v in items:
        merged = frontier + [(pw + w, pv + v) for pw, pv in frontier
                             if pw + w <= W]
        merged.sort()
        pruned = []
        best_v = -1
        for pw, pv in merged:
            if pv > best_v:
                pruned.append((pw, pv))
                best_v = pv
        frontier = pruned
    return frontier[-1][1] if frontier else 0


def solve_case(items, W):
    """items: list of (weight, value) with weight <= W and value > 0."""
    if not items or W == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    n = len(items)
    cap_cost = n * W
    val_cost = n * total_v
    if n <= 30:
        # Meet in the middle costs ~2**(n/2) subset sums; use it when
        # both DP tables would be bigger than that.
        if min(cap_cost, val_cost) > (1 << (n // 2 + 1)) * n:
            return solve_mitm(items, W)
    if cap_cost <= val_cost:
        if cap_cost <= 2_000_000:
            return solve_capacity(items, W)
        if n <= 30:
            return solve_mitm(items, W)
        return solve_pareto(items, W)
    if val_cost <= 2_000_000:
        return solve_value(items, total_v, W)
    if n <= 30:
        return solve_mitm(items, W)
    return solve_pareto(items, W)


def main():
    in_dir = "/input"
    out_dir = "/output"
    names = os.listdir(in_dir)
    name = names[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    if not nums:
        return
    t = nums[0]
    pos = 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            w = nums[pos]
            v = nums[pos + 1]
            pos += 2
            if w <= W and v > 0:
                items.append((w, v))
        out_lines.append(str(solve_case(items, W)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name.replace(".in", ".out")), "w") as f:
        f.write("\n".join(out_lines))
        f.write("\n")


if __name__ == "__main__":
    main()
