"""0/1 knapsack blitz solver: exact, deterministic, stdlib only.

Reads the batch from the single file in /input, writes answers to
/output/<id>.out. Per case it picks the cheapest exact method the case's
bound allows: all-fit sum, DP over capacities, DP over values, or
meet-in-the-middle.
"""

import os
from bisect import bisect_right


def dp_cap(items, W):
    """Max value with capacity W. items: (weight, value), usable, value > 0."""
    dp = [0] * (W + 1)
    for w, v in items:
        # new dp[c] = max(dp[c], dp[c-w] + v); map(max, ...) runs at C speed
        dp[w:] = list(map(max, dp[w:], map(v.__add__, dp)))
    return dp[W]


def dp_val(items, W, sum_v):
    """Min weight for each value; answer is the largest value with weight <= W."""
    big = 1 << 62
    dp = [big] * (sum_v + 1)
    dp[0] = 0
    for w, v in items:
        # new dp[x] = min(dp[x], dp[x-v] + w); map(min, ...) runs at C speed
        dp[v:] = list(map(min, dp[v:], map(w.__add__, dp)))
    for v in range(sum_v, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def _subsets(part, W):
    subs = [(0, 0)]
    for w, v in part:
        subs += [(sw + w, sv + v) for sw, sv in subs if sw + w <= W]
    return subs


def mitm(items, W):
    """Meet in the middle for n <= 30."""
    h = len(items) // 2
    right = _subsets(items[h:], W)
    right.sort()
    rw = []
    rv = []
    best = -1
    for w, v in right:
        if v > best:
            best = v
            rw.append(w)
            rv.append(v)
    ans = 0
    for w, v in _subsets(items[:h], W):
        j = bisect_right(rw, W - w) - 1
        if j >= 0:
            tot = v + rv[j]
            if tot > ans:
                ans = tot
    return ans


def pareto(items, W):
    """Exact Pareto-frontier fallback for cases outside the DP bounds.

    Keeps, per weight, only the best value, then only pairs whose value
    beats every lighter pair. Exact for any case; used only when neither
    DP cost fits, which the rules say never happens on a valid test.
    """
    front = [(0, 0)]
    for w, v in items:
        cand = [(sw + w, sv + v) for sw, sv in front if sw + w <= W]
        best_by_w = {}
        for ww, vv in front + cand:
            if vv > best_by_w.get(ww, -1):
                best_by_w[ww] = vv
        pruned = []
        best = -1
        for ww, vv in sorted(best_by_w.items()):
            if vv > best:
                best = vv
                pruned.append((ww, vv))
        front = pruned
    return front[-1][1] if front else 0


def solve_case(items, W):
    """items: usable (weight <= W), value > 0. Returns max total value."""
    if not items:
        return 0
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    n = len(items)
    cost_cap = n * W
    cost_val = n * total_v
    if n <= 30 and cost_cap > 300000 and cost_val > 300000:
        return mitm(items, W)
    if cost_cap > 2000000 and cost_val > 2000000:
        # Outside every DP bound (the rules say this never happens):
        # exact frontier fallback instead of allocating a huge DP table.
        return pareto(items, W)
    if cost_cap <= cost_val:
        return dp_cap(items, W)
    return dp_val(items, W, total_v)


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as f:
        nums = list(map(int, f.read().split()))
    t = nums[0]
    pos = 1
    out = []
    append = out.append
    for _ in range(t):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        if n:
            ws = nums[pos:pos + 2 * n:2]
            vs = nums[pos + 1:pos + 2 * n:2]
            pos += 2 * n
            items = [(w, v) for w, v in zip(ws, vs) if w <= W and v > 0]
        else:
            items = []
        append(str(solve_case(items, W)))
    stem = name[:-3] if name.endswith(".in") else name
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + stem + ".out", "w") as f:
        f.write("\n".join(out))
        f.write("\n")


main()
