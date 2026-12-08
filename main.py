#!/usr/bin/env python3
"""Exact 0/1 knapsack solver.

Reads a batch of cases from the file in MAKEFUN_INPUT_DIR (or /input) and
writes one answer line per case to MAKEFUN_OUTPUT_DIR (or /output). Falls
back to stdin / stdout when no input file exists (local testing only).

Input format: first line T, then per case a line "N W", then N lines
"weight value". Output: one line per case, the maximum total value of a
subset of items whose total weight is at most W. Exact optimal, never
approximate.

Per case the solver picks the fastest exact method for the bound the case
meets (see the competition rules):
  * all usable items fit            -> their total value
  * n <= 30                         -> meet in the middle
  * n * W small (W <= total value)  -> DP over capacities
  * otherwise (n * total value small) -> DP over values (min weight)
Only items with weight > W or value 0 are dropped (both are provably
useless). The DPs run as single list
comprehensions per item, which is the fastest exact loop CPython offers
without third-party code.
"""

import os
import sys
from bisect import bisect_right

INF = 1 << 62


def solve_case(items, W):
    """items: list of (weight, value) with weight >= 1, value >= 0.
    Returns the exact maximum total value within capacity W."""
    # Keep only usable items (weight <= W); value-0 items never help.
    usable = [(w, v) for (w, v) in items if w <= W and v > 0]
    n = len(usable)
    if n == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v

    # No dominance filter: in 0/1 knapsack a "dominated" item can still be
    # used together with its dominator in the optimum (e.g. (4,40) and
    # (6,30) with W=10 give 70), so only w > W and v == 0 are safe drops.
    # The only safe reductions are the two filters above.

    if n <= 30:
        return _mitm(usable, W)
    if W <= total_v:
        return _dp_weight(usable, W)
    return _dp_value(usable, W, total_v)


def _dp_weight(items, W):
    """DP over capacities. dp[c] = best value with capacity exactly c.
    One list comprehension per item; the right-hand side is built fully
    from the old dp before the slice assignment, so each item is used
    at most once."""
    dp = [0] * (W + 1)
    for w, v in items:
        dp[w:] = [a if a >= b + v else b + v
                  for a, b in zip(dp[w:], dp)]
    return dp[W]


def _dp_value(items, W, total_v):
    """DP over values. dp[x] = min weight achieving total value x."""
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = [a if a <= b + w else b + w
                  for a, b in zip(dp[v:], dp)]
    for x in range(total_v, -1, -1):
        if dp[x] <= W:
            return x
    return 0


def _mitm(items, W):
    """Meet in the middle for n <= 30."""
    half = n = len(items) // 2
    left = items[:half]
    right = items[half:]

    # Enumerate the right half, keep Pareto-optimal (weight, value).
    subs = [(0, 0)]
    for w, v in right:
        subs += [(a + w, b + v) for a, b in subs if a + w <= W]
    subs.sort()
    rw = []
    rv = []
    best = -1
    for a, b in subs:
        if b > best:
            best = b
            rw.append(a)
            rv.append(b)

    # Enumerate the left half and combine with a binary search.
    ans = 0
    subs = [(0, 0)]
    for w, v in left:
        subs += [(a + w, b + v) for a, b in subs if a + w <= W]
    for a, b in subs:
        i = bisect_right(rw, W - a) - 1
        if i >= 0:
            s = b + rv[i]
            if s > ans:
                ans = s
    return ans


def main():
    in_path = None
    out_path = None
    # The harness mounts the case at /input and /output in a container; on
    # the process driver (and for local runs) MAKEFUN_INPUT_DIR /
    # MAKEFUN_OUTPUT_DIR name the same directories. Always read the env
    # vars first: a hardcoded /input misses the input under the driver.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [nm for nm in os.listdir(in_dir) if nm.endswith(".in")]
    except OSError:
        names = []
    if names:
        names.sort()
        base = names[0][:-3]
        in_path = os.path.join(in_dir, names[0])
        try:
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, base + ".out")
        except OSError:
            out_path = None

    if in_path is not None:
        with open(in_path, "rb") as fh:
            data = fh.read()
    else:
        data = sys.stdin.buffer.read()

    nums = list(map(int, data.split()))
    if not nums:
        answers = []
    else:
        t = nums[0]
        pos = 1
        answers = []
        for _ in range(t):
            if pos + 1 >= len(nums):
                break
            n = nums[pos]
            W = nums[pos + 1]
            pos += 2
            items = []
            for _ in range(n):
                items.append((nums[pos], nums[pos + 1]))
                pos += 2
            answers.append(solve_case(items, W))

    out = "\n".join(map(str, answers))
    if answers:
        out += "\n"
    if out_path is not None:
        with open(out_path, "w") as fh:
            fh.write(out)
    else:
        sys.stdout.write(out)


if __name__ == "__main__":
    main()
