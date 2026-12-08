"""Exact 0/1 knapsack solver (Python 3.13, standard library only).

Reads one batch from /input/<id>.in, writes one answer per case to
/output/<id>.out.  Every case meets at least one of four bounds, and the
solver picks, case by case, the method that is fast under a bound the case
meets:

  (1) n * W small        -> SWAR packed DP over capacities
  (2) n * total value small -> SWAR packed DP over values
  (3) n <= 30            -> meet in the middle
  (4) every usable item fits -> the sum of the values

The two DP methods pack the whole DP table into one Python integer, one
field per capacity (or per value), and update all fields at once with a
handful of big-integer operations (SWAR: SIMD within a register).  Each
field carries a guard bit so a field-wise maximum / minimum never borrows
or carries into a neighbouring field.

Capacity DP: field w holds the best value with total weight at most w.
Field width 48 bits: values stay below 2**45, the guard bit is bit 47.
Value DP: field v holds the least weight reaching value exactly v
(2**62 when unreachable).  Field width 64 bits, guard bit 63.

Input format: first line T; per case a line "N W" then N lines "weight
value".  Items heavier than W are never usable; value-0 items never
change the answer.  All arithmetic is exact integer arithmetic; the
program is deterministic: two runs write identical bytes.
"""

import os
from bisect import bisect_right

_INPUT_DIR = os.environ.get("KNAPSACK_INPUT_DIR", "/input")
_OUTPUT_DIR = os.environ.get("KNAPSACK_OUTPUT_DIR", "/output")


# ---------------------------------------------------------------- SWAR DP

def _dp_cap(items, W, total_v):
    """Max value with total weight at most W, packed DP over capacities."""
    # Field width adapts to the values at stake: fields must hold any total
    # value (< 2**(F-1), guard bit on top), so narrower fields mean smaller
    # integers and faster big-integer steps.
    F = max(8, total_v.bit_length() + 2)
    nfields = W + 1
    field_mask = (1 << (F * nfields)) - 1
    rep1 = field_mask // ((1 << F) - 1)          # 1 in the low bit of each field
    guard = rep1 << (F - 1)                       # guard bit of each field
    ones = (1 << F) - 1                           # one full field of 1 bits
    dp = 0
    for w, v in items:
        shift = F * w
        vec = v * rep1                            # v in every field
        # add v to every field, then shift up by w fields: field j gets
        # dp[j-w] + v for j >= w and 0 below (the item does not fit there)
        cand = ((dp + vec) << shift) & field_mask
        # field-wise max(dp, cand): guard bit of (dp|G)-cand is 1 iff dp>=cand
        d = (dp | guard) - cand
        m = ((d >> (F - 1)) & rep1) * ones       # spread guard bits to full fields
        dp = (dp & m) | (cand & ~m)
    return (dp >> (F * W)) & ones


def _dp_val(items, W, total_v, total_w):
    """Max value with total weight at most W, packed DP over values.

    Field v holds the least weight reaching value exactly v (INF when
    unreachable).  The answer is the largest v whose field is at most W.
    """
    max_w = 0
    for w, _ in items:
        if w > max_w:
            max_w = w
    # Fields must hold any least weight, any single weight, and the capacity
    # W itself (the final comparison packs W); INF sits one bit below the guard.
    F = max(8, max(total_w, max_w, W).bit_length() + 3)
    nfields = total_v + 1
    INF = 1 << (F - 2)
    field_mask = (1 << (F * nfields)) - 1
    rep1 = field_mask // ((1 << F) - 1)
    guard = rep1 << (F - 1)
    ones = (1 << F) - 1
    dp = (INF * rep1) & ~ones                    # field 0 = 0, the rest INF
    inf_vec = INF * rep1
    for w, v in items:
        shift = F * v
        vec = w * rep1                            # w in every field
        keep = field_mask & ~((1 << shift) - 1)  # fields v..total_v only
        # fields below v stay unreachable (INF), not 0: 0 weight would claim
        # those values for free
        cand = (((dp << shift) + vec) & keep) | (inf_vec & ~keep)
        # field-wise min(dp, cand): guard bit of (cand|G)-dp is 1 iff cand>=dp
        d = (cand | guard) - dp
        m = ((d >> (F - 1)) & rep1) * ones
        dp = (dp & m) | (cand & ~m)
    # largest value whose least weight fits: guard bit of (W|G)-dp is 1 iff W>=dp
    wvec = W * rep1
    d = (wvec | guard) - dp
    m0 = (d >> (F - 1)) & rep1
    return (m0.bit_length() - 1) // F


# ------------------------------------------------------- meet in the middle

def _mitm(items, W):
    """Exact optimum for n <= 30: enumerate both halves, combine by binary search."""
    half = len(items) // 2
    left = _subsets(items[:half], W)
    right = _subsets(items[half:], W)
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
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            tot = v + rv[i]
            if tot > ans:
                ans = tot
    return ans


def _subsets(part, W):
    res = [(0, 0)]
    for w, v in part:
        res += [(a + w, b + v) for a, b in res if a + w <= W]
    return res


# ------------------------------------------------------------- Pareto fallback

def _pareto(items, W):
    """Exact optimum via the list of non-dominated (weight, value) pairs."""
    frontier = [(0, 0)]
    for w, v in items:
        new = [(a + w, b + v) for a, b in frontier if a + w <= W]
        merged = sorted(frontier + new)
        pruned = []
        best = -1
        for a, b in merged:
            if b > best:
                if pruned and pruned[-1][0] == a:
                    pruned[-1] = (a, b)
                else:
                    pruned.append((a, b))
                best = b
        frontier = pruned
    return frontier[-1][1] if frontier else 0


# ------------------------------------------------------------------ per case

def solve_case(items, W):
    """Maximum total value of a subset of items with total weight at most W."""
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    if not usable:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    n = len(usable)
    # Estimated work of each method, in comparable units (C digit operations
    # for the packed DPs, Python tuple operations for meet in the middle).
    cands = []
    if W + 1 <= 2000001:
        cands.append((n * (W + 1), 0))
    if total_v + 1 <= 2000001:
        cands.append((n * (total_v + 1), 1))
    if n <= 30:
        cands.append(((1 << (n // 2)) * 64, 2))
    if not cands:
        return _pareto(usable, W)
    cands.sort()
    method = cands[0][1]
    if method == 0:
        return _dp_cap(usable, W, total_v)
    if method == 1:
        return _dp_val(usable, W, total_v, total_w)
    return _mitm(usable, W)


# ---------------------------------------------------------------------- I/O

def main():
    names = [n for n in os.listdir(_INPUT_DIR) if n.endswith(".in")]
    names.sort()
    in_name = names[0]
    with open(os.path.join(_INPUT_DIR, in_name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[0]
    pos = 1
    out = []
    for _ in range(t):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            items.append((nums[pos], nums[pos + 1]))
            pos += 2
        out.append(str(solve_case(items, W)))
    os.makedirs(_OUTPUT_DIR, exist_ok=True)
    out_name = in_name[:-3] + ".out"
    with open(os.path.join(_OUTPUT_DIR, out_name), "w") as f:
        f.write("\n".join(out))
        if out:
            f.write("\n")


if __name__ == "__main__":
    main()
