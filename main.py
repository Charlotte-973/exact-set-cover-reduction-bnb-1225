"""Exact minimum set cover (stdin -> stdout), tuned for least CPU.

Input: T, then per case 'U M' and M lines 'k elems...'.  Output, one
per line, the minimum number of subsets covering {0..U-1}, or -1.

Approach
--------
Subsets are Python int bitmasks (U <= 40).  Each instance is first
reduced, repeatedly until nothing changes:

* empty/duplicate subsets are dropped, and a subset of another subset
  is dropped (swapping it for the larger one never hurts);
* a redundant element is dropped: if every subset covering element a
  also covers element b, covering a covers b for free;
* an element contained in exactly one subset forces that subset into
  every cover, so it is taken and its elements leave the universe.

If some element is in no subset the answer is -1.  On the reduced
instance a greedy cover (redundant picks stripped) gives an upper
bound; a counting bound (the k largest subset sizes must sum to at
least the universe size) and a packing bound (uncovered elements no
two of which share a subset each need their own subset) give a lower
bound.  When they meet, that is the optimum.

Otherwise iterative deepening decides, for k = lower bound, lower+1,
... below the greedy bound, whether k subsets can cover, with a
depth-first branch-and-bound: branch on the uncovered element in the
fewest subsets (elements are relabelled by increasing degree, so this
is the lowest set bit), prune by the counting bound (a lookup table
indexed by uncovered count), by a minimum-gain filter on candidates,
and by the packing bound (which exits as soon as it exceeds the
budget).  Budgets 1 and 2 are settled directly through the
covering subsets of one uncovered element instead of recursing, and
uncovered masks proven uncoverable are memoised with the largest
budget they defeated.  The first feasible k is optimal; if no k below
the greedy bound works, the greedy bound is optimal.

Deterministic: every ordering is a fixed function of the input; no
randomness, clocks, or hash-order dependence.

Revision note
-------------
v1 branched by scanning all uncovered elements for the minimum degree
at every node, re-sorted candidates by gain at every node, ran the
packing bound unconditionally, and settled budget 1 by scanning every
subset -- about 0.65 s on the kit practice batch.  This revision adds
the reduction loop (redundant elements, forced subsets), relabels
elements by degree so branching and packing are lowest-set-bit loops,
pre-sorts candidates once by a rarity score (sum of 1/degree over a
subset's elements), passes the uncovered
count down the recursion instead of recounting bits, and settles
budgets 1-2 through one element's covering subsets.  Same exactness
argument, several times faster on the practice batches.
"""

import sys
sys.setrecursionlimit(10000)


def reduce_instance(U, masks):
    """Return (masks, universe_size, forced) or None if impossible.

    Masks are remapped onto a contiguous universe of the surviving
    elements, ordered by increasing degree.
    """
    active = (1 << U) - 1
    forced = 0
    masks = [m for m in dict.fromkeys(masks) if m]
    while True:
        masks = [m & active for m in masks]
        masks = [m for m in dict.fromkeys(masks) if m]
        union = 0
        for m in masks:
            union |= m
        if union & active != active:
            return None
        if not active:
            return [], 0, forced
        # Drop dominated subsets (subset of another).
        masks.sort(key=int.bit_count, reverse=True)
        kept = []
        for m in masks:
            if not any(m | k == k for k in kept):
                kept.append(m)
        masks = kept
        # Coverer bitmask (over subset indices) per active element.
        elems = []
        a = active
        while a:
            b = a & -a
            elems.append(b.bit_length() - 1)
            a ^= b
        cover = {e: 0 for e in elems}
        for i, m in enumerate(masks):
            mm = m
            while mm:
                b = mm & -mm
                cover[b.bit_length() - 1] |= 1 << i
                mm ^= b
        changed = False
        # Forced subsets: element in exactly one subset.
        for e in elems:
            c = cover[e]
            if c & (c - 1) == 0:
                m = masks[c.bit_length() - 1]
                forced += 1
                active &= ~m
                changed = True
                break
        if changed:
            continue
        # Redundant elements: cover(a) subset of cover(b) => b is free.
        # Sequential removal with active witnesses only, so equivalent
        # elements keep one representative.
        alive = list(elems)
        for b in elems:
            cb = cover[b]
            for a in alive:
                if a != b and cover[a] | cb == cb:
                    alive.remove(b)
                    active &= ~(1 << b)
                    changed = True
                    break
        if not changed:
            break
    # Relabel surviving elements by increasing degree.
    deg = {}
    for m in masks:
        mm = m
        while mm:
            b = mm & -mm
            e = b.bit_length() - 1
            deg[e] = deg.get(e, 0) + 1
            mm ^= b
    order = sorted(deg, key=lambda e: (deg[e], e))
    remap = {e: i for i, e in enumerate(order)}
    new_masks = []
    for m in masks:
        nm = 0
        mm = m
        while mm:
            b = mm & -mm
            nm |= 1 << remap[b.bit_length() - 1]
            mm ^= b
        new_masks.append(nm)
    return new_masks, len(order), forced


def solve_one(U, masks):
    red = reduce_instance(U, masks)
    if red is None:
        return -1
    masks, U, forced = red
    if U == 0:
        return forced
    full = (1 << U) - 1
    if full in masks:
        return forced + 1

    sizes = sorted((m.bit_count() for m in masks), reverse=True)
    prefix = [0]
    for s in sizes:
        prefix.append(prefix[-1] + s)
    # counting_lb[need] = smallest k whose k largest sizes sum >= need
    counting_lb = [0] * (U + 1)
    k = 0
    for need in range(1, U + 1):
        while prefix[k] < need:
            k += 1
        counting_lb[need] = k

    coverers = [[] for _ in range(U)]
    for m in masks:
        mm = m
        while mm:
            b = mm & -mm
            coverers[b.bit_length() - 1].append(m)
            mm ^= b
    deg = [len(c) for c in coverers]
    # Pre-sort each element's candidates by rarity score, descending.
    score = {}
    for m in masks:
        s = 0.0
        mm = m
        while mm:
            b = mm & -mm
            s += 1.0 / deg[b.bit_length() - 1]
            mm ^= b
        score[m] = s
    for c in coverers:
        c.sort(key=lambda m: -score[m])
    conflict = []
    for e in range(U):
        c = 0
        for m in coverers[e]:
            c |= m
        conflict.append(c)

    def packing_lb(uncovered, cap):
        cnt = 0
        u = uncovered
        while u:
            b = u & -u
            cnt += 1
            if cnt > cap:
                return cnt
            u &= ~conflict[b.bit_length() - 1]
        return cnt

    # Greedy upper bound, redundant picks stripped.
    uncovered = full
    chosen = []
    while uncovered:
        best, best_gain = 0, -1
        for m in masks:
            g = (m & uncovered).bit_count()
            if g > best_gain:
                best, best_gain = m, g
        chosen.append(best)
        uncovered &= ~best
    for m in list(chosen):
        rest = 0
        for x in chosen:
            if x is not m:
                rest |= x
        if rest == full:
            chosen.remove(m)
    ub = len(chosen)
    lb = max(counting_lb[U], packing_lb(full, ub))
    if lb >= ub:
        return forced + ub

    failed = {}  # uncovered mask -> largest budget proven impossible
    max_size = sizes[0]

    def dfs(uncovered, budget, need):
        if not uncovered:
            return True
        if budget >= need:
            return True
        if prefix[budget] < need:
            return False
        prev = failed.get(uncovered, -1)
        if budget <= prev:
            return False
        e = (uncovered & -uncovered).bit_length() - 1
        if budget == 1:
            for m in coverers[e]:
                if m & uncovered == uncovered:
                    return True
            failed[uncovered] = 1
            return False
        if budget == 2:
            for m in coverers[e]:
                rem = uncovered & ~m
                if not rem:
                    return True
                if need - (m & uncovered).bit_count() > max_size:
                    continue
                f = (rem & -rem).bit_length() - 1
                for m2 in coverers[f]:
                    if m2 & rem == rem:
                        return True
            failed[uncovered] = 2
            return False
        if packing_lb(uncovered, budget) > budget:
            failed[uncovered] = budget
            return False
        rest_cap = prefix[budget - 1]
        for m in coverers[e]:
            gain = (m & uncovered).bit_count()
            if gain + rest_cap < need:
                continue
            if dfs(uncovered & ~m, budget - 1, need - gain):
                return True
        if budget > prev:
            failed[uncovered] = budget
        return False

    for k in range(lb, ub):
        if dfs(full, k, U):
            return forced + k
    return forced + ub


def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    pos = 1
    out = []
    for _ in range(data[0]):
        if pos >= len(data):
            break
        U, M = data[pos], data[pos + 1]
        pos += 2
        masks = []
        for _ in range(M):
            k = data[pos]
            pos += 1
            m = 0
            for e in data[pos:pos + k]:
                if 0 <= e < U:
                    m |= 1 << e
            pos += k
            masks.append(m)
        out.append(str(solve_one(U, masks)))
    sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
