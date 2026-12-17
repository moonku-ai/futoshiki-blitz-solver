"""Futoshiki Blitz solver.

Reads a batch of Futoshiki puzzles and writes the solved grids.

Input format: line 1 is T (number of puzzles). Each puzzle is 'N K',
then N lines of N integers (0 = empty), then K lines 'r1 c1 r2 c2'
(0-indexed) meaning grid[r1][c1] < grid[r2][c2]. Every row and column
of the solution contains 1..N exactly once. Output is N lines of
space-separated integers per puzzle.

I/O: if /input holds *.in files, each is solved to /output/<id>.out;
otherwise the batch is read from stdin and written to stdout.

Algorithm: bitmask domains with queue propagation (singleton peer
elimination, inequality bound pruning, hidden singles), static
inequality-chain bounds, and MRV branching with degree tie-breaking.
Pure standard library.
"""

import os
import sys

sys.setrecursionlimit(10000)

_LAYOUTS = {}


def _layout(n):
    """Peers, units (rows + columns), and row/column of each cell."""
    layout = _LAYOUTS.get(n)
    if layout is None:
        peers = []
        row_of = []
        col_of = []
        for r in range(n):
            for c in range(n):
                cell_peers = [r * n + cc for cc in range(n) if cc != c]
                cell_peers += [rr * n + c for rr in range(n) if rr != r]
                peers.append(cell_peers)
                row_of.append(r)
                col_of.append(c)
        units = [[r * n + c for c in range(n)] for r in range(n)]
        units += [[r * n + c for r in range(n)] for c in range(n)]
        layout = (peers, units, row_of, col_of)
        _LAYOUTS[n] = layout
    return layout


def _solve(n, grid, ineq, hidden=True):
    """Solve one puzzle. grid is a flat list, ineq a flat list of quads."""
    if 0 not in grid:
        return list(grid)
    cells = n * n
    full = (1 << (n + 1)) - 2  # bits 1..n
    peers, units, row_of, col_of = _layout(n)

    greater = [[] for _ in range(cells)]  # greater[a]: cells that must exceed a
    less = [[] for _ in range(cells)]     # less[b]: cells that must be below b
    indeg = [0] * cells
    for i in range(0, len(ineq), 4):
        a = ineq[i] * n + ineq[i + 1]
        b = ineq[i + 2] * n + ineq[i + 3]
        greater[a].append(b)
        less[b].append(a)
        indeg[b] += 1

    # Static bounds from longest inequality chains (topological order).
    lo = [1] * cells
    hi = [n] * cells
    order = []
    stack = [c for c in range(cells) if indeg[c] == 0]
    while stack:
        a = stack.pop()
        order.append(a)
        nxt = lo[a] + 1
        for b in greater[a]:
            if lo[b] < nxt:
                lo[b] = nxt
            indeg[b] -= 1
            if indeg[b] == 0:
                stack.append(b)
    for a in reversed(order):
        nxt = hi[a] - 1
        for b in less[a]:
            if hi[b] > nxt:
                hi[b] = nxt

    dom = [0] * cells
    for c in range(cells):
        v = grid[c]
        if v:
            dom[c] = 1 << v
        else:
            dom[c] = full & (((1 << (hi[c] + 1)) - 1) ^ ((1 << lo[c]) - 1))

    degree = [len(greater[c]) + len(less[c]) for c in range(cells)]
    # Cells forced large try big values first, forced small try small first.
    descending = [len(less[c]) > len(greater[c]) for c in range(cells)]

    def propagate(dom, queue):
        # lo_sent/hi_sent remember the tightest bounds already pushed to
        # inequality neighbours during this call, so unchanged bounds are
        # not re-sent. touched_* limit hidden-single scans to units whose
        # cells changed (other units were at a fixpoint in the parent).
        lo_sent = [0] * cells
        hi_sent = [n + 1] * cells
        in_stack = bytearray(cells)
        touched_row = bytearray(n)
        touched_col = bytearray(n)
        stack = []
        for c in queue:
            touched_row[row_of[c]] = 1
            touched_col[col_of[c]] = 1
            if not in_stack[c]:
                in_stack[c] = 1
                stack.append(c)

        while True:
            while stack:
                c = stack.pop()
                in_stack[c] = 0
                d = dom[c]
                if d == 0:
                    return False
                if d & (d - 1) == 0:
                    # Singleton: remove its value from row/column peers.
                    # A singleton domain cannot shrink again, so this runs
                    # at most once per cell per call.
                    keep = ~d
                    for p in peers[c]:
                        pd = dom[p]
                        if pd & d:
                            pd &= keep
                            if pd == 0:
                                return False
                            dom[p] = pd
                            touched_row[row_of[p]] = 1
                            touched_col[col_of[p]] = 1
                            if not in_stack[p]:
                                in_stack[p] = 1
                                stack.append(p)
                mn = (d & -d).bit_length() - 1 if greater[c] else 0
                if mn > lo_sent[c]:
                    lo_sent[c] = mn
                    keep = ~((1 << (mn + 1)) - 1)  # neighbours must exceed mn
                    for b in greater[c]:
                        bd = dom[b]
                        nb = bd & keep
                        if nb != bd:
                            if nb == 0:
                                return False
                            dom[b] = nb
                            touched_row[row_of[b]] = 1
                            touched_col[col_of[b]] = 1
                            if not in_stack[b]:
                                in_stack[b] = 1
                                stack.append(b)
                mx = d.bit_length() - 1 if less[c] else n + 1
                if mx < hi_sent[c]:
                    hi_sent[c] = mx
                    keep = (1 << mx) - 2  # neighbours must stay below mx
                    for a in less[c]:
                        ad = dom[a]
                        na = ad & keep
                        if na != ad:
                            if na == 0:
                                return False
                            dom[a] = na
                            touched_row[row_of[a]] = 1
                            touched_col[col_of[a]] = 1
                            if not in_stack[a]:
                                in_stack[a] = 1
                                stack.append(a)

            if not hidden:
                return True
            # Hidden singles in touched units: a value that fits in only
            # one cell of the unit must go there.
            scan = [units[r] for r in range(n) if touched_row[r]]
            scan += [units[n + c] for c in range(n) if touched_col[c]]
            if not scan:
                return True
            touched_row = bytearray(n)
            touched_col = bytearray(n)
            for unit in scan:
                seen = 0
                dup = 0
                for c in unit:
                    d = dom[c]
                    dup |= seen & d
                    seen |= d
                if seen != full:
                    return False
                singles = seen & ~dup
                while singles:
                    bit = singles & -singles
                    singles ^= bit
                    for c in unit:
                        if dom[c] & bit:
                            if dom[c] != bit:
                                dom[c] = bit
                                touched_row[row_of[c]] = 1
                                touched_col[col_of[c]] = 1
                                if not in_stack[c]:
                                    in_stack[c] = 1
                                    stack.append(c)
                            break

    def search(dom, queue):
        if not propagate(dom, queue):
            return None
        best = -1
        best_size = n + 1
        best_degree = -1
        for c in range(cells):
            size = dom[c].bit_count()
            if 1 < size < best_size or (
                size == best_size and degree[c] > best_degree
            ):
                best = c
                best_size = size
                best_degree = degree[c]
                if size == 2 and degree[c] == max_degree:
                    break
        if best < 0:
            return dom
        d = dom[best]
        while d:
            if descending[best]:
                bit = 1 << (d.bit_length() - 1)
            else:
                bit = d & -d
            d ^= bit
            nd = dom[:]
            nd[best] = bit
            solved = search(nd, (best,))
            if solved is not None:
                return solved
        return None

    max_degree = max(degree) if degree else 0
    solved = search(dom, range(cells))
    if solved is None:
        return list(grid)
    return [d.bit_length() - 1 for d in solved]


def solve_batch(data):
    """Solve a whole input batch (bytes) and return the output text."""
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    total = nums[0]
    idx = 1
    lines = []
    for _ in range(total):
        if idx + 1 >= len(nums):
            break
        n = nums[idx]
        k = nums[idx + 1]
        idx += 2
        grid = nums[idx:idx + n * n]
        idx += n * n
        ineq = nums[idx:idx + 4 * k]
        idx += 4 * k
        if len(grid) < n * n:
            grid += [0] * (n * n - len(grid))
        sol = _solve(n, grid, ineq)
        for r in range(n):
            lines.append(" ".join(map(str, sol[r * n:(r + 1) * n])))
    return "\n".join(lines) + ("\n" if lines else "")


def main():
    try:
        os.umask(0o022)
    except Exception:
        pass

    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    input_files = []
    try:
        input_files = sorted(
            name for name in os.listdir(input_dir) if name.endswith(".in")
        )
    except Exception:
        input_files = []

    if input_files:
        try:
            os.makedirs(output_dir, exist_ok=True)
        except Exception:
            pass
        stdout_parts = []
        for name in input_files:
            with open(os.path.join(input_dir, name), "rb") as fh:
                result = solve_batch(fh.read())
            stdout_parts.append(result)
            out_path = os.path.join(output_dir, name[:-3] + ".out")
            with open(out_path, "w") as fh:
                fh.write(result)
            try:
                os.chmod(out_path, 0o644)
            except Exception:
                pass
        try:
            sys.stdout.write("".join(stdout_parts))
        except Exception:
            pass
        return

    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        with open(sys.argv[1], "rb") as fh:
            sys.stdout.write(solve_batch(fh.read()))
        return

    data = sys.stdin.buffer.read()
    if data.strip():
        sys.stdout.write(solve_batch(data))


if __name__ == "__main__":
    main()
