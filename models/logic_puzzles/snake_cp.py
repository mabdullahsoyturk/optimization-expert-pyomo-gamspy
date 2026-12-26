"""Longest snake that enters a room of two chambers and does not touch itself (Snake_CP.ipynb).

The snake is an induced path: neighbouring cells that are both used must be linked. It starts at the one border cell
it uses, on the right half, and ends in the interior. The circuit constraint is replaced by degrees on undirected
links and cuts against separate loops. Upstream stops after four minutes on a 17 x 17 grid without a proof; the grid
here has 9 x 9 cells.
"""

import gamspy as gp

N = 9


def components(links, cells):
    """Connected components of the used cells."""
    near = {c: set() for c in cells}
    for a, b in links:
        near[a].add(b)
        near[b].add(a)
    found, seen = [], set()
    for start in cells:
        if start not in seen:
            stack, component = [start], []
            while stack:
                cell = stack.pop()
                if cell not in seen:
                    seen.add(cell)
                    component.append(cell)
                    stack += near[cell]
            found.append(component)
    return found


def solve():
    middle = (N - 1) // 2
    cells = {
        f"r{r}c{c}": (r, c) for r in range(N) for c in range(N) if not (c == middle and r not in (1, middle, N - 2))
    }
    border = [k for k, (r, c) in cells.items() if r in (0, N - 1) or c in (0, N - 1)]
    m = gp.Container()
    i = gp.Set(m, "i", records=list(cells), description="cells without the wall")
    j, i2 = gp.Alias(m, "j", i), gp.Alias(m, "i2", i)
    k = gp.Set(m, "k", records=[f"k{n}" for n in range(1000)], description="cuts")
    outer = gp.Set(m, "outer", domain=i, records=border, description="border cells")
    right = gp.Set(m, "right", domain=i, records=[c for c in border if cells[c][0] >= N / 2], description="entries")
    link = gp.Set(
        m,
        "link",
        domain=[i, j],
        records=[
            (p, f"r{r + dr}c{c + dc}")
            for p, (r, c) in cells.items()
            for dr, dc in ((0, 1), (1, 0))
            if f"r{r + dr}c{c + dc}" in cells
        ],
    )
    loop = gp.Set(m, "cycle", domain=[k, i], description="cells of loop k")

    use = gp.Variable(m, "use", "binary", i)
    on = gp.Variable(m, "on", "binary", [i, j], description="link between two used neighbours")
    start = gp.Variable(m, "start", "binary", i)
    end = gp.Variable(m, "end", "binary", i)
    start.fx[i].where[~outer[i]] = 0
    end.fx[outer] = 0

    degree = gp.Equation(m, "degree", domain=i)
    degree[i] = gp.Sum(link[i, j], on[i, j]) + gp.Sum(link[j, i], on[j, i]) == 2 * use[i] - start[i] - end[i]
    no_touch = gp.Equation(m, "no_touch", domain=[i, j])
    no_touch[link[i, j]] = use[i] + use[j] <= 1 + on[i, j]
    both = gp.Equation(m, "both", domain=[i, j])
    both[link[i, j]] = 2 * on[i, j] <= use[i] + use[j]
    one_start = gp.Equation(m, "one_start")
    one_start[...] = gp.Sum(i, start[i]) == 1
    one_end = gp.Equation(m, "one_end")
    one_end[...] = gp.Sum(i, end[i]) == 1
    one_border = gp.Equation(m, "one_border")
    one_border[...] = gp.Sum(outer, use[outer]) == 1
    one_entry = gp.Equation(m, "one_entry")
    one_entry[...] = gp.Sum(right, use[right]) == 1
    leave = gp.Equation(m, "leave", domain=[k, i], description="the cells of a loop are linked to the ends")
    leave[loop[k, i]] = gp.Sum(link[i2, j].where[loop[k, i2] ^ loop[k, j]], on[i2, j]) >= 2 * use[i] - gp.Sum(
        i2.where[loop[k, i2]], start[i2] + end[i2]
    )

    snake = gp.Model(
        m, "snake", equations=m.getEquations(), problem="MIP", sense=gp.Sense.MAX, objective=gp.Sum(i, use[i])
    )
    cuts = []
    while True:
        snake.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
        assert snake.status == gp.ModelStatus.OptimalGlobal
        used = [c for c, level in use.toDict().items() if level > 0.5]
        links = [pair for pair, level in on.toDict().items() if level > 0.5]
        ends = {c for v in (start, end) for c, level in v.toDict().items() if level > 0.5}
        loops = [part for part in components(links, used) if not ends & {*part}]
        if not loops:
            return {"objective": snake.objective_value, "cells": used}
        cuts += loops
        loop.setRecords([(f"k{n}", c) for n, part in enumerate(cuts) for c in part])


if __name__ == "__main__":
    print(solve())
