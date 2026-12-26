"""Hidato: number the cells of a grid along a king's walk through given numbers (Hidato-git.ipynb).

Reformulated. Upstream describes the walk by arc binaries with MTZ order variables and a flow, and minimizes the
number of arcs, which is the same for every solution. Here a binary says which cell holds which number, and
consecutive numbers must touch; this model is solved at once while the MTZ model takes minutes.
"""

import gamspy as gp

GRID = [
    [88, 0, 0, 100, 0, 0, 37, 0, 0, 34],
    [0, 86, 0, 96, 41, 0, 0, 36, 0, 0],
    [0, 93, 95, 83, 0, 0, 0, 31, 47, 0],
    [0, 91, 0, 0, 0, 0, 0, 29, 0, 0],
    [11, 0, 0, 0, 0, 0, 0, 45, 51, 0],
    [0, 9, 5, 3, 1, 0, 0, 0, 0, 0],
    [0, 13, 4, 0, 0, 0, 0, 0, 0, 0],
    [15, 0, 0, 25, 0, 0, 54, 67, 0, 0],
    [0, 17, 0, 23, 0, 60, 59, 0, 69, 0],
    [19, 0, 21, 62, 63, 0, 0, 0, 0, 0],
]


def solve():
    n = len(GRID)
    m = gp.Container()
    k = gp.Set(m, "k", records=range(1, n * n + 1), description="numbers")
    r = gp.Set(m, "r", records=range(1, n + 1), description="rows and columns")
    c, r2, c2 = (gp.Alias(m, name, r) for name in ("c", "r2", "c2"))
    given = gp.Set(
        m,
        "given",
        domain=[r, c, k],
        records=[(a, b, v) for a, row in enumerate(GRID, 1) for b, v in enumerate(row, 1) if v > 0],
    )
    near = gp.Set(m, "near", domain=[r, c, r2, c2], description="cells that touch, diagonals included")
    near[r, c, r2, c2] = gp.math.Max(gp.math.abs(r.val - r2.val), gp.math.abs(c.val - c2.val)) == 1

    x = gp.Variable(m, "x", "binary", [r, c, k], description="cell (r, c) holds number k")
    x.fx[given] = 1

    one_number = gp.Equation(m, "one_number", domain=[r, c])
    one_number[r, c] = gp.Sum(k, x[r, c, k]) == 1
    one_cell = gp.Equation(m, "one_cell", domain=k)
    one_cell[k] = gp.Sum((r, c), x[r, c, k]) == 1
    successor = gp.Equation(m, "successor", domain=[r, c, k])
    successor[r, c, k].where[~k.last] = x[r, c, k] <= gp.Sum(near[r, c, r2, c2], x[r2, c2, k.lead(1)])
    predecessor = gp.Equation(m, "predecessor", domain=[r, c, k])
    predecessor[r, c, k].where[~k.first] = x[r, c, k] <= gp.Sum(near[r, c, r2, c2], x[r2, c2, k.lag(1)])

    hidato = gp.Model(m, "hidato", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    hidato.solve()
    assert hidato.status == gp.ModelStatus.OptimalGlobal

    number = {(a, b): int(v) for (a, b, v), level in x.toDict().items() if level > 0.5}
    size = range(1, n + 1)
    return {"grid": [[number[str(a), str(b)] for b in size] for a in size]}


if __name__ == "__main__":
    print(solve())
