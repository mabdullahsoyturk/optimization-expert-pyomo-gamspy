"""Fill a board with large numbers, each number needing all smaller ones next to it (fill_chess-Github.ipynb).

A cell with number n must have neighbours with the numbers 1, ..., n-1. Upstream stops at a gap of 5 percent.
"""

import gamspy as gp


def solve(size=6):
    m = gp.Container()
    r = gp.Set(m, "r", records=range(1, size + 1), description="rows and columns")
    c, r2, c2 = gp.Alias(m, "c", r), gp.Alias(m, "r2", r), gp.Alias(m, "c2", r)
    n = gp.Set(m, "n", records=range(1, 6), description="numbers")
    k = gp.Alias(m, "k", n)
    near = gp.Set(m, "near", domain=[r, c, r2, c2])
    near[r, c, r2, c2] = gp.math.abs(r.val - r2.val) + gp.math.abs(c.val - c2.val) == 1
    ok = gp.Set(m, "ok", domain=[r, c, n], description="number n can stand in the cell")
    ok[r, c, n] = n.val <= 1 + gp.Sum(near[r, c, r2, c2], 1)

    y = gp.Variable(m, "y", "binary", [r, c, n])
    y.fx[r, c, n].where[~ok[r, c, n]] = 0
    one_number = gp.Equation(m, "one_number", domain=[r, c])
    one_number[r, c] = gp.Sum(n, y[r, c, n]) == 1
    supported = gp.Equation(m, "supported", domain=[r, c, n])
    supported[r, c, n].where[~n.last] = gp.Sum(near[r, c, r2, c2], y[r2, c2, n]) >= gp.Sum(
        k.where[k.val > n.val], y[r, c, k]
    )

    fill = gp.Model(
        m,
        "fill",
        equations=m.getEquations(),
        problem="MIP",
        sense=gp.Sense.MAX,
        objective=gp.Sum((r, c, n), n.val * y[r, c, n]),
    )
    fill.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert fill.status == gp.ModelStatus.OptimalGlobal
    number = {(int(a), int(b)): int(v) for (a, b, v), level in y.toDict().items() if level > 0.5}
    grid = [[number[a, b] for b in range(1, size + 1)] for a in range(1, size + 1)]
    return {"objective": fill.objective_value, "grid": grid}


if __name__ == "__main__":
    print(solve())
